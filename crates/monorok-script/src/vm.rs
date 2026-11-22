//! Luau-subset parser and deterministic instruction-budgeted gameplay interpreter (`SCR-001`..`SCR-007`).

use std::collections::BTreeMap;

use monorok_core::{RawHandle, Vec3};
use monorok_ecs::{Transform, World};
use monorok_input::{ActionId, DeterministicInputFrame};

use crate::dap::DapDebugSession;
use crate::lexer::{tokenize_luau, Token, TokenKind};
use crate::{SandboxPolicy, ScriptError, ScriptRuntime};

/// Runtime value inside the sandboxed Luau gameplay interpreter (`SCR-003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LuauValue {
    Nil,
    Bool(bool),
    Number(f64),
    Vec3(Vec3),
    Entity(RawHandle),
}

impl LuauValue {
    #[must_use]
    pub const fn is_truthy(self) -> bool {
        !matches!(self, Self::Nil | Self::Bool(false))
    }

    fn as_f32(self, file: &str, line: u32) -> Result<f32, ScriptError> {
        match self {
            Self::Number(n) => Ok(n as f32),
            _ => Err(make_err(
                file,
                line,
                format!("expected number, got {self:?}"),
            )),
        }
    }

    fn as_vec3(self, file: &str, line: u32) -> Result<Vec3, ScriptError> {
        match self {
            Self::Vec3(v) => Ok(v),
            _ => Err(make_err(file, line, format!("expected Vec3, got {self:?}"))),
        }
    }

    fn as_handle(self, file: &str, line: u32) -> Result<RawHandle, ScriptError> {
        match self {
            Self::Entity(h) => Ok(h),
            _ => Err(make_err(
                file,
                line,
                format!("expected Entity handle, got {self:?}"),
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Debug)]
enum Expr {
    Literal(LuauValue),
    Var {
        name: String,
        line: u32,
    },
    StateField {
        field: String,
    },
    VecField {
        base: Box<Expr>,
        axis: char,
        line: u32,
    },
    Neg {
        inner: Box<Expr>,
        line: u32,
    },
    Not {
        inner: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        line: u32,
    },
    Call {
        target: String,
        args: Vec<Expr>,
        line: u32,
    },
}

#[derive(Clone, Debug)]
enum Stmt {
    Local {
        name: String,
        expr: Expr,
        line: u32,
    },
    AssignVar {
        name: String,
        expr: Expr,
        line: u32,
    },
    AssignState {
        field: String,
        expr: Expr,
        line: u32,
    },
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
        line: u32,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
        line: u32,
    },
    ForNumeric {
        var: String,
        start: Expr,
        limit: Expr,
        step: Option<Expr>,
        body: Vec<Stmt>,
        line: u32,
    },
    Break {
        line: u32,
    },
    Return {
        expr: Option<Expr>,
        line: u32,
    },
    Evaluate {
        expr: Expr,
        line: u32,
    },
}

#[derive(Clone, Copy, Debug)]
enum BlockFlow {
    Normal,
    Break,
    Return(LuauValue),
    Paused,
}

#[derive(Clone, Debug)]
struct LuauFunc {
    params: Vec<String>,
    body: Vec<Stmt>,
}

/// Parsed, line-indexed Luau gameplay script ready for repeated zero-parse execution (`SCR-001`).
#[derive(Clone, Debug)]
pub struct CompiledLuauScript {
    pub source_name: String,
    functions: BTreeMap<String, LuauFunc>,
    top_level: Vec<Stmt>,
}

fn make_err(file: &str, line: u32, message: impl Into<String>) -> ScriptError {
    let msg = message.into();
    ScriptError {
        file: file.to_string(),
        line,
        traceback: format!("  at {file}:{line}"),
        message: msg,
    }
}

struct Parser {
    file: String,
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect_ident(&mut self) -> Result<String, ScriptError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(s) => Ok(s),
            other => Err(make_err(
                &self.file,
                tok.line,
                format!("expected identifier, found {other:?}"),
            )),
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<u32, ScriptError> {
        let tok = self.bump();
        if &tok.kind == expected {
            Ok(tok.line)
        } else {
            Err(make_err(
                &self.file,
                tok.line,
                format!("expected {expected:?}, found {:?}", tok.kind),
            ))
        }
    }

    fn skip_optional_type_annotation(&mut self) -> Result<(), ScriptError> {
        if self.peek().kind == TokenKind::Colon {
            self.bump();
            let _type_name = self.expect_ident()?;
        }
        Ok(())
    }

    fn parse_module(&mut self) -> Result<CompiledLuauScript, ScriptError> {
        let mut functions = BTreeMap::new();
        let mut top_level = Vec::new();
        while self.peek().kind != TokenKind::Eof {
            if self.peek().kind == TokenKind::KwFunction {
                let (name, func) = self.parse_func_decl()?;
                functions.insert(name, func);
            } else {
                top_level.push(self.parse_stmt()?);
            }
        }
        Ok(CompiledLuauScript {
            source_name: self.file.clone(),
            functions,
            top_level,
        })
    }

    fn parse_func_decl(&mut self) -> Result<(String, LuauFunc), ScriptError> {
        self.expect(&TokenKind::KwFunction)?;
        let name = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                params.push(self.expect_ident()?);
                self.skip_optional_type_annotation()?;
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.skip_optional_type_annotation()?;
        let body = self.parse_block(&[TokenKind::KwEnd])?;
        self.expect(&TokenKind::KwEnd)?;
        Ok((name, LuauFunc { params, body }))
    }

    fn parse_block(&mut self, terminators: &[TokenKind]) -> Result<Vec<Stmt>, ScriptError> {
        let mut stmts = Vec::new();
        while self.peek().kind != TokenKind::Eof && !terminators.contains(&self.peek().kind) {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.peek().line;
        match &self.peek().kind {
            TokenKind::KwLocal => {
                self.bump();
                let name = self.expect_ident()?;
                self.skip_optional_type_annotation()?;
                self.expect(&TokenKind::Assign)?;
                let expr = self.parse_expr(0)?;
                Ok(Stmt::Local { name, expr, line })
            }
            TokenKind::KwIf => self.parse_if_stmt(),
            TokenKind::KwWhile => {
                self.bump();
                let cond = self.parse_expr(0)?;
                self.expect(&TokenKind::KwDo)?;
                let body = self.parse_block(&[TokenKind::KwEnd])?;
                self.expect(&TokenKind::KwEnd)?;
                Ok(Stmt::While { cond, body, line })
            }
            TokenKind::KwFor => {
                self.bump();
                let var = self.expect_ident()?;
                self.skip_optional_type_annotation()?;
                self.expect(&TokenKind::Assign)?;
                let start = self.parse_expr(0)?;
                self.expect(&TokenKind::Comma)?;
                let limit = self.parse_expr(0)?;
                let step = if self.peek().kind == TokenKind::Comma {
                    self.bump();
                    Some(self.parse_expr(0)?)
                } else {
                    None
                };
                self.expect(&TokenKind::KwDo)?;
                let body = self.parse_block(&[TokenKind::KwEnd])?;
                self.expect(&TokenKind::KwEnd)?;
                Ok(Stmt::ForNumeric {
                    var,
                    start,
                    limit,
                    step,
                    body,
                    line,
                })
            }
            TokenKind::KwBreak => {
                self.bump();
                Ok(Stmt::Break { line })
            }
            TokenKind::KwReturn => {
                self.bump();
                let has_expr = !matches!(
                    self.peek().kind,
                    TokenKind::KwEnd | TokenKind::KwElse | TokenKind::KwElseIf | TokenKind::Eof
                );
                let expr = if has_expr {
                    Some(self.parse_expr(0)?)
                } else {
                    None
                };
                Ok(Stmt::Return { expr, line })
            }
            TokenKind::Ident(_) => self.parse_ident_led_stmt(),
            _ => {
                let expr = self.parse_expr(0)?;
                Ok(Stmt::Evaluate { expr, line })
            }
        }
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.expect(&TokenKind::KwIf)?;
        let cond = self.parse_expr(0)?;
        self.expect(&TokenKind::KwThen)?;
        let first_body =
            self.parse_block(&[TokenKind::KwElseIf, TokenKind::KwElse, TokenKind::KwEnd])?;
        let mut branches = vec![(cond, first_body)];
        while self.peek().kind == TokenKind::KwElseIf {
            self.bump();
            let c = self.parse_expr(0)?;
            self.expect(&TokenKind::KwThen)?;
            let b =
                self.parse_block(&[TokenKind::KwElseIf, TokenKind::KwElse, TokenKind::KwEnd])?;
            branches.push((c, b));
        }
        let else_body = if self.peek().kind == TokenKind::KwElse {
            self.bump();
            self.parse_block(&[TokenKind::KwEnd])?
        } else {
            Vec::new()
        };
        self.expect(&TokenKind::KwEnd)?;
        Ok(Stmt::If {
            branches,
            else_body,
            line,
        })
    }

    fn parse_ident_led_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let saved = self.pos;
        let line = self.peek().line;
        let first = self.expect_ident()?;
        if self.peek().kind == TokenKind::Assign {
            self.bump();
            let expr = self.parse_expr(0)?;
            return Ok(Stmt::AssignVar {
                name: first,
                expr,
                line,
            });
        }
        if first == "state" && self.peek().kind == TokenKind::Dot {
            self.bump();
            let field = self.expect_ident()?;
            if self.peek().kind == TokenKind::Assign {
                self.bump();
                let expr = self.parse_expr(0)?;
                return Ok(Stmt::AssignState { field, expr, line });
            }
        }
        self.pos = saved;
        let expr = self.parse_expr(0)?;
        Ok(Stmt::Evaluate { expr, line })
    }

    fn infix_binding_power(kind: &TokenKind) -> Option<(u8, u8, BinOp)> {
        match kind {
            TokenKind::KwOr => Some((1, 2, BinOp::Or)),
            TokenKind::KwAnd => Some((3, 4, BinOp::And)),
            TokenKind::Eq => Some((5, 6, BinOp::Eq)),
            TokenKind::NotEq => Some((5, 6, BinOp::NotEq)),
            TokenKind::Lt => Some((5, 6, BinOp::Lt)),
            TokenKind::Le => Some((5, 6, BinOp::Le)),
            TokenKind::Gt => Some((5, 6, BinOp::Gt)),
            TokenKind::Ge => Some((5, 6, BinOp::Ge)),
            TokenKind::Plus => Some((7, 8, BinOp::Add)),
            TokenKind::Minus => Some((7, 8, BinOp::Sub)),
            TokenKind::Star => Some((9, 10, BinOp::Mul)),
            TokenKind::Slash => Some((9, 10, BinOp::Div)),
            _ => None,
        }
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<Expr, ScriptError> {
        let mut lhs = self.parse_prefix()?;
        loop {
            let line = self.peek().line;
            if self.peek().kind == TokenKind::Dot {
                self.bump();
                let field = self.expect_ident()?;
                let axis = field.chars().next().unwrap_or('x');
                lhs = Expr::VecField {
                    base: Box::new(lhs),
                    axis,
                    line,
                };
                continue;
            }
            let Some((l_bp, r_bp, op)) = Self::infix_binding_power(&self.peek().kind) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.bump();
            let rhs = self.parse_expr(r_bp)?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                line,
            };
        }
        Ok(lhs)
    }

    fn parse_prefix(&mut self) -> Result<Expr, ScriptError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Number(n) => Ok(Expr::Literal(LuauValue::Number(n))),
            TokenKind::KwNil => Ok(Expr::Literal(LuauValue::Nil)),
            TokenKind::KwTrue => Ok(Expr::Literal(LuauValue::Bool(true))),
            TokenKind::KwFalse => Ok(Expr::Literal(LuauValue::Bool(false))),
            TokenKind::Minus => Ok(Expr::Neg {
                inner: Box::new(self.parse_expr(11)?),
                line: tok.line,
            }),
            TokenKind::KwNot => Ok(Expr::Not {
                inner: Box::new(self.parse_expr(11)?),
            }),
            TokenKind::LParen => {
                let inner = self.parse_expr(0)?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(name) => self.parse_ident_expr(name, tok.line),
            other => Err(make_err(
                &self.file,
                tok.line,
                format!("unexpected token {other:?} in expression"),
            )),
        }
    }

    fn parse_ident_expr(&mut self, name: String, line: u32) -> Result<Expr, ScriptError> {
        if self.peek().kind == TokenKind::Dot {
            self.bump();
            let member = self.expect_ident()?;
            if name == "state" && self.peek().kind != TokenKind::LParen {
                return Ok(Expr::StateField { field: member });
            }
            let full_target = format!("{name}.{member}");
            if self.peek().kind == TokenKind::LParen {
                return self.parse_call_args(full_target, line);
            }
            let axis = member.chars().next().unwrap_or('x');
            return Ok(Expr::VecField {
                base: Box::new(Expr::Var { name, line }),
                axis,
                line,
            });
        }
        if self.peek().kind == TokenKind::LParen {
            return self.parse_call_args(name, line);
        }
        Ok(Expr::Var { name, line })
    }

    fn parse_call_args(&mut self, target: String, line: u32) -> Result<Expr, ScriptError> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                args.push(self.parse_expr(0)?);
                if self.peek().kind == TokenKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(Expr::Call { target, args, line })
    }
}

/// Compiles textual `.luau` source into a [`CompiledLuauScript`] (`SCR-001`, `SCR-006`).
///
/// # Errors
/// Returns [`ScriptError`] with line information on lexical or syntax errors.
pub fn compile_luau_script(
    source_name: &str,
    src: &str,
) -> Result<CompiledLuauScript, ScriptError> {
    let tokens = tokenize_luau(src).map_err(|(ln, msg)| make_err(source_name, ln, msg))?;
    let mut parser = Parser {
        file: source_name.to_string(),
        tokens,
        pos: 0,
    };
    parser.parse_module()
}

// ============================================================================
// Sandboxed Luau VM Execution Context (`SCR-003`..`SCR-007`)
// ============================================================================

/// Live Luau VM hosting hot-reloadable modules and persistent `state.*` variables (`SCR-005`).
#[derive(Clone, Debug, Default)]
pub struct LuauVm {
    pub sandbox: SandboxPolicy,
    state_vars: BTreeMap<String, LuauValue>,
    module: Option<CompiledLuauScript>,
    reload_count: u32,
}

impl LuauVm {
    #[must_use]
    pub fn new(sandbox: SandboxPolicy) -> Self {
        Self {
            sandbox,
            state_vars: BTreeMap::new(),
            module: None,
            reload_count: 0,
        }
    }

    #[must_use]
    pub const fn reload_count(&self) -> u32 {
        self.reload_count
    }

    #[must_use]
    pub fn state_var(&self, key: &str) -> LuauValue {
        self.state_vars.get(key).copied().unwrap_or(LuauValue::Nil)
    }

    /// Compiles and hot-swaps `.luau` code while preserving all `state.*` variables (`SCR-005`).
    ///
    /// # Errors
    /// Returns [`ScriptError`] without corrupting existing module/state if compilation fails.
    pub fn load_or_reload(
        &mut self,
        source_name: &str,
        src: &str,
        world: &mut World,
        input: &DeterministicInputFrame,
    ) -> Result<u32, ScriptError> {
        let compiled = compile_luau_script(source_name, src)?;
        let top = compiled.top_level.clone();
        self.module = Some(compiled);
        self.reload_count += 1;

        let mut locals = BTreeMap::new();
        let mut ops = 0u32;
        let _ = self.exec_block(&top, &mut locals, world, input, &mut ops, None)?;
        Ok(self.reload_count)
    }

    /// Invokes a named Luau function (such as `"on_setup"` or `"on_fixed_update"`) safely.
    ///
    /// # Errors
    /// Returns [`ScriptError`] if the function is missing, a handle is stale, or instruction budget expires.
    pub fn call(
        &mut self,
        func_name: &str,
        args: &[LuauValue],
        world: &mut World,
        input: &DeterministicInputFrame,
    ) -> Result<LuauValue, ScriptError> {
        self.call_with_debugger(func_name, args, world, input, None)
    }

    /// Invokes a named Luau function with an optional [`DapDebugSession`] attached (`SCR-008`).
    ///
    /// # Errors
    /// Returns [`ScriptError`] on runtime or instruction-budget errors.
    pub fn call_with_debugger(
        &mut self,
        func_name: &str,
        args: &[LuauValue],
        world: &mut World,
        input: &DeterministicInputFrame,
        mut debugger: Option<&mut DapDebugSession>,
    ) -> Result<LuauValue, ScriptError> {
        let Some(module) = &self.module else {
            return Err(make_err("<unloaded>", 1, "no Luau module loaded"));
        };
        let file = module.source_name.clone();
        let Some(func) = module.functions.get(func_name).cloned() else {
            return Err(make_err(
                &file,
                1,
                format!("function '{func_name}' not found"),
            ));
        };
        let mut locals = BTreeMap::new();
        for (idx, param) in func.params.iter().enumerate() {
            locals.insert(
                param.clone(),
                args.get(idx).copied().unwrap_or(LuauValue::Nil),
            );
        }
        if let Some(dbg) = debugger.as_deref_mut() {
            dbg.push_frame(func_name, &file, 1);
        }
        let mut ops = 0u32;
        let flow = self.exec_block(
            &func.body,
            &mut locals,
            world,
            input,
            &mut ops,
            debugger.as_deref_mut(),
        )?;
        if let Some(dbg) = debugger {
            dbg.pop_frame();
        }
        Ok(match flow {
            BlockFlow::Return(v) => v,
            BlockFlow::Normal | BlockFlow::Break | BlockFlow::Paused => LuauValue::Nil,
        })
    }

    fn charge_op(&self, line: u32, ops: &mut u32) -> Result<(), ScriptError> {
        *ops += 1;
        if *ops > self.sandbox.max_ops_per_tick {
            let file = self
                .module
                .as_ref()
                .map_or("<luau>", |m| m.source_name.as_str());
            return Err(make_err(
                file,
                line,
                format!(
                    "script exceeded max_ops_per_tick budget ({})",
                    self.sandbox.max_ops_per_tick
                ),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn exec_block(
        &mut self,
        stmts: &[Stmt],
        locals: &mut BTreeMap<String, LuauValue>,
        world: &mut World,
        input: &DeterministicInputFrame,
        ops: &mut u32,
        mut debugger: Option<&mut DapDebugSession>,
    ) -> Result<BlockFlow, ScriptError> {
        let file = self
            .module
            .as_ref()
            .map_or("<luau>", |m| m.source_name.as_str())
            .to_string();

        for stmt in stmts {
            let stmt_line = match stmt {
                Stmt::Local { line, .. }
                | Stmt::AssignVar { line, .. }
                | Stmt::AssignState { line, .. }
                | Stmt::If { line, .. }
                | Stmt::While { line, .. }
                | Stmt::ForNumeric { line, .. }
                | Stmt::Break { line }
                | Stmt::Return { line, .. }
                | Stmt::Evaluate { line, .. } => *line,
            };
            if let Some(dbg) = debugger.as_deref_mut() {
                if dbg.check_statement_trap(&file, stmt_line, locals, &self.state_vars) {
                    return Ok(BlockFlow::Paused);
                }
            }

            match stmt {
                Stmt::Local { name, expr, line } | Stmt::AssignVar { name, expr, line } => {
                    self.charge_op(*line, ops)?;
                    let val = self.eval_expr(expr, locals, world, input, ops)?;
                    locals.insert(name.clone(), val);
                }
                Stmt::AssignState { field, expr, line } => {
                    self.charge_op(*line, ops)?;
                    let val = self.eval_expr(expr, locals, world, input, ops)?;
                    self.state_vars.insert(field.clone(), val);
                }
                Stmt::If {
                    branches,
                    else_body,
                    line,
                } => {
                    self.charge_op(*line, ops)?;
                    let mut matched = false;
                    for (cond, body) in branches {
                        if self.eval_expr(cond, locals, world, input, ops)?.is_truthy() {
                            matched = true;
                            let flow = self.exec_block(
                                body,
                                locals,
                                world,
                                input,
                                ops,
                                debugger.as_deref_mut(),
                            )?;
                            if !matches!(flow, BlockFlow::Normal) {
                                return Ok(flow);
                            }
                            break;
                        }
                    }
                    if !matched {
                        let flow = self.exec_block(
                            else_body,
                            locals,
                            world,
                            input,
                            ops,
                            debugger.as_deref_mut(),
                        )?;
                        if !matches!(flow, BlockFlow::Normal) {
                            return Ok(flow);
                        }
                    }
                }
                Stmt::While { cond, body, line } => {
                    while self.eval_expr(cond, locals, world, input, ops)?.is_truthy() {
                        self.charge_op(*line, ops)?;
                        let flow = self.exec_block(
                            body,
                            locals,
                            world,
                            input,
                            ops,
                            debugger.as_deref_mut(),
                        )?;
                        match flow {
                            BlockFlow::Normal => {}
                            BlockFlow::Break => break,
                            BlockFlow::Return(_) | BlockFlow::Paused => return Ok(flow),
                        }
                    }
                }
                Stmt::ForNumeric {
                    var,
                    start,
                    limit,
                    step,
                    body,
                    line,
                } => {
                    let mut cur = f64::from(
                        self.eval_expr(start, locals, world, input, ops)?
                            .as_f32(&file, *line)?,
                    );
                    let end = f64::from(
                        self.eval_expr(limit, locals, world, input, ops)?
                            .as_f32(&file, *line)?,
                    );
                    let delta = if let Some(s_expr) = step {
                        f64::from(
                            self.eval_expr(s_expr, locals, world, input, ops)?
                                .as_f32(&file, *line)?,
                        )
                    } else {
                        1.0
                    };
                    if delta.abs() < 1e-9 {
                        return Err(make_err(&file, *line, "numeric for loop step cannot be 0"));
                    }
                    while (delta > 0.0 && cur <= end + 1e-9) || (delta < 0.0 && cur >= end - 1e-9) {
                        self.charge_op(*line, ops)?;
                        locals.insert(var.clone(), LuauValue::Number(cur));
                        let flow = self.exec_block(
                            body,
                            locals,
                            world,
                            input,
                            ops,
                            debugger.as_deref_mut(),
                        )?;
                        match flow {
                            BlockFlow::Normal => cur += delta,
                            BlockFlow::Break => break,
                            BlockFlow::Return(_) | BlockFlow::Paused => return Ok(flow),
                        }
                    }
                }
                Stmt::Break { line } => {
                    self.charge_op(*line, ops)?;
                    return Ok(BlockFlow::Break);
                }
                Stmt::Return { expr, line } => {
                    self.charge_op(*line, ops)?;
                    let val = match expr {
                        Some(e) => self.eval_expr(e, locals, world, input, ops)?,
                        None => LuauValue::Nil,
                    };
                    return Ok(BlockFlow::Return(val));
                }
                Stmt::Evaluate { expr, line } => {
                    self.charge_op(*line, ops)?;
                    let _ = self.eval_expr(expr, locals, world, input, ops)?;
                }
            }
        }
        Ok(BlockFlow::Normal)
    }

    fn eval_expr(
        &mut self,
        expr: &Expr,
        locals: &mut BTreeMap<String, LuauValue>,
        world: &mut World,
        input: &DeterministicInputFrame,
        ops: &mut u32,
    ) -> Result<LuauValue, ScriptError> {
        let file = self
            .module
            .as_ref()
            .map_or("<luau>", |m| m.source_name.as_str())
            .to_string();
        match expr {
            Expr::Literal(v) => Ok(*v),
            Expr::Var { name, line } => locals
                .get(name)
                .copied()
                .ok_or_else(|| make_err(&file, *line, format!("undefined variable '{name}'"))),
            Expr::StateField { field } => Ok(self.state_var(field)),
            Expr::VecField { base, axis, line } => {
                let v = self
                    .eval_expr(base, locals, world, input, ops)?
                    .as_vec3(&file, *line)?;
                let comp = match axis {
                    'x' => v.x,
                    'y' => v.y,
                    'z' => v.z,
                    _ => {
                        return Err(make_err(
                            &file,
                            *line,
                            format!("invalid Vec3 component '{axis}'"),
                        ))
                    }
                };
                Ok(LuauValue::Number(f64::from(comp)))
            }
            Expr::Neg { inner, line } => match self.eval_expr(inner, locals, world, input, ops)? {
                LuauValue::Number(n) => Ok(LuauValue::Number(-n)),
                LuauValue::Vec3(v) => Ok(LuauValue::Vec3(-v)),
                other => Err(make_err(&file, *line, format!("cannot negate {other:?}"))),
            },
            Expr::Not { inner } => {
                let v = self.eval_expr(inner, locals, world, input, ops)?;
                Ok(LuauValue::Bool(!v.is_truthy()))
            }
            Expr::Binary { op, lhs, rhs, line } => {
                let left = self.eval_expr(lhs, locals, world, input, ops)?;
                if *op == BinOp::And {
                    return if left.is_truthy() {
                        self.eval_expr(rhs, locals, world, input, ops)
                    } else {
                        Ok(left)
                    };
                }
                if *op == BinOp::Or {
                    return if left.is_truthy() {
                        Ok(left)
                    } else {
                        self.eval_expr(rhs, locals, world, input, ops)
                    };
                }
                let right = self.eval_expr(rhs, locals, world, input, ops)?;
                eval_binary_values(&file, *line, *op, left, right)
            }
            Expr::Call { target, args, line } => {
                self.charge_op(*line, ops)?;
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, locals, world, input, ops)?);
                }
                self.dispatch_call(&file, *line, target, &eval_args, world, input, ops)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_call(
        &mut self,
        file: &str,
        line: u32,
        target: &str,
        args: &[LuauValue],
        world: &mut World,
        input: &DeterministicInputFrame,
        ops: &mut u32,
    ) -> Result<LuauValue, ScriptError> {
        if let Some(res) = dispatch_host_builtin(file, line, target, args, world, input) {
            return res;
        }
        let Some(func) = self
            .module
            .as_ref()
            .and_then(|m| m.functions.get(target).cloned())
        else {
            return Err(make_err(
                file,
                line,
                format!("unknown host or script function '{target}'"),
            ));
        };
        let mut child_locals = BTreeMap::new();
        for (i, p) in func.params.iter().enumerate() {
            child_locals.insert(p.clone(), args.get(i).copied().unwrap_or(LuauValue::Nil));
        }
        Ok(
            match self.exec_block(&func.body, &mut child_locals, world, input, ops, None)? {
                BlockFlow::Return(v) => v,
                BlockFlow::Normal | BlockFlow::Break | BlockFlow::Paused => LuauValue::Nil,
            },
        )
    }
}

fn dispatch_host_builtin(
    file: &str,
    line: u32,
    target: &str,
    args: &[LuauValue],
    world: &mut World,
    input: &DeterministicInputFrame,
) -> Option<Result<LuauValue, ScriptError>> {
    let first = args.first().copied().unwrap_or(LuauValue::Nil);
    match target {
        "vec3" => Some(if args.len() == 3 {
            Ok(LuauValue::Vec3(Vec3::new(
                match args[0].as_f32(file, line) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                },
                match args[1].as_f32(file, line) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                },
                match args[2].as_f32(file, line) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                },
            )))
        } else {
            Err(make_err(file, line, "vec3(x, y, z) requires 3 arguments"))
        }),
        "world.spawn" => Some(first.as_vec3(file, line).map(|pos| {
            let e = world.spawn();
            world
                .transforms
                .insert_tracked(e, Transform::from_position(pos), world.tick);
            LuauValue::Entity(ScriptRuntime::wrap_entity(e))
        })),
        "world.despawn" => Some(first.as_handle(file, line).and_then(|raw| {
            let e = ScriptRuntime::validate_entity_handle(raw)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            Ok(LuauValue::Bool(world.despawn(e)))
        })),
        "world.position" => Some(first.as_handle(file, line).and_then(|raw| {
            let e = ScriptRuntime::validate_entity_handle(raw)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            world
                .transforms
                .get(e)
                .map(|t| LuauValue::Vec3(t.position))
                .ok_or_else(|| make_err(file, line, "stale or transform-less entity handle"))
        })),
        "world.translate" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "world.translate(entity, delta) requires 2 arguments",
                ));
            }
            let e = ScriptRuntime::validate_entity_handle(args[0].as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            let delta = args[1].as_vec3(file, line)?;
            world
                .transforms
                .get_mut_tracked(e, world.tick)
                .ok_or_else(|| make_err(file, line, "cannot translate destroyed entity"))?
                .position += delta;
            Ok(LuauValue::Nil)
        })()),
        "world.integrate_velocities_batch" => Some(first.as_f32(file, line).map(|dt| {
            let tick = world.tick;
            let mut count = 0u32;
            let velocities = &world.velocities;
            let transforms = &mut world.transforms;
            for (entity, vel) in velocities.iter() {
                if let Some(tr) = transforms.get_mut_tracked(entity, tick) {
                    tr.position += vel.linear * dt;
                    count += 1;
                }
            }
            LuauValue::Number(f64::from(count))
        })),
        "input.axis" => Some(
            first
                .as_f32(file, line)
                .map(|id| LuauValue::Number(f64::from(input.axis_f32(ActionId(id as u16))))),
        ),
        "input.just_pressed" => Some(
            first
                .as_f32(file, line)
                .map(|id| LuauValue::Bool(input.just_pressed(ActionId(id as u16)))),
        ),
        _ => None,
    }
}

fn eval_binary_values(
    file: &str,
    line: u32,
    op: BinOp,
    left: LuauValue,
    right: LuauValue,
) -> Result<LuauValue, ScriptError> {
    match (op, left, right) {
        (BinOp::Add, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Number(a + b)),
        (BinOp::Sub, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Number(a - b)),
        (BinOp::Mul, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Number(a * b)),
        (BinOp::Div, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Number(a / b)),
        (BinOp::Add, LuauValue::Vec3(a), LuauValue::Vec3(b)) => Ok(LuauValue::Vec3(a + b)),
        (BinOp::Sub, LuauValue::Vec3(a), LuauValue::Vec3(b)) => Ok(LuauValue::Vec3(a - b)),
        (BinOp::Mul, LuauValue::Vec3(v), LuauValue::Number(s)) => {
            Ok(LuauValue::Vec3(v * (s as f32)))
        }
        (BinOp::Eq, a, b) => Ok(LuauValue::Bool(a == b)),
        (BinOp::NotEq, a, b) => Ok(LuauValue::Bool(a != b)),
        (BinOp::Lt, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Bool(a < b)),
        (BinOp::Le, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Bool(a <= b)),
        (BinOp::Gt, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Bool(a > b)),
        (BinOp::Ge, LuauValue::Number(a), LuauValue::Number(b)) => Ok(LuauValue::Bool(a >= b)),
        _ => Err(make_err(
            file,
            line,
            format!("unsupported operand types for {op:?}: {left:?} and {right:?}"),
        )),
    }
}
