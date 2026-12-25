//! Luau gameplay parser and deterministic instruction-budgeted interpreter supporting strings,
//! deterministic `BTreeMap` tables/arrays, `#` length, `..` concatenation, `for .. in` iteration,
//! `elseif`, DAP breakpoints, and world/input/audio host calls (`SCR-001`..`SCR-008`).
//! Physics and navmesh builtins dispatch through [`crate::ScriptHost`].

use std::collections::BTreeMap;
use std::fmt;

use monorok_core::{RawHandle, Vec3};
use monorok_ecs::{AudioEmitter, Entity, Transform, Velocity, World};
use monorok_input::{ActionId, DeterministicInputFrame};

use crate::dap::DapDebugSession;
use crate::host::{ScriptHost, UnavailableScriptHost};
use crate::lexer::{tokenize_luau, Token, TokenKind};
use crate::{
    SandboxPolicy, ScriptAnimParamEvent, ScriptCaptionEvent, ScriptError, ScriptRuntime,
    ScriptSfxEvent, ScriptVfxBurstEvent,
};

/// Hybrid Luau table storing dense `1`-based integer array elements in a contiguous `Vec`,
/// sparse integer keys in a zero-string `BTreeMap<i64, LuauValue>`, and string keys in a
/// deterministic `BTreeMap<String, LuauValue>` (`SCR-001`, `SCR-010`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LuauTable {
    pub array: Vec<LuauValue>,
    pub int_map: BTreeMap<i64, LuauValue>,
    pub map: BTreeMap<String, LuauValue>,
}

impl LuauTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_array_capacity(cap: usize) -> Self {
        Self {
            array: Vec::with_capacity(cap),
            int_map: BTreeMap::new(),
            map: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn total_entries(&self) -> usize {
        self.array
            .iter()
            .filter(|v| !matches!(v, LuauValue::Nil))
            .count()
            + self.int_map.len()
            + self.map.len()
    }

    #[inline]
    #[must_use]
    pub fn get_str(&self, key: &str) -> LuauValue {
        self.map.get(key).cloned().unwrap_or(LuauValue::Nil)
    }

    #[inline]
    pub fn set_str(&mut self, key: String, val: LuauValue) {
        if val == LuauValue::Nil {
            self.map.remove(&key);
        } else {
            self.map.insert(key, val);
        }
    }

    #[inline]
    pub fn set_int(&mut self, key: i64, val: LuauValue) {
        if val == LuauValue::Nil {
            self.int_map.remove(&key);
        } else {
            self.int_map.insert(key, val);
        }
    }

    /// Looks up a key in the `O(1)` dense array part (`1..=N`), sparse `int_map`, or string `map`.
    ///
    /// # Errors
    /// Returns [`ScriptError`] if `key` is neither a number nor a string.
    #[inline]
    pub fn get_value_key(
        &self,
        key: &LuauValue,
        file: &str,
        line: u32,
    ) -> Result<LuauValue, ScriptError> {
        match key {
            LuauValue::Number(n) if (n.fract()).abs() < 1e-9 && *n >= 1.0 => {
                let idx0 = (*n as usize) - 1;
                if let Some(v) = self.array.get(idx0) {
                    if *v != LuauValue::Nil {
                        return Ok(v.clone());
                    }
                }
                let ik = *n as i64;
                if let Some(v) = self.int_map.get(&ik) {
                    return Ok(v.clone());
                }
                Ok(LuauValue::Nil)
            }
            LuauValue::Number(n) => {
                let ik = *n as i64;
                Ok(self.int_map.get(&ik).cloned().unwrap_or(LuauValue::Nil))
            }
            LuauValue::Str(s) => Ok(self.get_str(s)),
            other => Err(make_err(file, line, format!("invalid table key {other:?}"))),
        }
    }

    /// Writes `val` at `key` in the `O(1)` dense array part (`1..=N+1`), sparse `int_map`, or string `map`.
    ///
    /// # Errors
    /// Returns [`ScriptError`] if `key` is neither a number nor a string.
    #[inline]
    pub fn set_value_key(
        &mut self,
        key: &LuauValue,
        val: LuauValue,
        file: &str,
        line: u32,
    ) -> Result<(), ScriptError> {
        match key {
            LuauValue::Number(n) if (n.fract()).abs() < 1e-9 && *n >= 1.0 => {
                let idx0 = (*n as usize) - 1;
                if idx0 < self.array.len() {
                    self.array[idx0] = val;
                    return Ok(());
                }
                if idx0 == self.array.len() && val != LuauValue::Nil {
                    self.array.push(val);
                    return Ok(());
                }
                self.set_int(*n as i64, val);
                Ok(())
            }
            LuauValue::Number(n) => {
                self.set_int(*n as i64, val);
                Ok(())
            }
            LuauValue::Str(s) => {
                self.set_str(s.clone(), val);
                Ok(())
            }
            other => Err(make_err(file, line, format!("invalid table key {other:?}"))),
        }
    }

    #[must_use]
    pub fn luau_len(&self) -> usize {
        let mut n = 0usize;
        while n < self.array.len() && self.array[n] != LuauValue::Nil {
            n += 1;
        }
        while !self.int_map.is_empty() && self.int_map.contains_key(&((n + 1) as i64)) {
            n += 1;
        }
        n
    }

    #[must_use]
    pub fn iter_pairs(&self) -> Vec<(LuauValue, LuauValue)> {
        let mut out = Vec::with_capacity(self.total_entries());
        for (i, v) in self.array.iter().enumerate() {
            if *v != LuauValue::Nil {
                out.push((LuauValue::Number((i + 1) as f64), v.clone()));
            }
        }
        for (&ik, v) in &self.int_map {
            out.push((LuauValue::Number(ik as f64), v.clone()));
        }
        for (k, v) in &self.map {
            let kl = k.parse::<i64>().map_or_else(
                |_| LuauValue::Str(k.clone()),
                |n| LuauValue::Number(n as f64),
            );
            out.push((kl, v.clone()));
        }
        out
    }
}

/// Runtime value inside the sandboxed Luau gameplay interpreter & register VM (`SCR-001`, `SCR-003`).
#[derive(Clone, Debug, PartialEq)]
pub enum LuauValue {
    Undefined,
    Nil,
    Bool(bool),
    Number(f64),
    Str(String),
    Vec3(Vec3),
    Entity(RawHandle),
    Table(LuauTable),
}

impl LuauValue {
    #[must_use]
    pub const fn is_truthy(&self) -> bool {
        !matches!(self, Self::Undefined | Self::Nil | Self::Bool(false))
    }

    pub(crate) fn as_f32(&self, file: &str, line: u32) -> Result<f32, ScriptError> {
        match *self {
            Self::Number(n) => Ok(n as f32),
            _ => Err(make_err(
                file,
                line,
                format!("expected number, got {self:?}"),
            )),
        }
    }

    pub(crate) fn as_vec3(&self, file: &str, line: u32) -> Result<Vec3, ScriptError> {
        match *self {
            Self::Vec3(v) => Ok(v),
            _ => Err(make_err(file, line, format!("expected Vec3, got {self:?}"))),
        }
    }

    pub(crate) fn as_handle(&self, file: &str, line: u32) -> Result<RawHandle, ScriptError> {
        match *self {
            Self::Entity(h) => Ok(h),
            _ => Err(make_err(
                file,
                line,
                format!("expected Entity handle, got {self:?}"),
            )),
        }
    }

    #[must_use]
    pub fn display_string(&self) -> String {
        match self {
            Self::Undefined | Self::Nil => "nil".to_string(),
            Self::Bool(b) => b.to_string(),
            Self::Number(n) => {
                if (n.fract()).abs() < 1e-9 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Self::Str(s) => s.clone(),
            Self::Vec3(v) => format!("vec3({}, {}, {})", v.x, v.y, v.z),
            Self::Entity(h) => format!("entity(0x{:x})", h.packed),
            Self::Table(t) => format!("table({} entries)", t.total_entries()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Concat,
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
pub(crate) enum Expr {
    Literal(LuauValue),
    Var {
        name: String,
        line: u32,
    },
    StateField {
        field: String,
    },
    TableLit {
        entries: Vec<(Option<String>, Expr)>,
        line: u32,
    },
    Member {
        base: Box<Expr>,
        field: String,
        line: u32,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
        line: u32,
    },
    Len {
        inner: Box<Expr>,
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
pub(crate) enum Stmt {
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
    AssignTableField {
        var_name: String,
        is_state: bool,
        key_expr: Expr,
        val_expr: Expr,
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
    ForIn {
        key_var: String,
        val_var: String,
        iter_expr: Expr,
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

impl Stmt {
    pub(crate) const fn line(&self) -> u32 {
        match self {
            Self::Local { line, .. }
            | Self::AssignVar { line, .. }
            | Self::AssignState { line, .. }
            | Self::AssignTableField { line, .. }
            | Self::If { line, .. }
            | Self::While { line, .. }
            | Self::ForNumeric { line, .. }
            | Self::ForIn { line, .. }
            | Self::Break { line }
            | Self::Return { line, .. }
            | Self::Evaluate { line, .. } => *line,
        }
    }
}

#[derive(Clone, Debug)]
enum BlockFlow {
    Normal,
    Break,
    Return(LuauValue),
    Paused,
}

#[derive(Clone, Debug)]
pub(crate) struct LuauFunc {
    pub(crate) params: Vec<String>,
    pub(crate) body: Vec<Stmt>,
}

/// Parsed & register-bytecode-compiled Luau gameplay script (`SCR-001`, `SCR-010`).
#[derive(Clone, Debug)]
pub struct CompiledLuauScript {
    pub source_name: String,
    functions: BTreeMap<String, LuauFunc>,
    bytecode_functions: BTreeMap<String, crate::bytecode::BytecodeChunk>,
    top_level_bytecode: crate::bytecode::BytecodeChunk,
}

pub(crate) fn make_err(file: &str, line: u32, message: impl Into<String>) -> ScriptError {
    let msg = message.into();
    ScriptError {
        file: file.to_string(),
        line,
        traceback: format!("  at {file}:{line}"),
        message: msg,
    }
}

const MAX_PARSE_DEPTH: usize = 64;

struct Parser {
    file: String,
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn with_depth<T>(
        &mut self,
        line: u32,
        f: impl FnOnce(&mut Self) -> Result<T, ScriptError>,
    ) -> Result<T, ScriptError> {
        self.depth = self.depth.saturating_add(1);
        if self.depth > MAX_PARSE_DEPTH {
            self.depth -= 1;
            return Err(make_err(
                &self.file,
                line,
                format!("script exceeded maximum parse nesting depth ({MAX_PARSE_DEPTH})"),
            ));
        }
        let res = f(self);
        self.depth -= 1;
        res
    }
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
            if self.peek().kind == TokenKind::LBrace {
                while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
                    self.bump();
                }
                if self.peek().kind == TokenKind::RBrace {
                    self.bump();
                }
            }
        }
        Ok(())
    }

    fn parse_module(&mut self) -> Result<CompiledLuauScript, ScriptError> {
        let mut functions = BTreeMap::new();
        let mut bytecode_functions = BTreeMap::new();
        let mut top_level = Vec::new();
        while self.peek().kind != TokenKind::Eof {
            if self.peek().kind == TokenKind::KwFunction {
                let (name, func) = self.parse_func_decl()?;
                bytecode_functions.insert(
                    name.clone(),
                    crate::bytecode::compile_luau_func_bytecode(&func),
                );
                functions.insert(name, func);
            } else {
                top_level.push(self.parse_stmt()?);
            }
        }
        let top_level_bytecode = crate::bytecode::compile_top_level_bytecode(&top_level);
        Ok(CompiledLuauScript {
            source_name: self.file.clone(),
            functions,
            bytecode_functions,
            top_level_bytecode,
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
        let line = self.peek().line;
        self.with_depth(line, |p| {
            let mut stmts = Vec::new();
            while p.peek().kind != TokenKind::Eof && !terminators.contains(&p.peek().kind) {
                stmts.push(p.parse_stmt()?);
            }
            Ok(stmts)
        })
    }

    fn parse_for_stmt(&mut self, line: u32) -> Result<Stmt, ScriptError> {
        self.bump();
        let first_var = self.expect_ident()?;
        self.skip_optional_type_annotation()?;
        if self.peek().kind == TokenKind::Comma || self.peek().kind == TokenKind::KwIn {
            let val_var = if self.peek().kind == TokenKind::Comma {
                self.bump();
                let v = self.expect_ident()?;
                self.skip_optional_type_annotation()?;
                v
            } else {
                "_".to_string()
            };
            self.expect(&TokenKind::KwIn)?;
            let iter_expr = self.parse_expr(0)?;
            self.expect(&TokenKind::KwDo)?;
            let body = self.parse_block(&[TokenKind::KwEnd])?;
            self.expect(&TokenKind::KwEnd)?;
            return Ok(Stmt::ForIn {
                key_var: first_var,
                val_var,
                iter_expr,
                body,
                line,
            });
        }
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
            var: first_var,
            start,
            limit,
            step,
            body,
            line,
        })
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
            TokenKind::KwFor => self.parse_for_stmt(line),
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
        if self.peek().kind == TokenKind::LBracket {
            self.bump();
            let key_expr = self.parse_expr(0)?;
            self.expect(&TokenKind::RBracket)?;
            if self.peek().kind == TokenKind::Assign {
                self.bump();
                let val_expr = self.parse_expr(0)?;
                return Ok(Stmt::AssignTableField {
                    var_name: first,
                    is_state: false,
                    key_expr,
                    val_expr,
                    line,
                });
            }
        }
        if self.peek().kind == TokenKind::Dot {
            self.bump();
            let field = self.expect_ident()?;
            if first == "state" && self.peek().kind == TokenKind::Assign {
                self.bump();
                let expr = self.parse_expr(0)?;
                return Ok(Stmt::AssignState { field, expr, line });
            }
            if first == "state" && self.peek().kind == TokenKind::LBracket {
                self.bump();
                let key_expr = self.parse_expr(0)?;
                self.expect(&TokenKind::RBracket)?;
                if self.peek().kind == TokenKind::Assign {
                    self.bump();
                    let val_expr = self.parse_expr(0)?;
                    return Ok(Stmt::AssignTableField {
                        var_name: field,
                        is_state: true,
                        key_expr,
                        val_expr,
                        line,
                    });
                }
            }
            if self.peek().kind == TokenKind::Assign {
                self.bump();
                let val_expr = self.parse_expr(0)?;
                return Ok(Stmt::AssignTableField {
                    var_name: first,
                    is_state: false,
                    key_expr: Expr::Literal(LuauValue::Str(field)),
                    val_expr,
                    line,
                });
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
            TokenKind::Concat => Some((7, 6, BinOp::Concat)),
            TokenKind::Plus => Some((8, 9, BinOp::Add)),
            TokenKind::Minus => Some((8, 9, BinOp::Sub)),
            TokenKind::Star => Some((10, 11, BinOp::Mul)),
            TokenKind::Slash => Some((10, 11, BinOp::Div)),
            _ => None,
        }
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<Expr, ScriptError> {
        let start_line = self.peek().line;
        self.with_depth(start_line, |p| {
            let mut lhs = p.parse_prefix()?;
            loop {
                let line = p.peek().line;
                if p.peek().kind == TokenKind::Dot {
                    p.bump();
                    let field = p.expect_ident()?;
                    lhs = Expr::Member {
                        base: Box::new(lhs),
                        field,
                        line,
                    };
                    continue;
                }
                if p.peek().kind == TokenKind::LBracket {
                    p.bump();
                    let idx = p.parse_expr(0)?;
                    p.expect(&TokenKind::RBracket)?;
                    lhs = Expr::Index {
                        base: Box::new(lhs),
                        index: Box::new(idx),
                        line,
                    };
                    continue;
                }
                let Some((l_bp, r_bp, op)) = Self::infix_binding_power(&p.peek().kind) else {
                    break;
                };
                if l_bp < min_bp {
                    break;
                }
                p.bump();
                let rhs = p.parse_expr(r_bp)?;
                lhs = Expr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    line,
                };
            }
            Ok(lhs)
        })
    }

    fn parse_table_literal(&mut self, line: u32) -> Result<Expr, ScriptError> {
        let mut entries = Vec::new();
        while self.peek().kind != TokenKind::RBrace && self.peek().kind != TokenKind::Eof {
            let saved = self.pos;
            if let TokenKind::Ident(k) = self.peek().kind.clone() {
                self.bump();
                if self.peek().kind == TokenKind::Assign {
                    self.bump();
                    let val = self.parse_expr(0)?;
                    entries.push((Some(k), val));
                } else {
                    self.pos = saved;
                    entries.push((None, self.parse_expr(0)?));
                }
            } else {
                entries.push((None, self.parse_expr(0)?));
            }
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Expr::TableLit { entries, line })
    }

    fn parse_prefix(&mut self) -> Result<Expr, ScriptError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Number(n) => Ok(Expr::Literal(LuauValue::Number(n))),
            TokenKind::Str(s) => Ok(Expr::Literal(LuauValue::Str(s))),
            TokenKind::KwNil => Ok(Expr::Literal(LuauValue::Nil)),
            TokenKind::KwTrue => Ok(Expr::Literal(LuauValue::Bool(true))),
            TokenKind::KwFalse => Ok(Expr::Literal(LuauValue::Bool(false))),
            TokenKind::LBrace => self.parse_table_literal(tok.line),
            TokenKind::Hash => Ok(Expr::Len {
                inner: Box::new(self.parse_expr(12)?),
                line: tok.line,
            }),
            TokenKind::Minus => Ok(Expr::Neg {
                inner: Box::new(self.parse_expr(12)?),
                line: tok.line,
            }),
            TokenKind::KwNot => Ok(Expr::Not {
                inner: Box::new(self.parse_expr(12)?),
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
            let saved_dot = self.pos;
            self.bump();
            let member = self.expect_ident()?;
            if name == "state" && self.peek().kind != TokenKind::LParen {
                return Ok(Expr::StateField { field: member });
            }
            if self.peek().kind == TokenKind::LParen {
                let full_target = format!("{name}.{member}");
                return self.parse_call_args(full_target, line);
            }
            self.pos = saved_dot;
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
        depth: 0,
    };
    parser.parse_module()
}

/// Owns the [`ScriptHost`] installed on a [`LuauVm`] and keeps [`Clone`] / [`Debug`] object-safe.
struct HostSlot {
    inner: Option<Box<dyn ScriptHost>>,
}

impl Default for HostSlot {
    fn default() -> Self {
        Self {
            inner: Some(Box::new(UnavailableScriptHost)),
        }
    }
}

impl Clone for HostSlot {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.as_ref().map(|host| host.duplicate()),
        }
    }
}

impl fmt::Debug for HostSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            Some(host) => f.debug_tuple("HostSlot").field(&host.debug_name()).finish(),
            None => f.debug_tuple("HostSlot").field(&"taken").finish(),
        }
    }
}

/// Live Luau VM hosting register-bytecode modules, reusable register stack, and persistent `state.*` variables (`SCR-005`, `SCR-010`).
#[derive(Clone, Debug, Default)]
pub struct LuauVm {
    pub sandbox: SandboxPolicy,
    state_vars: BTreeMap<String, LuauValue>,
    reg_stack: Vec<LuauValue>,
    module: Option<CompiledLuauScript>,
    reload_count: u32,
    host: HostSlot,
}

impl LuauVm {
    #[must_use]
    pub fn new(sandbox: SandboxPolicy) -> Self {
        Self::with_host(sandbox, UnavailableScriptHost)
    }

    /// Builds a VM whose physics and navmesh builtins call `host`.
    #[must_use]
    pub fn with_host(sandbox: SandboxPolicy, host: impl ScriptHost + 'static) -> Self {
        Self {
            sandbox,
            state_vars: BTreeMap::new(),
            reg_stack: Vec::with_capacity(64),
            module: None,
            reload_count: 0,
            host: HostSlot {
                inner: Some(Box::new(host)),
            },
        }
    }

    /// Replaces the host used by physics and navmesh builtins.
    pub fn set_host(&mut self, host: impl ScriptHost + 'static) {
        self.host.inner = Some(Box::new(host));
    }

    fn borrow_host<R>(&mut self, f: impl FnOnce(&mut Self, &mut dyn ScriptHost) -> R) -> R {
        let mut host = self
            .host
            .inner
            .take()
            .unwrap_or_else(|| Box::new(UnavailableScriptHost));
        let out = f(self, &mut *host);
        self.host.inner = Some(host);
        out
    }

    #[must_use]
    pub const fn reload_count(&self) -> u32 {
        self.reload_count
    }

    #[must_use]
    pub fn bytecode_function_op_count(&self, func_name: &str) -> Option<usize> {
        self.module
            .as_ref()?
            .bytecode_functions
            .get(func_name)
            .map(|c| c.ops.len())
    }

    #[must_use]
    pub fn state_var(&self, key: &str) -> LuauValue {
        self.state_vars.get(key).cloned().unwrap_or(LuauValue::Nil)
    }

    /// Gate for host builtins. Filesystem, network, and OS-environment access stay denied until the
    /// matching [`SandboxPolicy`] flag is set.
    #[must_use]
    pub fn host_capability_allowed(&self, capability: &str) -> bool {
        self.sandbox.host_capability_allowed(capability)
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
        self.module = Some(compiled);
        self.reload_count += 1;

        self.borrow_host(|vm, host| {
            if let Some(module) = &vm.module {
                let mut ops = 0u32;
                crate::bytecode::execute_bytecode_chunk(
                    &module.source_name,
                    &module.top_level_bytecode,
                    &module.bytecode_functions,
                    &vm.sandbox,
                    &mut vm.state_vars,
                    &mut vm.reg_stack,
                    0,
                    0,
                    &[],
                    world,
                    input,
                    host,
                    &mut ops,
                )?;
            }
            Ok(vm.reload_count)
        })
    }

    /// Invokes a named Luau function via the zero-allocation register bytecode VM (`SCR-010`).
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
        self.borrow_host(|vm, host| {
            let Some(module) = &vm.module else {
                return Err(make_err("<unloaded>", 1, "no Luau module loaded"));
            };
            let Some(chunk) = module.bytecode_functions.get(func_name) else {
                return Err(make_err(
                    &module.source_name,
                    1,
                    format!("function '{func_name}' not found"),
                ));
            };
            let mut ops = 0u32;
            crate::bytecode::execute_bytecode_chunk(
                &module.source_name,
                chunk,
                &module.bytecode_functions,
                &vm.sandbox,
                &mut vm.state_vars,
                &mut vm.reg_stack,
                0,
                0,
                args,
                world,
                input,
                host,
                &mut ops,
            )
        })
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
        self.borrow_host(|vm, host| {
            let Some(module) = &vm.module else {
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
                    args.get(idx).cloned().unwrap_or(LuauValue::Nil),
                );
            }
            if let Some(dbg) = debugger.as_deref_mut() {
                dbg.push_frame(func_name, &file, 1);
            }
            let mut ops = 0u32;
            let flow = vm.exec_block(
                &func.body,
                &mut locals,
                world,
                input,
                host,
                &mut ops,
                0,
                debugger.as_deref_mut(),
            )?;
            if let Some(dbg) = debugger {
                dbg.pop_frame();
            }
            Ok(match flow {
                BlockFlow::Return(v) => v,
                BlockFlow::Normal | BlockFlow::Break | BlockFlow::Paused => LuauValue::Nil,
            })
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

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn exec_block(
        &mut self,
        stmts: &[Stmt],
        locals: &mut BTreeMap<String, LuauValue>,
        world: &mut World,
        input: &DeterministicInputFrame,
        host: &mut dyn ScriptHost,
        ops: &mut u32,
        call_depth: u32,
        mut debugger: Option<&mut DapDebugSession>,
    ) -> Result<BlockFlow, ScriptError> {
        let file = self
            .module
            .as_ref()
            .map_or("<luau>", |m| m.source_name.as_str())
            .to_string();

        for stmt in stmts {
            let stmt_line = stmt.line();
            if let Some(dbg) = debugger.as_deref_mut() {
                if dbg.check_statement_trap(&file, stmt_line, locals, &self.state_vars) {
                    return Ok(BlockFlow::Paused);
                }
            }

            match stmt {
                Stmt::Local { name, expr, line } | Stmt::AssignVar { name, expr, line } => {
                    self.charge_op(*line, ops)?;
                    let val = self.eval_expr(expr, locals, world, input, host, ops, call_depth)?;
                    locals.insert(name.clone(), val);
                }
                Stmt::AssignState { field, expr, line } => {
                    self.charge_op(*line, ops)?;
                    let val = self.eval_expr(expr, locals, world, input, host, ops, call_depth)?;
                    self.state_vars.insert(field.clone(), val);
                }
                Stmt::AssignTableField {
                    var_name,
                    is_state,
                    key_expr,
                    val_expr,
                    line,
                } => {
                    self.charge_op(*line, ops)?;
                    let k_val =
                        self.eval_expr(key_expr, locals, world, input, host, ops, call_depth)?;
                    let v =
                        self.eval_expr(val_expr, locals, world, input, host, ops, call_depth)?;
                    let target_slot = if *is_state {
                        self.state_vars.get_mut(var_name)
                    } else {
                        locals.get_mut(var_name)
                    };
                    let Some(LuauValue::Table(tbl)) = target_slot else {
                        return Err(make_err(
                            &file,
                            *line,
                            format!("'{var_name}' is not a table"),
                        ));
                    };
                    validate_table_insertion(tbl, &v, &self.sandbox, &file, *line)?;
                    tbl.set_value_key(&k_val, v, &file, *line)?;
                }
                Stmt::If {
                    branches,
                    else_body,
                    line,
                } => {
                    self.charge_op(*line, ops)?;
                    let mut matched = false;
                    for (cond, body) in branches {
                        if self
                            .eval_expr(cond, locals, world, input, host, ops, call_depth)?
                            .is_truthy()
                        {
                            matched = true;
                            let flow = self.exec_block(
                                body,
                                locals,
                                world,
                                input,
                                host,
                                ops,
                                call_depth,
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
                            host,
                            ops,
                            call_depth,
                            debugger.as_deref_mut(),
                        )?;
                        if !matches!(flow, BlockFlow::Normal) {
                            return Ok(flow);
                        }
                    }
                }
                Stmt::While { cond, body, line } => {
                    while self
                        .eval_expr(cond, locals, world, input, host, ops, call_depth)?
                        .is_truthy()
                    {
                        self.charge_op(*line, ops)?;
                        let flow = self.exec_block(
                            body,
                            locals,
                            world,
                            input,
                            host,
                            ops,
                            call_depth,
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
                        self.eval_expr(start, locals, world, input, host, ops, call_depth)?
                            .as_f32(&file, *line)?,
                    );
                    let end = f64::from(
                        self.eval_expr(limit, locals, world, input, host, ops, call_depth)?
                            .as_f32(&file, *line)?,
                    );
                    let delta = if let Some(s_expr) = step {
                        f64::from(
                            self.eval_expr(s_expr, locals, world, input, host, ops, call_depth)?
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
                            host,
                            ops,
                            call_depth,
                            debugger.as_deref_mut(),
                        )?;
                        match flow {
                            BlockFlow::Normal => cur += delta,
                            BlockFlow::Break => break,
                            BlockFlow::Return(_) | BlockFlow::Paused => return Ok(flow),
                        }
                    }
                }
                Stmt::ForIn {
                    key_var,
                    val_var,
                    iter_expr,
                    body,
                    line,
                } => {
                    let LuauValue::Table(tbl) =
                        self.eval_expr(iter_expr, locals, world, input, host, ops, call_depth)?
                    else {
                        return Err(make_err(&file, *line, "for..in requires a table value"));
                    };
                    for (k_luau, v) in tbl.iter_pairs() {
                        self.charge_op(*line, ops)?;
                        locals.insert(key_var.clone(), k_luau);
                        locals.insert(val_var.clone(), v);
                        let flow = self.exec_block(
                            body,
                            locals,
                            world,
                            input,
                            host,
                            ops,
                            call_depth,
                            debugger.as_deref_mut(),
                        )?;
                        match flow {
                            BlockFlow::Normal => {}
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
                        Some(e) => {
                            self.eval_expr(e, locals, world, input, host, ops, call_depth)?
                        }
                        None => LuauValue::Nil,
                    };
                    return Ok(BlockFlow::Return(val));
                }
                Stmt::Evaluate { expr, line } => {
                    self.charge_op(*line, ops)?;
                    let _ = self.eval_expr(expr, locals, world, input, host, ops, call_depth)?;
                }
            }
        }
        Ok(BlockFlow::Normal)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn eval_expr(
        &mut self,
        expr: &Expr,
        locals: &mut BTreeMap<String, LuauValue>,
        world: &mut World,
        input: &DeterministicInputFrame,
        host: &mut dyn ScriptHost,
        ops: &mut u32,
        call_depth: u32,
    ) -> Result<LuauValue, ScriptError> {
        let file = self
            .module
            .as_ref()
            .map_or("<luau>", |m| m.source_name.as_str())
            .to_string();
        match expr {
            Expr::Literal(v) => Ok(v.clone()),
            Expr::Var { name, line } => locals
                .get(name)
                .cloned()
                .ok_or_else(|| make_err(&file, *line, format!("undefined variable '{name}'"))),
            Expr::StateField { field } => Ok(self.state_var(field)),
            Expr::TableLit { entries, line } => {
                let array_cap = entries.iter().filter(|(k, _)| k.is_none()).count();
                let mut tbl = LuauTable::with_array_capacity(array_cap);
                for (opt_k, val_expr) in entries {
                    let v =
                        self.eval_expr(val_expr, locals, world, input, host, ops, call_depth)?;
                    validate_table_insertion(&tbl, &v, &self.sandbox, &file, *line)?;
                    if let Some(k) = opt_k {
                        tbl.set_str(k.clone(), v);
                    } else {
                        tbl.array.push(v);
                    }
                }
                Ok(LuauValue::Table(tbl))
            }
            Expr::Member { base, field, line } => {
                let b = self.eval_expr(base, locals, world, input, host, ops, call_depth)?;
                match b {
                    LuauValue::Vec3(v) => match field.as_str() {
                        "x" => Ok(LuauValue::Number(f64::from(v.x))),
                        "y" => Ok(LuauValue::Number(f64::from(v.y))),
                        "z" => Ok(LuauValue::Number(f64::from(v.z))),
                        _ => Err(make_err(
                            &file,
                            *line,
                            format!("invalid Vec3 field '{field}'"),
                        )),
                    },
                    LuauValue::Table(tbl) => Ok(tbl.get_str(field)),
                    other => Err(make_err(
                        &file,
                        *line,
                        format!("cannot index field '{field}' on {other:?}"),
                    )),
                }
            }
            Expr::Index { base, index, line } => {
                let b = self.eval_expr(base, locals, world, input, host, ops, call_depth)?;
                let idx_v = self.eval_expr(index, locals, world, input, host, ops, call_depth)?;
                let LuauValue::Table(tbl) = b else {
                    return Err(make_err(&file, *line, "bracket indexing requires a table"));
                };
                tbl.get_value_key(&idx_v, &file, *line)
            }
            Expr::Len { inner, line } => {
                match self.eval_expr(inner, locals, world, input, host, ops, call_depth)? {
                    LuauValue::Str(s) => Ok(LuauValue::Number(s.len() as f64)),
                    LuauValue::Table(tbl) => Ok(LuauValue::Number(tbl.luau_len() as f64)),
                    other => Err(make_err(
                        &file,
                        *line,
                        format!("cannot take length '#' of {other:?}"),
                    )),
                }
            }
            Expr::Neg { inner, line } => {
                match self.eval_expr(inner, locals, world, input, host, ops, call_depth)? {
                    LuauValue::Number(n) => Ok(LuauValue::Number(-n)),
                    LuauValue::Vec3(v) => Ok(LuauValue::Vec3(-v)),
                    other => Err(make_err(&file, *line, format!("cannot negate {other:?}"))),
                }
            }
            Expr::Not { inner } => {
                let v = self.eval_expr(inner, locals, world, input, host, ops, call_depth)?;
                Ok(LuauValue::Bool(!v.is_truthy()))
            }
            Expr::Binary { op, lhs, rhs, line } => {
                let left = self.eval_expr(lhs, locals, world, input, host, ops, call_depth)?;
                if *op == BinOp::And {
                    return if left.is_truthy() {
                        self.eval_expr(rhs, locals, world, input, host, ops, call_depth)
                    } else {
                        Ok(left)
                    };
                }
                if *op == BinOp::Or {
                    return if left.is_truthy() {
                        Ok(left)
                    } else {
                        self.eval_expr(rhs, locals, world, input, host, ops, call_depth)
                    };
                }
                let right = self.eval_expr(rhs, locals, world, input, host, ops, call_depth)?;
                eval_binary_values(
                    &file,
                    *line,
                    *op,
                    left,
                    right,
                    self.sandbox.max_string_bytes,
                )
            }
            Expr::Call { target, args, line } => {
                self.charge_op(*line, ops)?;
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    let v = self.eval_expr(a, locals, world, input, host, ops, call_depth)?;
                    eval_args.push(v);
                }
                self.dispatch_call(
                    &file, *line, target, &eval_args, world, input, host, ops, call_depth,
                )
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
        host: &mut dyn ScriptHost,
        ops: &mut u32,
        call_depth: u32,
    ) -> Result<LuauValue, ScriptError> {
        if let Some(res) =
            dispatch_host_builtin(file, line, self.sandbox, target, args, world, input, host)
        {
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
        let next_depth = call_depth.saturating_add(1);
        if next_depth > self.sandbox.max_call_depth {
            return Err(make_err(
                file,
                line,
                format!(
                    "sandbox violation: script exceeded max_call_depth ({})",
                    self.sandbox.max_call_depth
                ),
            ));
        }
        let mut child_locals = BTreeMap::new();
        for (i, p) in func.params.iter().enumerate() {
            child_locals.insert(p.clone(), args.get(i).cloned().unwrap_or(LuauValue::Nil));
        }
        Ok(
            match self.exec_block(
                &func.body,
                &mut child_locals,
                world,
                input,
                host,
                ops,
                next_depth,
                None,
            )? {
                BlockFlow::Return(v) => v,
                BlockFlow::Normal | BlockFlow::Break | BlockFlow::Paused => LuauValue::Nil,
            },
        )
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_host_builtin(
    file: &str,
    line: u32,
    sandbox: SandboxPolicy,
    target: &str,
    args: &[LuauValue],
    world: &mut World,
    input: &DeterministicInputFrame,
    host: &mut dyn ScriptHost,
) -> Option<Result<LuauValue, ScriptError>> {
    if let Some(builtin) = crate::bytecode::HostBuiltinId::from_name(target) {
        if let Err(err) = crate::bytecode::reject_blocked_capability(sandbox, builtin, file, line) {
            return Some(Err(err));
        }
    }
    let first = args.first().cloned().unwrap_or(LuauValue::Nil);
    match target {
        "tostring" => Some(Ok(LuauValue::Str(first.display_string()))),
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
            if let Some(tr) = world.transforms.get_mut_tracked(e, world.tick) {
                tr.position += delta;
                Ok(LuauValue::Bool(true))
            } else {
                Err(make_err(file, line, "cannot translate destroyed entity"))
            }
        })()),
        "world.set_velocity" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "world.set_velocity(entity, vel) requires 2 arguments",
                ));
            }
            let e = ScriptRuntime::validate_entity_handle(args[0].as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            let vel = args[1].as_vec3(file, line)?;
            if !world.is_alive(e) {
                return Ok(LuauValue::Bool(false));
            }
            world
                .velocities
                .insert_tracked(e, Velocity::from_linear(vel), world.tick);
            Ok(LuauValue::Bool(true))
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
        "physics.cast_ray" => Some((|| {
            if args.len() != 3 {
                return Err(make_err(
                    file,
                    line,
                    "physics.cast_ray(origin, dir, max_dist) requires 3 arguments",
                ));
            }
            let o = args[0].as_vec3(file, line)?;
            let d = args[1].as_vec3(file, line)?;
            let max_d = args[2].as_f32(file, line)?;
            host_cast_ray(host, world, file, line, o, d, max_d)
        })()),
        "audio.play_sfx" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "audio.play_sfx(bus_id, gain_db) requires 2 arguments",
                ));
            }
            let bus = args[0].as_f32(file, line)? as u16;
            let gain_db = args[1].as_f32(file, line)?;
            world.send_event(ScriptSfxEvent {
                bus_id: bus,
                gain_db,
            });
            Ok(LuauValue::Bool(true))
        })()),
        "physics.cast_sphere" => Some((|| {
            if args.len() != 4 {
                return Err(make_err(
                    file,
                    line,
                    "physics.cast_sphere(origin, radius, dir, max_dist) requires 4 arguments",
                ));
            }
            let o = args[0].as_vec3(file, line)?;
            let r = args[1].as_f32(file, line)?;
            let d = args[2].as_vec3(file, line)?;
            let max_d = args[3].as_f32(file, line)?;
            host_cast_sphere(host, world, file, line, o, r, d, max_d)
        })()),
        "physics.apply_impulse" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "physics.apply_impulse(entity, impulse) requires 2 arguments",
                ));
            }
            let e = ScriptRuntime::validate_entity_handle(args[0].as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            let imp = args[1].as_vec3(file, line)?;
            host_apply_impulse(host, world, file, line, e, imp)
        })()),
        "physics.apply_torque_impulse" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "physics.apply_torque_impulse(entity, torque) requires 2 arguments",
                ));
            }
            let e = ScriptRuntime::validate_entity_handle(args[0].as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            let tq = args[1].as_vec3(file, line)?;
            host_apply_torque(host, world, file, line, e, tq)
        })()),
        "audio.set_emitter" => Some((|| {
            if args.len() != 4 {
                return Err(make_err(
                    file,
                    line,
                    "audio.set_emitter(entity, bus_id, gain_db, max_distance) requires 4 arguments",
                ));
            }
            let e = ScriptRuntime::validate_entity_handle(args[0].as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            let bus_id = args[1].as_f32(file, line)? as u16;
            let gain_db = args[2].as_f32(file, line)?;
            let max_dist = args[3].as_f32(file, line)?;
            Ok(LuauValue::Bool(set_entity_audio_emitter(
                world, e, bus_id, gain_db, max_dist,
            )))
        })()),
        "anim.set_param" => Some((|| {
            if args.len() != 3 {
                return Err(make_err(
                    file,
                    line,
                    "anim.set_param(entity, param_id, value) requires 3 arguments",
                ));
            }
            let e = ScriptRuntime::validate_entity_handle(args[0].as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            let param_id = args[1].as_f32(file, line)? as u16;
            let val = args[2].as_f32(file, line)?;
            if !world.is_alive(e) {
                return Ok(LuauValue::Bool(false));
            }
            world.send_event(ScriptAnimParamEvent {
                entity: e,
                param_id,
                value: val,
            });
            Ok(LuauValue::Bool(true))
        })()),
        "vfx.spawn_burst" => Some((|| {
            if args.len() != 3 {
                return Err(make_err(
                    file,
                    line,
                    "vfx.spawn_burst(pos, count, speed) requires 3 arguments",
                ));
            }
            let pos = args[0].as_vec3(file, line)?;
            let count = args[1].as_f32(file, line)?.max(0.0) as u32;
            let speed = args[2].as_f32(file, line)?.max(0.0);
            world.send_event(ScriptVfxBurstEvent {
                position: pos,
                count,
                speed,
            });
            Ok(LuauValue::Number(f64::from(count)))
        })()),
        "ai.find_path_next" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "ai.find_path_next(start, goal) requires 2 arguments",
                ));
            }
            let start = args[0].as_vec3(file, line)?;
            let goal = args[1].as_vec3(file, line)?;
            host_find_path(host, world, file, line, start, goal)
        })()),
        "ui.push_caption" => Some((|| {
            if args.len() != 2 {
                return Err(make_err(
                    file,
                    line,
                    "ui.push_caption(speaker_id, duration) requires 2 arguments",
                ));
            }
            let speaker_id = args[0].as_f32(file, line)? as u16;
            let duration_sec = args[1].as_f32(file, line)?;
            world.send_event(ScriptCaptionEvent {
                speaker_id,
                duration_sec,
            });
            Ok(LuauValue::Bool(true))
        })()),
        _ => None,
    }
}

pub(crate) fn stamp_host_error(file: &str, line: u32, err: ScriptError) -> ScriptError {
    if err.file.is_empty() {
        make_err(file, line, err.message)
    } else {
        err
    }
}

pub(crate) fn host_cast_ray(
    host: &mut dyn ScriptHost,
    world: &World,
    file: &str,
    line: u32,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Result<LuauValue, ScriptError> {
    match host.cast_ray(world, origin, direction, max_distance) {
        Ok(Some(dist)) => Ok(LuauValue::Number(f64::from(dist))),
        Ok(None) => Ok(LuauValue::Nil),
        Err(err) => Err(stamp_host_error(file, line, err)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn host_cast_sphere(
    host: &mut dyn ScriptHost,
    world: &World,
    file: &str,
    line: u32,
    origin: Vec3,
    radius: f32,
    direction: Vec3,
    max_distance: f32,
) -> Result<LuauValue, ScriptError> {
    match host.cast_sphere(world, origin, radius, direction, max_distance) {
        Ok(Some(dist)) => Ok(LuauValue::Number(f64::from(dist))),
        Ok(None) => Ok(LuauValue::Nil),
        Err(err) => Err(stamp_host_error(file, line, err)),
    }
}

pub(crate) fn host_apply_impulse(
    host: &mut dyn ScriptHost,
    world: &mut World,
    file: &str,
    line: u32,
    entity: Entity,
    impulse: Vec3,
) -> Result<LuauValue, ScriptError> {
    host.apply_impulse(world, entity, impulse)
        .map(LuauValue::Bool)
        .map_err(|err| stamp_host_error(file, line, err))
}

pub(crate) fn host_apply_torque(
    host: &mut dyn ScriptHost,
    world: &mut World,
    file: &str,
    line: u32,
    entity: Entity,
    torque: Vec3,
) -> Result<LuauValue, ScriptError> {
    host.apply_torque_impulse(world, entity, torque)
        .map(LuauValue::Bool)
        .map_err(|err| stamp_host_error(file, line, err))
}

pub(crate) fn host_find_path(
    host: &mut dyn ScriptHost,
    world: &World,
    file: &str,
    line: u32,
    start: Vec3,
    goal: Vec3,
) -> Result<LuauValue, ScriptError> {
    host.find_path_next(world, start, goal)
        .map(LuauValue::Vec3)
        .map_err(|err| stamp_host_error(file, line, err))
}

pub(crate) fn set_entity_audio_emitter(
    world: &mut World,
    entity: monorok_ecs::Entity,
    bus_id: u16,
    gain_db: f32,
    max_distance: f32,
) -> bool {
    if !world.is_alive(entity) {
        return false;
    }
    let tick = world.tick;
    world.audio_emitters.insert_tracked(
        entity,
        AudioEmitter {
            bus_id,
            gain_db,
            occluded: false,
            attenuation: (1.0 / max_distance.max(1.0)).clamp(0.01, 1.0),
        },
        tick,
    );
    true
}

fn count_value_nodes_bounded(
    val: &LuauValue,
    depth: usize,
    max_nodes: usize,
    max_depth: usize,
    acc: &mut usize,
) -> Result<(), &'static str> {
    *acc = acc.saturating_add(1);
    if *acc > max_nodes {
        return Err("max_table_nodes");
    }
    if let LuauValue::Table(tbl) = val {
        let next_depth = depth.saturating_add(1);
        if next_depth > max_depth {
            return Err("max_value_depth");
        }
        count_table_nodes_bounded(tbl, next_depth, max_nodes, max_depth, acc)?;
    }
    Ok(())
}

fn count_table_nodes_bounded(
    tbl: &LuauTable,
    depth: usize,
    max_nodes: usize,
    max_depth: usize,
    acc: &mut usize,
) -> Result<(), &'static str> {
    if depth > max_depth {
        return Err("max_value_depth");
    }
    for v in &tbl.array {
        count_value_nodes_bounded(v, depth, max_nodes, max_depth, acc)?;
    }
    for v in tbl.int_map.values() {
        count_value_nodes_bounded(v, depth, max_nodes, max_depth, acc)?;
    }
    for v in tbl.map.values() {
        count_value_nodes_bounded(v, depth, max_nodes, max_depth, acc)?;
    }
    Ok(())
}

/// Rejects table insertions that would exceed [`SandboxPolicy::max_table_nodes`] or
/// [`SandboxPolicy::max_value_depth`], preventing exponential table memory bombs.
pub(crate) fn validate_table_insertion(
    tbl: &LuauTable,
    new_val: &LuauValue,
    sandbox: &SandboxPolicy,
    file: &str,
    line: u32,
) -> Result<(), ScriptError> {
    if matches!(new_val, LuauValue::Nil) {
        return Ok(());
    }
    let max_nodes = sandbox.max_table_nodes;
    let max_depth = sandbox.max_value_depth;
    let shallow_after = tbl
        .array
        .len()
        .saturating_add(tbl.int_map.len())
        .saturating_add(tbl.map.len())
        .saturating_add(1);
    if shallow_after > max_nodes {
        return Err(make_err(
            file,
            line,
            format!("sandbox violation: table size exceeded max_table_nodes ({max_nodes})"),
        ));
    }
    if matches!(new_val, LuauValue::Table(_)) {
        let mut nodes = 1usize;
        let check = count_table_nodes_bounded(tbl, 1, max_nodes, max_depth, &mut nodes)
            .and_then(|()| count_value_nodes_bounded(new_val, 1, max_nodes, max_depth, &mut nodes));
        if let Err(limit_name) = check {
            let cap = if limit_name == "max_value_depth" {
                max_depth
            } else {
                max_nodes
            };
            return Err(make_err(
                file,
                line,
                format!("sandbox violation: nested table exceeded {limit_name} ({cap})"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn eval_binary_values(
    file: &str,
    line: u32,
    op: BinOp,
    left: LuauValue,
    right: LuauValue,
    max_string_bytes: usize,
) -> Result<LuauValue, ScriptError> {
    match (op, left, right) {
        (BinOp::Concat, a, b) => {
            let left_owned;
            let left_str: &str = match &a {
                LuauValue::Str(s) => s.as_str(),
                other => {
                    left_owned = other.display_string();
                    left_owned.as_str()
                }
            };
            let right_owned;
            let right_str: &str = match &b {
                LuauValue::Str(s) => s.as_str(),
                other => {
                    right_owned = other.display_string();
                    right_owned.as_str()
                }
            };
            let total_len = left_str.len().saturating_add(right_str.len());
            if total_len > max_string_bytes {
                return Err(make_err(
                    file,
                    line,
                    format!(
                        "sandbox violation: string length ({total_len} bytes) exceeded max_string_bytes ({max_string_bytes})"
                    ),
                ));
            }
            let mut out = String::with_capacity(total_len);
            out.push_str(left_str);
            out.push_str(right_str);
            Ok(LuauValue::Str(out))
        }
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
        (op_other, l, r) => Err(make_err(
            file,
            line,
            format!("unsupported operand types for {op_other:?}: {l:?} and {r:?}"),
        )),
    }
}
