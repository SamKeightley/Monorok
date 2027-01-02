//! Pratt + recursive-descent Luau parser compiling source tokens into [`CompiledLuauScript`]
//! (`SCR-001`, `SCR-006`).

use std::collections::BTreeMap;

use crate::lexer::{tokenize_luau, Token, TokenKind};
use crate::ScriptError;

use super::value::{make_err, BinOp, CompiledLuauScript, Expr, LuauFunc, LuauValue, Stmt};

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
