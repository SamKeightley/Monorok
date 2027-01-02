//! Luau runtime values, hybrid deterministic tables, AST nodes, table sandbox checks,
//! and binary operator evaluation (SCR-001, SCR-010).

use std::collections::BTreeMap;

use monorok_core::{RawHandle, Vec3};

use crate::{SandboxPolicy, ScriptError};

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

    pub(crate) fn as_f64(&self, file: &str, line: u32) -> Result<f64, ScriptError> {
        match *self {
            Self::Number(n) => Ok(n),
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
pub(super) enum BlockFlow {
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
    pub(super) functions: BTreeMap<String, LuauFunc>,
    pub(super) bytecode_functions: BTreeMap<String, crate::bytecode::BytecodeChunk>,
    pub(super) top_level_bytecode: crate::bytecode::BytecodeChunk,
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
