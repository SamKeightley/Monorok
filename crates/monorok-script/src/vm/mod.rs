//! Luau gameplay parser and deterministic instruction-budgeted interpreter supporting strings,
//! deterministic `BTreeMap` tables/arrays, `#` length, `..` concatenation, `for .. in` iteration,
//! `elseif`, DAP breakpoints, and world/input/audio host calls (`SCR-001`..`SCR-008`).
//! Physics and navmesh builtins dispatch through [`crate::ScriptHost`].

mod parser;
mod value;

pub use parser::compile_luau_script;
pub(crate) use value::{
    eval_binary_values, make_err, validate_table_insertion, Expr, LuauFunc, Stmt,
};
pub use value::{BinOp, CompiledLuauScript, LuauTable, LuauValue};

use std::collections::BTreeMap;
use std::fmt;

use monorok_ecs::World;
use monorok_input::DeterministicInputFrame;

use crate::bytecode::HostBuiltinId;
use crate::dap::DapDebugSession;
use crate::host::{ScriptHost, UnavailableScriptHost};
pub(crate) use crate::host_dispatch::set_entity_audio_emitter;
use crate::host_dispatch::{invoke_host_builtin, reject_blocked_capability};
use crate::{SandboxPolicy, ScriptError};

use self::value::BlockFlow;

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

#[allow(clippy::too_many_arguments)]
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
    let builtin = HostBuiltinId::from_name(target)?;
    if let Err(err) = reject_blocked_capability(sandbox, builtin, file, line) {
        return Some(Err(err));
    }
    Some(invoke_host_builtin(
        builtin, file, line, args, world, input, host,
    ))
}
