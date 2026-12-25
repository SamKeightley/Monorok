//! Register-based Luau bytecode compiler and zero-steady-state-allocation virtual machine (`SCR-001`, `SCR-010`).
//!
//! Lowers parsed Luau AST functions into flat register instructions (`BytecodeOp`) with pre-resolved
//! [`HostBuiltinId`] opcodes, interned string symbols, constant pools, and reusable register stacks.

use std::collections::BTreeMap;

use crate::host::ScriptHost;
use crate::vm::{
    eval_binary_values, host_apply_impulse, host_apply_torque, host_cast_ray, host_cast_sphere,
    host_find_path, make_err, set_entity_audio_emitter, validate_table_insertion, BinOp, Expr,
    LuauFunc, LuauTable, LuauValue, Stmt,
};
use crate::{
    SandboxPolicy, ScriptAnimParamEvent, ScriptCaptionEvent, ScriptError, ScriptRuntime,
    ScriptSfxEvent, ScriptVfxBurstEvent,
};
use monorok_core::Vec3;
use monorok_ecs::{Transform, Velocity, World};
use monorok_input::{ActionId, DeterministicInputFrame};

/// Pre-resolved host engine API call avoiding runtime string comparisons (`SCR-002`, `SCR-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostBuiltinId {
    Tostring,
    Vec3New,
    WorldSpawn,
    WorldDespawn,
    WorldPosition,
    WorldTranslate,
    WorldSetVelocity,
    WorldIntegrateVelocitiesBatch,
    InputAxis,
    InputJustPressed,
    PhysicsCastRay,
    PhysicsCastSphere,
    PhysicsApplyImpulse,
    PhysicsApplyTorqueImpulse,
    AudioPlaySfx,
    AudioSetEmitter,
    AnimSetParam,
    VfxSpawnBurst,
    AiFindPathNext,
    UiPushCaption,
}

impl HostBuiltinId {
    /// Every opcode the interpreter dispatches. `tostring` and `vec3` are language helpers
    /// and are not entries in `api/engine.schema.toml`.
    pub const ALL: [Self; 20] = [
        Self::Tostring,
        Self::Vec3New,
        Self::WorldSpawn,
        Self::WorldDespawn,
        Self::WorldPosition,
        Self::WorldTranslate,
        Self::WorldSetVelocity,
        Self::WorldIntegrateVelocitiesBatch,
        Self::InputAxis,
        Self::InputJustPressed,
        Self::PhysicsCastRay,
        Self::PhysicsCastSphere,
        Self::PhysicsApplyImpulse,
        Self::PhysicsApplyTorqueImpulse,
        Self::AudioPlaySfx,
        Self::AudioSetEmitter,
        Self::AnimSetParam,
        Self::VfxSpawnBurst,
        Self::AiFindPathNext,
        Self::UiPushCaption,
    ];

    #[must_use]
    pub const fn qualified_name(self) -> &'static str {
        match self {
            Self::Tostring => "tostring",
            Self::Vec3New => "vec3",
            Self::WorldSpawn => "world.spawn",
            Self::WorldDespawn => "world.despawn",
            Self::WorldPosition => "world.position",
            Self::WorldTranslate => "world.translate",
            Self::WorldSetVelocity => "world.set_velocity",
            Self::WorldIntegrateVelocitiesBatch => "world.integrate_velocities_batch",
            Self::InputAxis => "input.axis",
            Self::InputJustPressed => "input.just_pressed",
            Self::PhysicsCastRay => "physics.cast_ray",
            Self::PhysicsCastSphere => "physics.cast_sphere",
            Self::PhysicsApplyImpulse => "physics.apply_impulse",
            Self::PhysicsApplyTorqueImpulse => "physics.apply_torque_impulse",
            Self::AudioPlaySfx => "audio.play_sfx",
            Self::AudioSetEmitter => "audio.set_emitter",
            Self::AnimSetParam => "anim.set_param",
            Self::VfxSpawnBurst => "vfx.spawn_burst",
            Self::AiFindPathNext => "ai.find_path_next",
            Self::UiPushCaption => "ui.push_caption",
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.qualified_name() == name)
    }
}

/// Flat register-machine instruction executed by [`BytecodeChunk`] (`SCR-001`, `SCR-010`).
#[derive(Clone, Copy, Debug)]
pub enum BytecodeOp {
    ChargeOp {
        line: u32,
    },
    LoadConst {
        dst: u16,
        const_idx: u16,
    },
    LoadNil {
        dst: u16,
    },
    Move {
        dst: u16,
        src: u16,
    },
    CheckDefined {
        reg: u16,
        sym: u16,
        line: u32,
    },
    GetState {
        dst: u16,
        sym: u16,
    },
    SetState {
        sym: u16,
        src: u16,
    },
    NewTable {
        dst: u16,
        array_cap: u16,
    },
    AppendArray {
        tbl: u16,
        src: u16,
    },
    SetTableSym {
        tbl: u16,
        sym: u16,
        src: u16,
    },
    SetVarTableKey {
        tbl_reg: u16,
        key_reg: u16,
        val_reg: u16,
        sym_name: u16,
        line: u32,
    },
    SetStateTableKey {
        state_sym: u16,
        key_reg: u16,
        val_reg: u16,
        line: u32,
    },
    GetMember {
        dst: u16,
        base: u16,
        sym: u16,
        line: u32,
    },
    GetIndex {
        dst: u16,
        base: u16,
        index: u16,
        line: u32,
    },
    Len {
        dst: u16,
        src: u16,
        line: u32,
    },
    Neg {
        dst: u16,
        src: u16,
        line: u32,
    },
    Not {
        dst: u16,
        src: u16,
    },
    Binary {
        dst: u16,
        op: BinOp,
        lhs: u16,
        rhs: u16,
        line: u32,
    },
    AddNum {
        dst: u16,
        lhs: u16,
        rhs: u16,
        line: u32,
    },
    SubNum {
        dst: u16,
        lhs: u16,
        rhs: u16,
        line: u32,
    },
    MulNum {
        dst: u16,
        lhs: u16,
        rhs: u16,
        line: u32,
    },
    LtNum {
        dst: u16,
        lhs: u16,
        rhs: u16,
        line: u32,
    },
    Jump {
        target: u32,
    },
    JumpIfFalse {
        cond: u16,
        target: u32,
    },
    JumpIfTrue {
        cond: u16,
        target: u32,
    },
    ForPrep {
        cur_reg: u16,
        end_reg: u16,
        step_reg: u16,
        exit_target: u32,
        line: u32,
    },
    ForLoop {
        cur_reg: u16,
        end_reg: u16,
        step_reg: u16,
        body_target: u32,
    },
    IterFlattenTable {
        pairs_reg: u16,
        idx_reg: u16,
        src_tbl: u16,
        line: u32,
    },
    IterNext {
        pairs_reg: u16,
        idx_reg: u16,
        key_dst: u16,
        val_dst: u16,
        exit_target: u32,
    },
    CallHost {
        dst: u16,
        builtin: HostBuiltinId,
        arg_base: u16,
        argc: u8,
        line: u32,
    },
    CallScript {
        dst: u16,
        func_sym: u16,
        arg_base: u16,
        argc: u8,
        line: u32,
    },
    Return {
        src: Option<u16>,
    },
}

/// Compiled register bytecode for a single Luau function or top-level module chunk (`SCR-001`).
#[derive(Clone, Debug)]
pub struct BytecodeChunk {
    pub ops: Vec<BytecodeOp>,
    pub constants: Vec<LuauValue>,
    pub symbols: Vec<String>,
    pub num_registers: u16,
    pub param_count: u16,
}

struct ChunkCompiler {
    ops: Vec<BytecodeOp>,
    constants: Vec<LuauValue>,
    symbols: Vec<String>,
    symbol_map: BTreeMap<String, u16>,
    locals: BTreeMap<String, (u16, bool)>,
    locals_high_water: u16,
    next_reg: u16,
    max_reg: u16,
    loop_breaks: Vec<Vec<usize>>,
}

impl ChunkCompiler {
    fn new() -> Self {
        Self {
            ops: Vec::with_capacity(64),
            constants: Vec::with_capacity(16),
            symbols: Vec::with_capacity(16),
            symbol_map: BTreeMap::new(),
            locals: BTreeMap::new(),
            locals_high_water: 0,
            next_reg: 0,
            max_reg: 0,
            loop_breaks: Vec::new(),
        }
    }

    fn rewind_temps(&mut self, saved: u16) {
        self.next_reg = saved.max(self.locals_high_water);
    }

    fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        self.max_reg = self.max_reg.max(self.next_reg);
        r
    }

    fn alloc_contiguous(&mut self, n: u16) -> u16 {
        let base = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(n);
        self.max_reg = self.max_reg.max(self.next_reg);
        base
    }

    fn intern_sym(&mut self, s: &str) -> u16 {
        if let Some(&id) = self.symbol_map.get(s) {
            return id;
        }
        let id = self.symbols.len() as u16;
        self.symbols.push(s.to_string());
        self.symbol_map.insert(s.to_string(), id);
        id
    }

    fn add_const(&mut self, val: LuauValue) -> u16 {
        if let Some(pos) = self.constants.iter().position(|c| c == &val) {
            return pos as u16;
        }
        let idx = self.constants.len() as u16;
        self.constants.push(val);
        idx
    }

    fn get_or_declare_local(&mut self, name: &str, initialized: bool) -> u16 {
        if let Some(&(r, init)) = self.locals.get(name) {
            if initialized && !init {
                self.locals.insert(name.to_string(), (r, true));
            }
            return r;
        }
        let r = self.alloc_reg();
        self.locals_high_water = self.locals_high_water.max(r.saturating_add(1));
        self.locals.insert(name.to_string(), (r, initialized));
        r
    }

    fn compile_func(mut self, func: &LuauFunc) -> BytecodeChunk {
        for p in &func.params {
            let _ = self.get_or_declare_local(p, true);
        }
        let param_count = func.params.len() as u16;
        self.compile_block(&func.body);
        self.ops.push(BytecodeOp::Return { src: None });
        BytecodeChunk {
            ops: self.ops,
            constants: self.constants,
            symbols: self.symbols,
            num_registers: self.max_reg.max(param_count).max(1),
            param_count,
        }
    }

    fn compile_top_level(mut self, stmts: &[Stmt]) -> BytecodeChunk {
        self.compile_block(stmts);
        self.ops.push(BytecodeOp::Return { src: None });
        BytecodeChunk {
            ops: self.ops,
            constants: self.constants,
            symbols: self.symbols,
            num_registers: self.max_reg.max(1),
            param_count: 0,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn compile_block(&mut self, stmts: &[Stmt]) {
        if let Some(first_line) = stmts.first().map(Stmt::line) {
            self.ops.push(BytecodeOp::ChargeOp { line: first_line });
        }
        for stmt in stmts {
            match stmt {
                Stmt::Local { name, expr, .. } | Stmt::AssignVar { name, expr, .. } => {
                    let saved = self.next_reg;
                    let src = self.compile_expr(expr);
                    self.rewind_temps(saved);
                    let dst = self.get_or_declare_local(name, true);
                    if dst != src {
                        self.ops.push(BytecodeOp::Move { dst, src });
                    }
                }
                Stmt::AssignState { field, expr, .. } => {
                    let saved = self.next_reg;
                    let src = self.compile_expr(expr);
                    let sym = self.intern_sym(field);
                    self.ops.push(BytecodeOp::SetState { sym, src });
                    self.rewind_temps(saved);
                }
                Stmt::AssignTableField {
                    var_name,
                    is_state,
                    key_expr,
                    val_expr,
                    line,
                } => {
                    let saved = self.next_reg;
                    let key_reg = self.compile_expr(key_expr);
                    let val_reg = self.compile_expr(val_expr);
                    if *is_state {
                        let state_sym = self.intern_sym(var_name);
                        self.ops.push(BytecodeOp::SetStateTableKey {
                            state_sym,
                            key_reg,
                            val_reg,
                            line: *line,
                        });
                    } else {
                        let sym_name = self.intern_sym(var_name);
                        let tbl_reg = self.get_or_declare_local(var_name, false);
                        self.ops.push(BytecodeOp::SetVarTableKey {
                            tbl_reg,
                            key_reg,
                            val_reg,
                            sym_name,
                            line: *line,
                        });
                    }
                    self.rewind_temps(saved);
                }
                Stmt::If {
                    branches,
                    else_body,
                    ..
                } => {
                    let mut end_jumps = Vec::with_capacity(branches.len());
                    for (cond, body) in branches {
                        let saved = self.next_reg;
                        let cond_reg = self.compile_expr(cond);
                        self.rewind_temps(saved);
                        let jfalse_idx = self.ops.len();
                        self.ops.push(BytecodeOp::JumpIfFalse {
                            cond: cond_reg,
                            target: 0,
                        });
                        self.compile_block(body);
                        let jend_idx = self.ops.len();
                        self.ops.push(BytecodeOp::Jump { target: 0 });
                        end_jumps.push(jend_idx);
                        let next_pc = self.ops.len() as u32;
                        self.ops[jfalse_idx] = BytecodeOp::JumpIfFalse {
                            cond: cond_reg,
                            target: next_pc,
                        };
                    }
                    self.compile_block(else_body);
                    let end_pc = self.ops.len() as u32;
                    for j_idx in end_jumps {
                        self.ops[j_idx] = BytecodeOp::Jump { target: end_pc };
                    }
                }
                Stmt::While { cond, body, line } => {
                    let loop_start = self.ops.len() as u32;
                    let saved = self.next_reg;
                    let cond_reg = self.compile_expr(cond);
                    self.rewind_temps(saved);
                    let jexit_idx = self.ops.len();
                    self.ops.push(BytecodeOp::JumpIfFalse {
                        cond: cond_reg,
                        target: 0,
                    });
                    self.ops.push(BytecodeOp::ChargeOp { line: *line });
                    self.loop_breaks.push(Vec::new());
                    self.compile_block(body);
                    self.ops.push(BytecodeOp::Jump { target: loop_start });
                    let exit_pc = self.ops.len() as u32;
                    self.ops[jexit_idx] = BytecodeOp::JumpIfFalse {
                        cond: cond_reg,
                        target: exit_pc,
                    };
                    if let Some(breaks) = self.loop_breaks.pop() {
                        for b_idx in breaks {
                            self.ops[b_idx] = BytecodeOp::Jump { target: exit_pc };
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
                    let var_reg = self.get_or_declare_local(var, true);
                    let cur_reg = self.alloc_reg();
                    let end_reg = self.alloc_reg();
                    let step_reg = self.alloc_reg();

                    let s_val = self.compile_expr(start);
                    self.ops.push(BytecodeOp::Move {
                        dst: cur_reg,
                        src: s_val,
                    });
                    let e_val = self.compile_expr(limit);
                    self.ops.push(BytecodeOp::Move {
                        dst: end_reg,
                        src: e_val,
                    });
                    if let Some(st_expr) = step {
                        let st_val = self.compile_expr(st_expr);
                        self.ops.push(BytecodeOp::Move {
                            dst: step_reg,
                            src: st_val,
                        });
                    } else {
                        let one_k = self.add_const(LuauValue::Number(1.0));
                        self.ops.push(BytecodeOp::LoadConst {
                            dst: step_reg,
                            const_idx: one_k,
                        });
                    }

                    let prep_idx = self.ops.len();
                    self.ops.push(BytecodeOp::ForPrep {
                        cur_reg,
                        end_reg,
                        step_reg,
                        exit_target: 0,
                        line: *line,
                    });
                    let body_pc = self.ops.len() as u32;
                    self.ops.push(BytecodeOp::ChargeOp { line: *line });
                    self.ops.push(BytecodeOp::Move {
                        dst: var_reg,
                        src: cur_reg,
                    });
                    self.loop_breaks.push(Vec::new());
                    self.compile_block(body);
                    self.ops.push(BytecodeOp::ForLoop {
                        cur_reg,
                        end_reg,
                        step_reg,
                        body_target: body_pc,
                    });
                    let exit_pc = self.ops.len() as u32;
                    self.ops[prep_idx] = BytecodeOp::ForPrep {
                        cur_reg,
                        end_reg,
                        step_reg,
                        exit_target: exit_pc,
                        line: *line,
                    };
                    if let Some(breaks) = self.loop_breaks.pop() {
                        for b_idx in breaks {
                            self.ops[b_idx] = BytecodeOp::Jump { target: exit_pc };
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
                    let key_dst = self.get_or_declare_local(key_var, true);
                    let val_dst = self.get_or_declare_local(val_var, true);
                    let pairs_reg = self.alloc_reg();
                    let idx_reg = self.alloc_reg();
                    let src_tbl = self.compile_expr(iter_expr);
                    self.ops.push(BytecodeOp::IterFlattenTable {
                        pairs_reg,
                        idx_reg,
                        src_tbl,
                        line: *line,
                    });
                    let iter_pc = self.ops.len() as u32;
                    let next_op_idx = self.ops.len();
                    self.ops.push(BytecodeOp::IterNext {
                        pairs_reg,
                        idx_reg,
                        key_dst,
                        val_dst,
                        exit_target: 0,
                    });
                    self.ops.push(BytecodeOp::ChargeOp { line: *line });
                    self.loop_breaks.push(Vec::new());
                    self.compile_block(body);
                    self.ops.push(BytecodeOp::Jump { target: iter_pc });
                    let exit_pc = self.ops.len() as u32;
                    self.ops[next_op_idx] = BytecodeOp::IterNext {
                        pairs_reg,
                        idx_reg,
                        key_dst,
                        val_dst,
                        exit_target: exit_pc,
                    };
                    if let Some(breaks) = self.loop_breaks.pop() {
                        for b_idx in breaks {
                            self.ops[b_idx] = BytecodeOp::Jump { target: exit_pc };
                        }
                    }
                }
                Stmt::Break { line } => {
                    self.ops.push(BytecodeOp::ChargeOp { line: *line });
                    let j_idx = self.ops.len();
                    self.ops.push(BytecodeOp::Jump { target: 0 });
                    if let Some(top) = self.loop_breaks.last_mut() {
                        top.push(j_idx);
                    }
                }
                Stmt::Return { expr, line } => {
                    self.ops.push(BytecodeOp::ChargeOp { line: *line });
                    let saved = self.next_reg;
                    let src = expr.as_ref().map(|e| self.compile_expr(e));
                    self.ops.push(BytecodeOp::Return { src });
                    self.rewind_temps(saved);
                }
                Stmt::Evaluate { expr, line } => {
                    self.ops.push(BytecodeOp::ChargeOp { line: *line });
                    let saved = self.next_reg;
                    let _ = self.compile_expr(expr);
                    self.rewind_temps(saved);
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn compile_expr(&mut self, expr: &Expr) -> u16 {
        match expr {
            Expr::Literal(LuauValue::Nil) => {
                let dst = self.alloc_reg();
                self.ops.push(BytecodeOp::LoadNil { dst });
                dst
            }
            Expr::Literal(v) => {
                let dst = self.alloc_reg();
                let const_idx = self.add_const(v.clone());
                self.ops.push(BytecodeOp::LoadConst { dst, const_idx });
                dst
            }
            Expr::Var { name, line } => {
                if let Some(&(r, true)) = self.locals.get(name) {
                    r
                } else {
                    let sym = self.intern_sym(name);
                    let r = self.get_or_declare_local(name, false);
                    self.ops.push(BytecodeOp::CheckDefined {
                        reg: r,
                        sym,
                        line: *line,
                    });
                    r
                }
            }
            Expr::StateField { field } => {
                let dst = self.alloc_reg();
                let sym = self.intern_sym(field);
                self.ops.push(BytecodeOp::GetState { dst, sym });
                dst
            }
            Expr::TableLit { entries, .. } => {
                let dst = self.alloc_reg();
                let array_cap = entries.iter().filter(|(k, _)| k.is_none()).count() as u16;
                self.ops.push(BytecodeOp::NewTable { dst, array_cap });
                for (opt_k, val_e) in entries {
                    let saved = self.next_reg;
                    let src = self.compile_expr(val_e);
                    if let Some(k) = opt_k {
                        let sym = self.intern_sym(k);
                        self.ops
                            .push(BytecodeOp::SetTableSym { tbl: dst, sym, src });
                    } else {
                        self.ops.push(BytecodeOp::AppendArray { tbl: dst, src });
                    }
                    self.rewind_temps(saved);
                }
                dst
            }
            Expr::Member { base, field, line } => {
                let base_r = self.compile_expr(base);
                let dst = self.alloc_reg();
                let sym = self.intern_sym(field);
                self.ops.push(BytecodeOp::GetMember {
                    dst,
                    base: base_r,
                    sym,
                    line: *line,
                });
                dst
            }
            Expr::Index { base, index, line } => {
                let base_r = self.compile_expr(base);
                let idx_r = self.compile_expr(index);
                let dst = self.alloc_reg();
                self.ops.push(BytecodeOp::GetIndex {
                    dst,
                    base: base_r,
                    index: idx_r,
                    line: *line,
                });
                dst
            }
            Expr::Len { inner, line } => {
                let src = self.compile_expr(inner);
                let dst = self.alloc_reg();
                self.ops.push(BytecodeOp::Len {
                    dst,
                    src,
                    line: *line,
                });
                dst
            }
            Expr::Neg { inner, line } => {
                let src = self.compile_expr(inner);
                let dst = self.alloc_reg();
                self.ops.push(BytecodeOp::Neg {
                    dst,
                    src,
                    line: *line,
                });
                dst
            }
            Expr::Not { inner } => {
                let src = self.compile_expr(inner);
                let dst = self.alloc_reg();
                self.ops.push(BytecodeOp::Not { dst, src });
                dst
            }
            Expr::Binary { op, lhs, rhs, line } => {
                if *op == BinOp::And {
                    let dst = self.alloc_reg();
                    let l_r = self.compile_expr(lhs);
                    self.ops.push(BytecodeOp::Move { dst, src: l_r });
                    let j_idx = self.ops.len();
                    self.ops.push(BytecodeOp::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    });
                    let r_r = self.compile_expr(rhs);
                    self.ops.push(BytecodeOp::Move { dst, src: r_r });
                    let end_pc = self.ops.len() as u32;
                    self.ops[j_idx] = BytecodeOp::JumpIfFalse {
                        cond: dst,
                        target: end_pc,
                    };
                    return dst;
                }
                if *op == BinOp::Or {
                    let dst = self.alloc_reg();
                    let l_r = self.compile_expr(lhs);
                    self.ops.push(BytecodeOp::Move { dst, src: l_r });
                    let j_idx = self.ops.len();
                    self.ops.push(BytecodeOp::JumpIfTrue {
                        cond: dst,
                        target: 0,
                    });
                    let r_r = self.compile_expr(rhs);
                    self.ops.push(BytecodeOp::Move { dst, src: r_r });
                    let end_pc = self.ops.len() as u32;
                    self.ops[j_idx] = BytecodeOp::JumpIfTrue {
                        cond: dst,
                        target: end_pc,
                    };
                    return dst;
                }
                let l_r = self.compile_expr(lhs);
                let r_r = self.compile_expr(rhs);
                let dst = self.alloc_reg();
                match *op {
                    BinOp::Add => self.ops.push(BytecodeOp::AddNum {
                        dst,
                        lhs: l_r,
                        rhs: r_r,
                        line: *line,
                    }),
                    BinOp::Sub => self.ops.push(BytecodeOp::SubNum {
                        dst,
                        lhs: l_r,
                        rhs: r_r,
                        line: *line,
                    }),
                    BinOp::Mul => self.ops.push(BytecodeOp::MulNum {
                        dst,
                        lhs: l_r,
                        rhs: r_r,
                        line: *line,
                    }),
                    BinOp::Lt => self.ops.push(BytecodeOp::LtNum {
                        dst,
                        lhs: l_r,
                        rhs: r_r,
                        line: *line,
                    }),
                    _ => self.ops.push(BytecodeOp::Binary {
                        dst,
                        op: *op,
                        lhs: l_r,
                        rhs: r_r,
                        line: *line,
                    }),
                }
                dst
            }
            Expr::Call { target, args, line } => {
                self.ops.push(BytecodeOp::ChargeOp { line: *line });
                let dst = self.alloc_reg();
                let argc = args.len().min(16);
                let arg_base = self.alloc_contiguous(argc as u16);
                for (i, a) in args.iter().take(argc).enumerate() {
                    let saved = self.next_reg;
                    let r = self.compile_expr(a);
                    let slot = arg_base + (i as u16);
                    if r != slot {
                        self.ops.push(BytecodeOp::Move { dst: slot, src: r });
                    }
                    self.rewind_temps(saved);
                }
                if let Some(builtin) = HostBuiltinId::from_name(target) {
                    self.ops.push(BytecodeOp::CallHost {
                        dst,
                        builtin,
                        arg_base,
                        argc: argc as u8,
                        line: *line,
                    });
                } else {
                    let func_sym = self.intern_sym(target);
                    self.ops.push(BytecodeOp::CallScript {
                        dst,
                        func_sym,
                        arg_base,
                        argc: argc as u8,
                        line: *line,
                    });
                }
                self.rewind_temps(dst.saturating_add(1));
                dst
            }
        }
    }
}

#[must_use]
pub(crate) fn compile_luau_func_bytecode(func: &LuauFunc) -> BytecodeChunk {
    ChunkCompiler::new().compile_func(func)
}

#[must_use]
pub(crate) fn compile_top_level_bytecode(stmts: &[Stmt]) -> BytecodeChunk {
    ChunkCompiler::new().compile_top_level(stmts)
}

/// Executes a [`BytecodeChunk`] over a reusable register slice `[base..base + num_registers]`
/// with zero steady-state heap allocations (`SCR-010`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]
pub(crate) fn execute_bytecode_chunk(
    file: &str,
    chunk: &BytecodeChunk,
    all_chunks: &BTreeMap<String, BytecodeChunk>,
    sandbox: &SandboxPolicy,
    state_vars: &mut BTreeMap<String, LuauValue>,
    reg_stack: &mut Vec<LuauValue>,
    frame_base: usize,
    call_depth: u32,
    args: &[LuauValue],
    world: &mut World,
    input: &DeterministicInputFrame,
    host: &mut dyn ScriptHost,
    ops_count: &mut u32,
) -> Result<LuauValue, ScriptError> {
    let needed = frame_base + usize::from(chunk.num_registers);
    if reg_stack.len() < needed {
        reg_stack.resize(needed, LuauValue::Undefined);
    } else {
        reg_stack[frame_base..needed].fill(LuauValue::Undefined);
    }
    let p_count = usize::from(chunk.param_count);
    for i in 0..p_count {
        reg_stack[frame_base + i] = args.get(i).cloned().unwrap_or(LuauValue::Nil);
    }

    let code = &chunk.ops;
    let mut pc = 0usize;
    let mut last_line = 1u32;
    while pc < code.len() {
        let ins = code[pc];
        pc += 1;
        match ins {
            BytecodeOp::ChargeOp { line } => {
                last_line = line;
                *ops_count += 1;
                if *ops_count > sandbox.max_ops_per_tick {
                    return Err(make_err(
                        file,
                        line,
                        format!(
                            "script exceeded max_ops_per_tick budget ({})",
                            sandbox.max_ops_per_tick
                        ),
                    ));
                }
            }
            BytecodeOp::LoadConst { dst, const_idx } => {
                reg_stack[frame_base + usize::from(dst)] =
                    chunk.constants[usize::from(const_idx)].clone();
            }
            BytecodeOp::LoadNil { dst } => {
                reg_stack[frame_base + usize::from(dst)] = LuauValue::Nil;
            }
            BytecodeOp::Move { dst, src } => {
                reg_stack[frame_base + usize::from(dst)] =
                    reg_stack[frame_base + usize::from(src)].clone();
            }
            BytecodeOp::CheckDefined { reg, sym, line } => {
                if matches!(
                    reg_stack[frame_base + usize::from(reg)],
                    LuauValue::Undefined
                ) {
                    let name = &chunk.symbols[usize::from(sym)];
                    return Err(make_err(file, line, format!("undefined variable '{name}'")));
                }
            }
            BytecodeOp::GetState { dst, sym } => {
                let key = &chunk.symbols[usize::from(sym)];
                reg_stack[frame_base + usize::from(dst)] =
                    state_vars.get(key).cloned().unwrap_or(LuauValue::Nil);
            }
            BytecodeOp::SetState { sym, src } => {
                let val = reg_stack[frame_base + usize::from(src)].clone();
                let key = &chunk.symbols[usize::from(sym)];
                if let Some(slot) = state_vars.get_mut(key) {
                    *slot = val;
                } else {
                    state_vars.insert(key.clone(), val);
                }
            }
            BytecodeOp::NewTable { dst, array_cap } => {
                reg_stack[frame_base + usize::from(dst)] =
                    LuauValue::Table(LuauTable::with_array_capacity(usize::from(array_cap)));
            }
            BytecodeOp::AppendArray { tbl, src } => {
                let tbl_idx = frame_base + usize::from(tbl);
                let src_idx = frame_base + usize::from(src);
                if let LuauValue::Table(ref t) = reg_stack[tbl_idx] {
                    validate_table_insertion(t, &reg_stack[src_idx], sandbox, file, last_line)?;
                }
                let v = reg_stack[src_idx].clone();
                if let LuauValue::Table(ref mut t) = reg_stack[tbl_idx] {
                    t.array.push(v);
                }
            }
            BytecodeOp::SetTableSym { tbl, sym, src } => {
                let tbl_idx = frame_base + usize::from(tbl);
                let src_idx = frame_base + usize::from(src);
                if let LuauValue::Table(ref t) = reg_stack[tbl_idx] {
                    validate_table_insertion(t, &reg_stack[src_idx], sandbox, file, last_line)?;
                }
                let v = reg_stack[src_idx].clone();
                let key = chunk.symbols[usize::from(sym)].clone();
                if let LuauValue::Table(ref mut t) = reg_stack[tbl_idx] {
                    t.set_str(key, v);
                }
            }
            BytecodeOp::SetVarTableKey {
                tbl_reg,
                key_reg,
                val_reg,
                sym_name,
                line,
            } => {
                let tbl_idx = frame_base + usize::from(tbl_reg);
                let val_idx = frame_base + usize::from(val_reg);
                let LuauValue::Table(ref t) = reg_stack[tbl_idx] else {
                    let vn = &chunk.symbols[usize::from(sym_name)];
                    return Err(make_err(file, line, format!("'{vn}' is not a table")));
                };
                validate_table_insertion(t, &reg_stack[val_idx], sandbox, file, line)?;
                let k = reg_stack[frame_base + usize::from(key_reg)].clone();
                let v = reg_stack[val_idx].clone();
                if let LuauValue::Table(ref mut t) = reg_stack[tbl_idx] {
                    t.set_value_key(&k, v, file, line)?;
                }
            }
            BytecodeOp::SetStateTableKey {
                state_sym,
                key_reg,
                val_reg,
                line,
            } => {
                let val_idx = frame_base + usize::from(val_reg);
                let sn = &chunk.symbols[usize::from(state_sym)];
                let Some(LuauValue::Table(t)) = state_vars.get(sn) else {
                    return Err(make_err(file, line, format!("'{sn}' is not a table")));
                };
                validate_table_insertion(t, &reg_stack[val_idx], sandbox, file, line)?;
                let k = reg_stack[frame_base + usize::from(key_reg)].clone();
                let v = reg_stack[val_idx].clone();
                if let Some(LuauValue::Table(t)) = state_vars.get_mut(sn) {
                    t.set_value_key(&k, v, file, line)?;
                }
            }
            BytecodeOp::GetMember {
                dst,
                base,
                sym,
                line,
            } => {
                let field = &chunk.symbols[usize::from(sym)];
                let out = match &reg_stack[frame_base + usize::from(base)] {
                    LuauValue::Vec3(v) => match field.as_str() {
                        "x" => LuauValue::Number(f64::from(v.x)),
                        "y" => LuauValue::Number(f64::from(v.y)),
                        "z" => LuauValue::Number(f64::from(v.z)),
                        _ => {
                            return Err(make_err(
                                file,
                                line,
                                format!("invalid Vec3 field '{field}'"),
                            ))
                        }
                    },
                    LuauValue::Table(t) => t.get_str(field),
                    other => {
                        return Err(make_err(
                            file,
                            line,
                            format!("cannot index field '{field}' on {other:?}"),
                        ))
                    }
                };
                reg_stack[frame_base + usize::from(dst)] = out;
            }
            BytecodeOp::GetIndex {
                dst,
                base,
                index,
                line,
            } => {
                let out = {
                    let b = &reg_stack[frame_base + usize::from(base)];
                    let idx_v = &reg_stack[frame_base + usize::from(index)];
                    let LuauValue::Table(t) = b else {
                        return Err(make_err(file, line, "bracket indexing requires a table"));
                    };
                    t.get_value_key(idx_v, file, line)?
                };
                reg_stack[frame_base + usize::from(dst)] = out;
            }
            BytecodeOp::Len { dst, src, line } => {
                let n = match &reg_stack[frame_base + usize::from(src)] {
                    LuauValue::Str(s) => s.len() as f64,
                    LuauValue::Table(t) => t.luau_len() as f64,
                    other => {
                        return Err(make_err(
                            file,
                            line,
                            format!("cannot take length '#' of {other:?}"),
                        ))
                    }
                };
                reg_stack[frame_base + usize::from(dst)] = LuauValue::Number(n);
            }
            BytecodeOp::Neg { dst, src, line } => {
                let out = match &reg_stack[frame_base + usize::from(src)] {
                    LuauValue::Number(n) => LuauValue::Number(-*n),
                    LuauValue::Vec3(v) => LuauValue::Vec3(-*v),
                    other => return Err(make_err(file, line, format!("cannot negate {other:?}"))),
                };
                reg_stack[frame_base + usize::from(dst)] = out;
            }
            BytecodeOp::Not { dst, src } => {
                let b = !reg_stack[frame_base + usize::from(src)].is_truthy();
                reg_stack[frame_base + usize::from(dst)] = LuauValue::Bool(b);
            }
            BytecodeOp::AddNum {
                dst,
                lhs,
                rhs,
                line,
            } => {
                if let (LuauValue::Number(a), LuauValue::Number(b)) = (
                    &reg_stack[frame_base + usize::from(lhs)],
                    &reg_stack[frame_base + usize::from(rhs)],
                ) {
                    reg_stack[frame_base + usize::from(dst)] = LuauValue::Number(*a + *b);
                } else {
                    let l = reg_stack[frame_base + usize::from(lhs)].clone();
                    let r = reg_stack[frame_base + usize::from(rhs)].clone();
                    reg_stack[frame_base + usize::from(dst)] =
                        eval_binary_values(file, line, BinOp::Add, l, r, sandbox.max_string_bytes)?;
                }
            }
            BytecodeOp::SubNum {
                dst,
                lhs,
                rhs,
                line,
            } => {
                if let (LuauValue::Number(a), LuauValue::Number(b)) = (
                    &reg_stack[frame_base + usize::from(lhs)],
                    &reg_stack[frame_base + usize::from(rhs)],
                ) {
                    reg_stack[frame_base + usize::from(dst)] = LuauValue::Number(*a - *b);
                } else {
                    let l = reg_stack[frame_base + usize::from(lhs)].clone();
                    let r = reg_stack[frame_base + usize::from(rhs)].clone();
                    reg_stack[frame_base + usize::from(dst)] =
                        eval_binary_values(file, line, BinOp::Sub, l, r, sandbox.max_string_bytes)?;
                }
            }
            BytecodeOp::MulNum {
                dst,
                lhs,
                rhs,
                line,
            } => {
                if let (LuauValue::Number(a), LuauValue::Number(b)) = (
                    &reg_stack[frame_base + usize::from(lhs)],
                    &reg_stack[frame_base + usize::from(rhs)],
                ) {
                    reg_stack[frame_base + usize::from(dst)] = LuauValue::Number(*a * *b);
                } else {
                    let l = reg_stack[frame_base + usize::from(lhs)].clone();
                    let r = reg_stack[frame_base + usize::from(rhs)].clone();
                    reg_stack[frame_base + usize::from(dst)] =
                        eval_binary_values(file, line, BinOp::Mul, l, r, sandbox.max_string_bytes)?;
                }
            }
            BytecodeOp::LtNum {
                dst,
                lhs,
                rhs,
                line,
            } => {
                if let (LuauValue::Number(a), LuauValue::Number(b)) = (
                    &reg_stack[frame_base + usize::from(lhs)],
                    &reg_stack[frame_base + usize::from(rhs)],
                ) {
                    reg_stack[frame_base + usize::from(dst)] = LuauValue::Bool(*a < *b);
                } else {
                    let l = reg_stack[frame_base + usize::from(lhs)].clone();
                    let r = reg_stack[frame_base + usize::from(rhs)].clone();
                    reg_stack[frame_base + usize::from(dst)] =
                        eval_binary_values(file, line, BinOp::Lt, l, r, sandbox.max_string_bytes)?;
                }
            }
            BytecodeOp::Binary {
                dst,
                op,
                lhs,
                rhs,
                line,
            } => {
                let l = reg_stack[frame_base + usize::from(lhs)].clone();
                let r = reg_stack[frame_base + usize::from(rhs)].clone();
                reg_stack[frame_base + usize::from(dst)] =
                    eval_binary_values(file, line, op, l, r, sandbox.max_string_bytes)?;
            }
            BytecodeOp::Jump { target } => {
                pc = target as usize;
            }
            BytecodeOp::JumpIfFalse { cond, target } => {
                if !reg_stack[frame_base + usize::from(cond)].is_truthy() {
                    pc = target as usize;
                }
            }
            BytecodeOp::JumpIfTrue { cond, target } => {
                if reg_stack[frame_base + usize::from(cond)].is_truthy() {
                    pc = target as usize;
                }
            }
            BytecodeOp::ForPrep {
                cur_reg,
                end_reg,
                step_reg,
                exit_target,
                line,
            } => {
                let cur =
                    f64::from(reg_stack[frame_base + usize::from(cur_reg)].as_f32(file, line)?);
                let end =
                    f64::from(reg_stack[frame_base + usize::from(end_reg)].as_f32(file, line)?);
                let delta =
                    f64::from(reg_stack[frame_base + usize::from(step_reg)].as_f32(file, line)?);
                if delta.abs() < 1e-9 {
                    return Err(make_err(file, line, "numeric for loop step cannot be 0"));
                }
                reg_stack[frame_base + usize::from(cur_reg)] = LuauValue::Number(cur);
                reg_stack[frame_base + usize::from(end_reg)] = LuauValue::Number(end);
                reg_stack[frame_base + usize::from(step_reg)] = LuauValue::Number(delta);
                let keep = (delta > 0.0 && cur <= end + 1e-9) || (delta < 0.0 && cur >= end - 1e-9);
                if !keep {
                    pc = exit_target as usize;
                }
            }
            BytecodeOp::ForLoop {
                cur_reg,
                end_reg,
                step_reg,
                body_target,
            } => {
                let (LuauValue::Number(cur), LuauValue::Number(end), LuauValue::Number(delta)) = (
                    &reg_stack[frame_base + usize::from(cur_reg)],
                    &reg_stack[frame_base + usize::from(end_reg)],
                    &reg_stack[frame_base + usize::from(step_reg)],
                ) else {
                    continue;
                };
                let next = *cur + *delta;
                let keep =
                    (*delta > 0.0 && next <= *end + 1e-9) || (*delta < 0.0 && next >= *end - 1e-9);
                if keep {
                    reg_stack[frame_base + usize::from(cur_reg)] = LuauValue::Number(next);
                    pc = body_target as usize;
                }
            }
            BytecodeOp::IterFlattenTable {
                pairs_reg,
                idx_reg,
                src_tbl,
                line,
            } => {
                let LuauValue::Table(ref t) = reg_stack[frame_base + usize::from(src_tbl)] else {
                    return Err(make_err(file, line, "for..in requires a table value"));
                };
                let mut flat = Vec::with_capacity(t.total_entries() * 2);
                for (k, v) in t.iter_pairs() {
                    flat.push(k);
                    flat.push(v);
                }
                reg_stack[frame_base + usize::from(pairs_reg)] = LuauValue::Table(LuauTable {
                    array: flat,
                    int_map: BTreeMap::new(),
                    map: BTreeMap::new(),
                });
                reg_stack[frame_base + usize::from(idx_reg)] = LuauValue::Number(0.0);
            }
            BytecodeOp::IterNext {
                pairs_reg,
                idx_reg,
                key_dst,
                val_dst,
                exit_target,
            } => {
                let cur_i = match reg_stack[frame_base + usize::from(idx_reg)] {
                    LuauValue::Number(n) => n as usize,
                    _ => 0,
                };
                let pair = match &reg_stack[frame_base + usize::from(pairs_reg)] {
                    LuauValue::Table(t) if cur_i + 1 < t.array.len() => {
                        Some((t.array[cur_i].clone(), t.array[cur_i + 1].clone()))
                    }
                    _ => None,
                };
                if let Some((k, v)) = pair {
                    reg_stack[frame_base + usize::from(key_dst)] = k;
                    reg_stack[frame_base + usize::from(val_dst)] = v;
                    reg_stack[frame_base + usize::from(idx_reg)] =
                        LuauValue::Number((cur_i + 2) as f64);
                } else {
                    pc = exit_target as usize;
                }
            }
            BytecodeOp::CallHost {
                dst,
                builtin,
                arg_base,
                argc,
                line,
            } => {
                reject_blocked_capability(*sandbox, builtin, file, line)?;
                let a0 = frame_base + usize::from(arg_base);
                let out = exec_host_builtin_fast(
                    file,
                    line,
                    builtin,
                    &reg_stack[a0..a0 + usize::from(argc)],
                    world,
                    input,
                    host,
                )?;
                reg_stack[frame_base + usize::from(dst)] = out;
            }
            BytecodeOp::CallScript {
                dst,
                func_sym,
                arg_base,
                argc,
                line,
            } => {
                let fname = &chunk.symbols[usize::from(func_sym)];
                let Some(callee) = all_chunks.get(fname) else {
                    return Err(make_err(
                        file,
                        line,
                        format!("unknown host or script function '{fname}'"),
                    ));
                };
                let next_depth = call_depth.saturating_add(1);
                if next_depth > sandbox.max_call_depth {
                    return Err(make_err(
                        file,
                        line,
                        format!(
                            "sandbox violation: script exceeded max_call_depth ({})",
                            sandbox.max_call_depth
                        ),
                    ));
                }
                let a0 = frame_base + usize::from(arg_base);
                let mut call_args = [
                    LuauValue::Nil,
                    LuauValue::Nil,
                    LuauValue::Nil,
                    LuauValue::Nil,
                    LuauValue::Nil,
                    LuauValue::Nil,
                    LuauValue::Nil,
                    LuauValue::Nil,
                ];
                let n = usize::from(argc).min(8);
                call_args[..n].clone_from_slice(&reg_stack[a0..a0 + n]);
                let ret = execute_bytecode_chunk(
                    file,
                    callee,
                    all_chunks,
                    sandbox,
                    state_vars,
                    reg_stack,
                    needed,
                    next_depth,
                    &call_args[..n],
                    world,
                    input,
                    host,
                    ops_count,
                )?;
                reg_stack[frame_base + usize::from(dst)] = ret;
            }
            BytecodeOp::Return { src } => {
                return Ok(match src {
                    Some(r) => reg_stack[frame_base + usize::from(r)].clone(),
                    None => LuauValue::Nil,
                });
            }
        }
    }
    Ok(LuauValue::Nil)
}

/// Capability required by a host builtin. `None` means the builtin is in-engine and not a
/// filesystem, network, or OS-environment call. A new host builtin must name its capability here.
pub(crate) fn host_builtin_capability(builtin: HostBuiltinId) -> Option<&'static str> {
    match builtin {
        HostBuiltinId::Tostring
        | HostBuiltinId::Vec3New
        | HostBuiltinId::WorldSpawn
        | HostBuiltinId::WorldDespawn
        | HostBuiltinId::WorldPosition
        | HostBuiltinId::WorldTranslate
        | HostBuiltinId::WorldSetVelocity
        | HostBuiltinId::WorldIntegrateVelocitiesBatch
        | HostBuiltinId::InputAxis
        | HostBuiltinId::InputJustPressed
        | HostBuiltinId::PhysicsCastRay
        | HostBuiltinId::PhysicsCastSphere
        | HostBuiltinId::PhysicsApplyImpulse
        | HostBuiltinId::PhysicsApplyTorqueImpulse
        | HostBuiltinId::AudioPlaySfx
        | HostBuiltinId::AudioSetEmitter
        | HostBuiltinId::AnimSetParam
        | HostBuiltinId::VfxSpawnBurst
        | HostBuiltinId::AiFindPathNext
        | HostBuiltinId::UiPushCaption => None,
    }
}

/// Runs the sandbox check that every host dispatch path must pass before a side effect.
///
/// # Errors
/// Returns [`ScriptError`] when `builtin` names a capability this sandbox denies.
pub(crate) fn reject_blocked_capability(
    sandbox: SandboxPolicy,
    builtin: HostBuiltinId,
    file: &str,
    line: u32,
) -> Result<(), ScriptError> {
    if let Some(capability) = host_builtin_capability(builtin) {
        if !sandbox.host_capability_allowed(capability) {
            return Err(make_err(
                file,
                line,
                format!(
                    "sandbox blocked unauthorized access to '{capability}'; grant permission in SandboxPolicy if intended"
                ),
            ));
        }
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_lines)]
fn exec_host_builtin_fast(
    file: &str,
    line: u32,
    builtin: HostBuiltinId,
    args: &[LuauValue],
    world: &mut World,
    input: &DeterministicInputFrame,
    host: &mut dyn ScriptHost,
) -> Result<LuauValue, ScriptError> {
    let first = args.first().unwrap_or(&LuauValue::Nil);
    match builtin {
        HostBuiltinId::Tostring => Ok(LuauValue::Str(first.display_string())),
        HostBuiltinId::Vec3New => {
            if args.len() != 3 {
                return Err(make_err(file, line, "vec3(x, y, z) requires 3 arguments"));
            }
            Ok(LuauValue::Vec3(Vec3::new(
                args[0].as_f32(file, line)?,
                args[1].as_f32(file, line)?,
                args[2].as_f32(file, line)?,
            )))
        }
        HostBuiltinId::WorldSpawn => {
            let pos = first.as_vec3(file, line)?;
            let e = world.spawn();
            world
                .transforms
                .insert_tracked(e, Transform::from_position(pos), world.tick);
            Ok(LuauValue::Entity(ScriptRuntime::wrap_entity(e)))
        }
        HostBuiltinId::WorldDespawn => {
            let e = ScriptRuntime::validate_entity_handle(first.as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            Ok(LuauValue::Bool(world.despawn(e)))
        }
        HostBuiltinId::WorldPosition => {
            let e = ScriptRuntime::validate_entity_handle(first.as_handle(file, line)?)
                .map_err(|err| make_err(file, line, err.to_string()))?;
            world
                .transforms
                .get(e)
                .map(|t| LuauValue::Vec3(t.position))
                .ok_or_else(|| make_err(file, line, "stale or transform-less entity handle"))
        }
        HostBuiltinId::WorldTranslate => {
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
        }
        HostBuiltinId::WorldSetVelocity => {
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
        }
        HostBuiltinId::WorldIntegrateVelocitiesBatch => {
            let dt = first.as_f32(file, line)?;
            let tick = world.tick;
            let mut count = 0u32;
            for (entity, vel) in world.velocities.iter() {
                if let Some(tr) = world.transforms.get_mut_tracked(entity, tick) {
                    tr.position += vel.linear * dt;
                    count += 1;
                }
            }
            Ok(LuauValue::Number(f64::from(count)))
        }
        HostBuiltinId::InputAxis => Ok(LuauValue::Number(f64::from(
            input.axis_f32(ActionId(first.as_f32(file, line)? as u16)),
        ))),
        HostBuiltinId::InputJustPressed => Ok(LuauValue::Bool(
            input.just_pressed(ActionId(first.as_f32(file, line)? as u16)),
        )),
        HostBuiltinId::PhysicsCastRay => {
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
        }
        HostBuiltinId::PhysicsCastSphere => {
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
        }
        HostBuiltinId::PhysicsApplyImpulse => {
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
        }
        HostBuiltinId::PhysicsApplyTorqueImpulse => {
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
        }
        HostBuiltinId::AudioPlaySfx => {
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
        }
        HostBuiltinId::AudioSetEmitter => {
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
        }
        HostBuiltinId::AnimSetParam => {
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
        }
        HostBuiltinId::VfxSpawnBurst => {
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
        }
        HostBuiltinId::AiFindPathNext => {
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
        }
        HostBuiltinId::UiPushCaption => {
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
        }
    }
}
