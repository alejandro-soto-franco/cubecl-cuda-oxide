//! Lower the scalar CubeCL IR used by ForgePTX to cuda-oxide MIR.
//!
//! Plain-layout metadata comes from the info buffer. Scalar arithmetic and
//! memory access become MIR operations. Exclusive u32 loops carry their
//! induction variable as a block argument, and mutable locals use entry-block
//! slots that LLVM can promote. Unsupported operations report the offending
//! instruction instead of emitting a partial kernel.

use std::any::TypeId;
use std::collections::HashMap;
use std::num::NonZero;

use cubecl_core::ir::{
    Arithmetic, Branch, Builtin, Comparison, ConstantValue, ElemType, FloatKind, Memory, Metadata,
    Operation, Operator, RangeLoop, Scope, Synchronization, UIntKind, Variable, VariableKind,
};
use cubecl_runtime::kernel::KernelDefinition;
use dialect_mir::ops::{
    MirAddOp, MirAllocaOp, MirBitAndOp, MirCondBranchOp, MirConstantOp, MirDivOp,
    MirFloatConstantOp, MirFuncOp, MirGotoOp, MirLoadOp, MirLtOp, MirMulOp, MirNotOp,
    MirPtrOffsetOp, MirRemOp, MirReturnOp, MirSharedAllocOp, MirStoreOp, MirSubOp,
};
use dialect_mir::types::MirPtrType;
use dialect_nvvm::ops::{
    Barrier0Op, ReadPtxSregCtaidXOp, ReadPtxSregCtaidYOp, ReadPtxSregCtaidZOp,
    ReadPtxSregNctaidXOp, ReadPtxSregNctaidYOp, ReadPtxSregNtidXOp, ReadPtxSregNtidYOp,
    ReadPtxSregNtidZOp, ReadPtxSregTidXOp, ReadPtxSregTidYOp, ReadPtxSregTidZOp,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::{FPSingleAttr, IntegerAttr, TypeAttr},
        op_interfaces::{OperandSegmentInterface, SymbolOpInterface},
        types::{FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    op::{Op, OpObj},
    operation::Operation as MirOperation,
    region::Region,
    r#type::{TypeHandle, Typed},
    utils::apint::APInt,
    value::Value,
};

use super::abi;

/// The pair every op's `get_concrete_op_info` returns.
type OpInfo = (fn(Ptr<MirOperation>) -> OpObj, TypeId);

/// A lowered CubeCL value: either a single pliron value or a virtual aggregate
/// (slice tuple). Aggregates are folded entirely at lowering time, so they hold
/// the original element variables and are dereferenced on field extraction.
#[derive(Clone)]
enum Lowered {
    Val(Value),
    Aggregate(Vec<Variable>),
}

/// Append a 0-region op to `block` and return its single result (if any).
fn emit(
    ctx: &mut Context,
    block: Ptr<BasicBlock>,
    info: OpInfo,
    results: Vec<TypeHandle>,
    operands: Vec<Value>,
) -> Option<Value> {
    let op = MirOperation::new(ctx, info, results.clone(), operands, vec![], 0);
    let res = if results.is_empty() {
        None
    } else {
        Some(op.deref(ctx).get_result(0))
    };
    op.insert_at_back(block, ctx);
    res
}

/// The kernel entry symbol name: the kernel's configured name, or `kernel`.
pub fn entry_name(kernel: &KernelDefinition) -> String {
    let name = kernel.options.kernel_name.trim();
    if name.is_empty() {
        "kernel".to_string()
    } else {
        name.to_string()
    }
}

/// Per-kernel lowering state.
struct Lowering {
    /// The block ops are currently appended to. Starts as the entry block and
    /// moves to the continue block once a bounds-check branch splits the body.
    current: Ptr<BasicBlock>,
    entry: Ptr<BasicBlock>,
    locals: HashMap<VariableKind, Value>,
    shared: HashMap<VariableKind, Value>,
    /// The function body region, where extra basic blocks are inserted.
    func_region: Ptr<Region>,
    /// SSA map from CubeCL variable kind to its lowered value (or aggregate).
    values: HashMap<VariableKind, Lowered>,
    /// Cached `ctaid.x * ntid.x + tid.x` absolute-position index.
    abs_pos: Option<Value>,
    /// The info-buffer pointer param (present iff the kernel carries scalars).
    info_ptr: Option<Value>,
    /// u32 index inside the info buffer at which the per-buffer length metadata
    /// begins (the scalar section size in u32 slots, padded to 8 bytes). See
    /// `abi::meta_base_index`.
    meta_base: usize,
    i32_ty: TypeHandle,
    i1_ty: TypeHandle,
}

impl Lowering {
    /// Resolve a CubeCL operand to its single pliron value, materialising the
    /// absolute-position index on first use. Aggregates cannot be used as a
    /// scalar value and fail loud.
    fn resolve(&mut self, ctx: &mut Context, var: &Variable) -> Result<Value, String> {
        match var.kind {
            VariableKind::Builtin(Builtin::AbsolutePos) => Ok(self.absolute_pos(ctx)),
            VariableKind::Builtin(Builtin::AbsolutePosX) => Ok(self.absolute_pos_x(ctx)),
            VariableKind::Builtin(Builtin::UnitPosX) => {
                Ok(self.sreg(ctx, ReadPtxSregTidXOp::get_concrete_op_info()))
            }
            VariableKind::Builtin(Builtin::UnitPosY) => {
                Ok(self.sreg(ctx, ReadPtxSregTidYOp::get_concrete_op_info()))
            }
            VariableKind::Builtin(Builtin::CubePosX) => {
                Ok(self.sreg(ctx, ReadPtxSregCtaidXOp::get_concrete_op_info()))
            }
            VariableKind::Builtin(Builtin::CubePosY) => {
                Ok(self.sreg(ctx, ReadPtxSregCtaidYOp::get_concrete_op_info()))
            }
            VariableKind::Shared { alignment, .. } => self.shared_ptr(ctx, var, alignment),
            // Inline constants are materialised at the use site so the
            // definition dominates the use in every branch.
            VariableKind::Constant(c) => match c {
                ConstantValue::Int(v) => Ok(self.iconst(ctx, v)),
                ConstantValue::UInt(v) => Ok(self.iconst(ctx, v as i64)),
                ConstantValue::Float(v)
                    if var.ty.elem_type() == ElemType::Float(FloatKind::F32) =>
                {
                    let ty = abi::mir_elem_type(ctx, var.ty.elem_type())?;
                    let op = MirOperation::new(
                        ctx,
                        MirFloatConstantOp::get_concrete_op_info(),
                        vec![ty],
                        vec![],
                        vec![],
                        0,
                    );
                    MirFloatConstantOp::new(op)
                        .set_attr_float_value(ctx, FPSingleAttr::from(v as f32));
                    op.insert_at_back(self.current, ctx);
                    Ok(op.deref(ctx).get_result(0))
                }
                other => Err(format!("unsupported constant operand {other:?}")),
            },
            // `PlainLayout` length scalars are not kernel params; read them from
            // the info buffer at `info[id]` (the leading scalars section).
            VariableKind::GlobalScalar(id) => self.info_load(ctx, id as usize),
            kind @ VariableKind::LocalMut { .. } => {
                if let Some(Lowered::Val(index)) = self.values.get(&kind) {
                    return Ok(*index);
                }
                let ptr = self
                    .locals
                    .get(&kind)
                    .copied()
                    .ok_or("uninitialised mutable local")?;
                let ty = arith_result_type(ctx, self, var.ty.elem_type())?;
                Ok(emit(
                    ctx,
                    self.current,
                    MirLoadOp::get_concrete_op_info(),
                    vec![ty],
                    vec![ptr],
                )
                .expect("load has a result"))
            }
            kind => match self.values.get(&kind) {
                Some(Lowered::Val(v)) => Ok(*v),
                Some(Lowered::Aggregate(_)) => {
                    Err(format!("cannot use aggregate {kind:?} as a scalar value"))
                }
                None => Err(format!("unresolved variable: {kind:?}")),
            },
        }
    }

    /// The flattened global thread index `ABSOLUTE_POS` (cubecl's `idxGlobal`),
    /// computed once into the current block and cached.
    ///
    /// burn launches elementwise kernels with multi-dimensional cube (block) and
    /// grid shapes (`CubeDim::new` returns a 2D `plane_size x plane_count`
    /// block), so the X-only `ctaid.x * ntid.x + tid.x` is wrong whenever the
    /// block or grid extends past X. This reproduces cubecl-cpp's exact formula
    /// (`cubecl-cpp/src/shared/kernel.rs`):
    ///
    /// ```text
    /// ap{d}    = ctaid.{d} * ntid.{d} + tid.{d}      // per-dimension
    /// idxGlobal = ap_z * (nctaid.x*ntid.x*nctaid.y*ntid.y)
    ///           + ap_y * (nctaid.x*ntid.x)
    ///           + ap_x
    /// ```
    ///
    /// All arithmetic is in the `i32` index domain, matching the f32 element size
    /// `mul.wide` indexing that follows. Integer arithmetic, so the grouping is
    /// exact.
    fn absolute_pos(&mut self, ctx: &mut Context) -> Value {
        if let Some(v) = self.abs_pos {
            return v;
        }
        // Per-dimension absolute positions: ctaid.d * ntid.d + tid.d.
        let tid_y = self.sreg(ctx, ReadPtxSregTidYOp::get_concrete_op_info());
        let tid_z = self.sreg(ctx, ReadPtxSregTidZOp::get_concrete_op_info());
        let ctaid_y = self.sreg(ctx, ReadPtxSregCtaidYOp::get_concrete_op_info());
        let ctaid_z = self.sreg(ctx, ReadPtxSregCtaidZOp::get_concrete_op_info());
        let ntid_x = self.sreg(ctx, ReadPtxSregNtidXOp::get_concrete_op_info());
        let ntid_y = self.sreg(ctx, ReadPtxSregNtidYOp::get_concrete_op_info());
        let ntid_z = self.sreg(ctx, ReadPtxSregNtidZOp::get_concrete_op_info());
        let nctaid_x = self.sreg(ctx, ReadPtxSregNctaidXOp::get_concrete_op_info());
        let nctaid_y = self.sreg(ctx, ReadPtxSregNctaidYOp::get_concrete_op_info());

        let ap_x = self.absolute_pos_x(ctx);
        let ap_y = {
            let m = self.muli(ctx, ctaid_y, ntid_y);
            self.addi(ctx, m, tid_y)
        };
        let ap_z = {
            let m = self.muli(ctx, ctaid_z, ntid_z);
            self.addi(ctx, m, tid_z)
        };

        // stride_y = cube_count_x * cube_dim_x; stride_z = stride_y * cube_count_y * cube_dim_y.
        let stride_y = self.muli(ctx, nctaid_x, ntid_x);
        let stride_z = {
            let cc_y_cd_y = self.muli(ctx, nctaid_y, ntid_y);
            self.muli(ctx, stride_y, cc_y_cd_y)
        };

        let term_z = self.muli(ctx, ap_z, stride_z);
        let term_y = self.muli(ctx, ap_y, stride_y);
        let idx = {
            let zy = self.addi(ctx, term_z, term_y);
            self.addi(ctx, zy, ap_x)
        };

        self.abs_pos = Some(idx);
        idx
    }

    fn absolute_pos_x(&mut self, ctx: &mut Context) -> Value {
        let tid = self.sreg(ctx, ReadPtxSregTidXOp::get_concrete_op_info());
        let ctaid = self.sreg(ctx, ReadPtxSregCtaidXOp::get_concrete_op_info());
        let ntid = self.sreg(ctx, ReadPtxSregNtidXOp::get_concrete_op_info());
        let offset = self.muli(ctx, ctaid, ntid);
        self.addi(ctx, offset, tid)
    }

    /// Read a 32-bit special register (tid/ctaid/ntid/nctaid component).
    fn sreg(&mut self, ctx: &mut Context, info: OpInfo) -> Value {
        emit(ctx, self.current, info, vec![self.i32_ty], vec![]).expect("sreg read has a result")
    }

    /// `a * b` in the i32 index domain.
    fn muli(&mut self, ctx: &mut Context, a: Value, b: Value) -> Value {
        emit(
            ctx,
            self.current,
            MirMulOp::get_concrete_op_info(),
            vec![self.i32_ty],
            vec![a, b],
        )
        .expect("mul has a result")
    }

    /// `a + b` in the i32 index domain.
    fn addi(&mut self, ctx: &mut Context, a: Value, b: Value) -> Value {
        emit(
            ctx,
            self.current,
            MirAddOp::get_concrete_op_info(),
            vec![self.i32_ty],
            vec![a, b],
        )
        .expect("add has a result")
    }

    /// Emit an `i32` constant into the current block.
    fn iconst(&mut self, ctx: &mut Context, value: i64) -> Value {
        let i32_ty = self.i32_ty;
        let op = MirOperation::new(
            ctx,
            MirConstantOp::get_concrete_op_info(),
            vec![i32_ty],
            vec![],
            vec![],
            0,
        );
        let int_ty = IntegerType::get(ctx, 32, Signedness::Signless);
        let attr = IntegerAttr::new(int_ty, APInt::from_i64(value, NonZero::new(32).unwrap()));
        MirConstantOp::new(op).set_attr_value(ctx, attr);
        op.insert_at_back(self.current, ctx);
        op.deref(ctx).get_result(0)
    }

    /// Create one static shared allocation per declaration, even when its
    /// first use is in a loop or a conditional block.
    fn shared_ptr(
        &mut self,
        ctx: &mut Context,
        var: &Variable,
        alignment: Option<usize>,
    ) -> Result<Value, String> {
        if let Some(&ptr) = self.shared.get(&var.kind) {
            return Ok(ptr);
        }
        let count = var.ty.array_size();
        if count == 0 || var.ty.vector_size() != 1 {
            return Err("expected a non-empty scalar shared array".into());
        }
        let elem = abi::mir_elem_type(ctx, var.ty.elem_type())?;
        let ty = MirPtrType::get_shared(ctx, elem, true).into();
        let op = MirOperation::new(
            ctx,
            MirSharedAllocOp::get_concrete_op_info(),
            vec![ty],
            vec![],
            vec![],
            0,
        );
        let alloc = MirSharedAllocOp::new(op);
        alloc.set_attr_elem_type(ctx, TypeAttr::new(elem));
        let size_ty = IntegerType::get(ctx, 64, Signedness::Signless);
        alloc.set_attr_size(
            ctx,
            IntegerAttr::new(
                size_ty,
                APInt::from_u64(count as u64, NonZero::new(64).unwrap()),
            ),
        );
        if let Some(alignment) = alignment {
            alloc.set_alignment_value(ctx, alignment as u64);
        }
        op.insert_at_front(self.entry, ctx);
        let ptr = op.deref(ctx).get_result(0);
        self.shared.insert(var.kind, ptr);
        Ok(ptr)
    }

    /// Load a 32-bit value from the info buffer at `index` (a u32-element
    /// offset, not bytes). The info buffer is the trailing GLOBAL `u32` pointer
    /// param laid out as `[scalars | static_meta | dynamic_meta]`: scalar
    /// `GlobalScalar(id)` is at `info[id]`, and buffer length `id` is at
    /// `info[meta_base + id]` (see `abi::meta_base_index`).
    fn info_load(&mut self, ctx: &mut Context, index: usize) -> Result<Value, String> {
        let info = self.info_ptr.ok_or(
            "info-buffer access requires an info-buffer param, but the kernel carries none",
        )?;
        let idx_val = self.iconst(ctx, index as i64);
        let info_ptr_ty = abi::info_ptr_type(ctx);
        let elem_ptr = emit(
            ctx,
            self.current,
            MirPtrOffsetOp::get_concrete_op_info(),
            vec![info_ptr_ty],
            vec![info, idx_val],
        )
        .expect("ptr_offset has a result");
        let val = emit(
            ctx,
            self.current,
            MirLoadOp::get_concrete_op_info(),
            vec![self.i32_ty],
            vec![elem_ptr],
        )
        .expect("load has a result");
        Ok(val)
    }

    /// Bind an instruction output variable to a single value.
    fn bind_val(
        &mut self,
        ctx: &mut Context,
        out: Option<Variable>,
        value: Value,
    ) -> Result<(), String> {
        let out = out.ok_or("value-producing operation has no output variable")?;
        if matches!(out.kind, VariableKind::LocalMut { .. }) {
            if self.values.contains_key(&out.kind) {
                return Err("cannot assign to a range induction variable".into());
            }
            let ty = arith_result_type(ctx, self, out.ty.elem_type())?;
            if ty != value.get_type(ctx) {
                return Err("mutable local assignment type mismatch".into());
            }
            let ptr = *self.locals.entry(out.kind).or_insert_with(|| {
                let ptr_ty = MirPtrType::get_generic(ctx, ty, true).into();
                let op = MirOperation::new(
                    ctx,
                    MirAllocaOp::get_concrete_op_info(),
                    vec![ptr_ty],
                    vec![],
                    vec![],
                    0,
                );
                op.insert_at_front(self.entry, ctx);
                op.deref(ctx).get_result(0)
            });
            emit(
                ctx,
                self.current,
                MirStoreOp::get_concrete_op_info(),
                vec![],
                vec![ptr, value],
            );
        } else {
            self.values.insert(out.kind, Lowered::Val(value));
        }
        Ok(())
    }
}

/// Lower a `KernelDefinition` into a `MirFuncOp`, appended to `module_block`.
///
/// The `gpu_kernel` marker is not set here: the caller marks the entry
/// through `CodegenModule::mark_kernel_entry` once `edit` returns.
pub fn lower_kernel(
    ctx: &mut Context,
    module_block: Ptr<BasicBlock>,
    kernel: &KernelDefinition,
) -> Result<(), String> {
    if kernel
        .options
        .cluster_dim
        .is_some_and(|dim| (dim.x, dim.y, dim.z) != (1, 1, 1))
    {
        return Err("unsupported kernel launch: CUDA clusters are unavailable".into());
    }
    let param_types = abi::kernel_param_types(ctx, kernel)?;
    let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
    let i1_ty: TypeHandle = IntegerType::get(ctx, 1, Signedness::Signless).into();

    // Function `(params...) -> void`.
    let func_type = FunctionType::get(ctx, param_types.clone(), vec![]);
    let func = {
        let op = MirOperation::new(
            ctx,
            MirFuncOp::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            1,
        );
        let func = MirFuncOp::new(ctx, op, TypeAttr::new(func_type.into()));
        let name = entry_name(kernel);
        func.set_symbol_name(
            ctx,
            name.as_str()
                .try_into()
                .map_err(|_| format!("invalid kernel symbol name: {name:?}"))?,
        );
        func
    };

    // Entry block whose arguments are the kernel params (buffers, scalars, info).
    let entry = BasicBlock::new(ctx, None, param_types);
    let func_region = func.get_operation().deref(ctx).get_region(0);
    entry.insert_at_front(func_region, ctx);

    let mut state = Lowering {
        current: entry,
        entry,
        locals: HashMap::new(),
        shared: HashMap::new(),
        func_region,
        values: HashMap::new(),
        abs_pos: None,
        info_ptr: None,
        meta_base: abi::meta_base_index(kernel),
        i32_ty,
        i1_ty,
    };
    let n_buf = kernel.buffers.len();
    for (i, buffer) in kernel.buffers.iter().enumerate() {
        let arg = entry.deref(ctx).get_argument(i);
        state
            .values
            .insert(VariableKind::GlobalBuffer(buffer.id), Lowered::Val(arg));
    }
    // Scalars are not kernel params; they live in the info buffer and are read on
    // demand (see `GlobalScalar` in `resolve`). The info-buffer pointer is the
    // single trailing param, right after the buffers.
    if abi::has_info_buffer(kernel) {
        state.info_ptr = Some(entry.deref(ctx).get_argument(n_buf));
    }

    lower_scope(ctx, &mut state, &kernel.body)?;

    // Terminate the final (continue) block with `return`.
    emit(
        ctx,
        state.current,
        MirReturnOp::get_concrete_op_info(),
        vec![],
        vec![],
    );

    func.get_operation().insert_at_back(module_block, ctx);
    Ok(())
}

/// A nested body can update existing mutable slots. SSA values and locals
/// declared inside the body are out of scope after its control-flow edge.
fn lower_region(
    ctx: &mut Context,
    state: &mut Lowering,
    block: Ptr<BasicBlock>,
    scope: &Scope,
) -> Result<(), String> {
    let values = state.values.clone();
    let locals = state.locals.clone();
    let abs_pos = state.abs_pos;
    state.current = block;
    lower_scope(ctx, state, scope)?;
    state.values = values;
    state.locals = locals;
    state.abs_pos = abs_pos;
    Ok(())
}

fn lower_scope(ctx: &mut Context, state: &mut Lowering, scope: &Scope) -> Result<(), String> {
    for (i, inst) in scope.instructions.borrow().iter().enumerate() {
        lower_instruction(ctx, state, inst).map_err(|error| {
            format!(
                "{error} (while lowering instruction {i}: {:?})",
                inst.operation
            )
        })?;
    }
    Ok(())
}

fn new_block(ctx: &mut Context, state: &Lowering, args: Vec<TypeHandle>) -> Ptr<BasicBlock> {
    let block = BasicBlock::new(ctx, None, args);
    block.insert_at_back(state.func_region, ctx);
    block
}

fn goto(ctx: &mut Context, from: Ptr<BasicBlock>, to: Ptr<BasicBlock>, args: Vec<Value>) {
    MirOperation::new(
        ctx,
        MirGotoOp::get_concrete_op_info(),
        vec![],
        args,
        vec![to],
        0,
    )
    .insert_at_back(from, ctx);
}

fn cond_branch(
    ctx: &mut Context,
    from: Ptr<BasicBlock>,
    cond: Value,
    yes: Ptr<BasicBlock>,
    no: Ptr<BasicBlock>,
) {
    let (operands, sizes) =
        MirCondBranchOp::compute_segment_sizes(vec![vec![cond], vec![], vec![]]);
    let op = MirOperation::new(
        ctx,
        MirCondBranchOp::get_concrete_op_info(),
        vec![],
        operands,
        vec![yes, no],
        0,
    );
    MirCondBranchOp::new(op).set_operand_segment_sizes(ctx, sizes);
    op.insert_at_back(from, ctx);
}

/// Lower an exclusive u32 range with a unit step. The header argument carries
/// the induction variable, which is in scope only within the loop body.
fn lower_range(ctx: &mut Context, state: &mut Lowering, range: &RangeLoop) -> Result<(), String> {
    if range.inclusive
        || range.step.is_some()
        || range.i.ty.elem_type() != ElemType::UInt(UIntKind::U32)
    {
        return Err("unsupported range: expected an exclusive u32 range with unit step".into());
    }
    let start = state.resolve(ctx, &range.start)?;
    let end = state.resolve(ctx, &range.end)?;
    let header = new_block(ctx, state, vec![state.i32_ty]);
    let body = new_block(ctx, state, vec![]);
    let exit = new_block(ctx, state, vec![]);
    goto(ctx, state.current, header, vec![start]);
    let index = header.deref(ctx).get_argument(0);
    let cond = emit(
        ctx,
        header,
        MirLtOp::get_concrete_op_info(),
        vec![state.i1_ty],
        vec![index, end],
    )
    .expect("comparison has a result");
    cond_branch(ctx, header, cond, body, exit);
    let previous = state.values.insert(range.i.kind, Lowered::Val(index));
    lower_region(ctx, state, body, &range.scope)?;
    match previous {
        Some(previous) => {
            state.values.insert(range.i.kind, previous);
        }
        None => {
            state.values.remove(&range.i.kind);
        }
    }
    let one = state.iconst(ctx, 1);
    let next = state.addi(ctx, index, one);
    goto(ctx, state.current, header, vec![next]);
    state.current = exit;
    Ok(())
}

/// Lower a single CubeCL instruction, extending the SSA map.
fn lower_instruction(
    ctx: &mut Context,
    state: &mut Lowering,
    inst: &cubecl_core::ir::Instruction,
) -> Result<(), String> {
    match &inst.operation {
        Operation::Operator(Operator::Cast(op)) => {
            let value = state.resolve(ctx, &op.input)?;
            let out = inst.out.ok_or("cast has no output variable")?;
            if op.input.ty == out.ty && value.get_type(ctx) == state.i32_ty {
                return state.bind_val(ctx, inst.out, value);
            }
            if op.input.ty.elem_type() != ElemType::UInt(UIntKind::U32)
                || out.ty.elem_type() != ElemType::Float(FloatKind::F32)
            {
                return Err("unsupported cast: expected a 32-bit index or u32 to f32".into());
            }
            let ty = abi::mir_elem_type(ctx, out.ty.elem_type())?;
            let cast = MirOperation::new(
                ctx,
                dialect_mir::ops::MirCastOp::get_concrete_op_info(),
                vec![ty],
                vec![value],
                vec![],
                0,
            );
            dialect_mir::ops::MirCastOp::new(cast)
                .set_attr_cast_kind(ctx, dialect_mir::attributes::MirCastKindAttr::IntToFloat);
            cast.insert_at_back(state.current, ctx);
            let value = cast.deref(ctx).get_result(0);
            state.bind_val(ctx, inst.out, value)
        }
        Operation::Copy(input) => {
            let value = state.resolve(ctx, input)?;
            state.bind_val(ctx, inst.out, value)
        }
        Operation::Synchronization(Synchronization::SyncCube) => {
            emit(
                ctx,
                state.current,
                Barrier0Op::get_concrete_op_info(),
                vec![],
                vec![],
            );
            Ok(())
        }
        Operation::Branch(Branch::RangeLoop(range)) => lower_range(ctx, state, range),
        // Slice aggregate construction folds to a virtual tuple: no op emitted.
        Operation::ConstructAggregate(elements) => {
            let out = inst
                .out
                .ok_or("ConstructAggregate has no output variable")?;
            state
                .values
                .insert(out.kind, Lowered::Aggregate(elements.clone()));
            Ok(())
        }

        // Field extraction reads back the (already-lowered) aggregate element.
        Operation::ExtractAggregateField(op) => {
            let elem_var = match state.values.get(&op.aggregate.kind) {
                Some(Lowered::Aggregate(elements)) => elements
                    .get(op.field)
                    .copied()
                    .ok_or_else(|| format!("aggregate field {} out of range", op.field))?,
                Some(Lowered::Val(_)) => {
                    return Err(format!(
                        "ExtractAggregateField on non-aggregate {:?}",
                        op.aggregate.kind
                    ));
                }
                None => {
                    return Err(format!("unresolved aggregate: {:?}", op.aggregate.kind));
                }
            };
            // The element is usually a previously-lowered value or a nested
            // aggregate. It can also be an inline constant (the slice offset
            // `const 0`), which is never recorded in `values`; materialise it
            // through `resolve` in that case.
            let lowered = match state.values.get(&elem_var.kind) {
                Some(l) => l.clone(),
                None => Lowered::Val(state.resolve(ctx, &elem_var)?),
            };
            let out = inst
                .out
                .ok_or("ExtractAggregateField has no output variable")?;
            state.values.insert(out.kind, lowered);
            Ok(())
        }

        // Buffer length -> load from the info buffer at `scalars_count + id`.
        Operation::Metadata(Metadata::BufferLength { var }) => {
            let id = match var.kind {
                VariableKind::GlobalBuffer(id) => id as usize,
                other => {
                    return Err(format!("unsupported BufferLength target: {other:?}"));
                }
            };
            let len = state.info_load(ctx, state.meta_base + id)?;
            state.bind_val(ctx, inst.out, len)
        }

        // `&list[index]` -> ptr_offset (GEP) producing a GLOBAL f32 pointer.
        Operation::Memory(Memory::Index(op)) => {
            let base = state.resolve(ctx, &op.list)?;
            let index = state.resolve(ctx, &op.index)?;
            let ptr_ty = base.get_type(ctx);
            let res = emit(
                ctx,
                state.current,
                MirPtrOffsetOp::get_concrete_op_info(),
                vec![ptr_ty],
                vec![base, index],
            )
            .expect("ptr_offset has a result");
            state.bind_val(ctx, inst.out, res)
        }

        // `load(ptr)` -> mir.load.
        Operation::Memory(Memory::Load(ptr)) => {
            let ptr_val = state.resolve(ctx, ptr)?;
            let elem_ty = elem_mir_type(ctx, inst, ptr)?;
            let res = emit(
                ctx,
                state.current,
                MirLoadOp::get_concrete_op_info(),
                vec![elem_ty],
                vec![ptr_val],
            )
            .expect("load has a result");
            state.bind_val(ctx, inst.out, res)
        }

        // `store(ptr, value)` -> mir.store, operands [dest_ptr, value].
        Operation::Memory(Memory::Store(op)) => {
            let ptr_val = state.resolve(ctx, &op.ptr)?;
            let value = state.resolve(ctx, &op.value)?;
            emit(
                ctx,
                state.current,
                MirStoreOp::get_concrete_op_info(),
                vec![],
                vec![ptr_val, value],
            );
            Ok(())
        }

        Operation::Arithmetic(arithmetic) => {
            let (op, mir) = match arithmetic {
                Arithmetic::Add(op) => (op, MirAddOp::get_concrete_op_info()),
                Arithmetic::Sub(op) => (op, MirSubOp::get_concrete_op_info()),
                Arithmetic::Mul(op) => (op, MirMulOp::get_concrete_op_info()),
                Arithmetic::Div(op)
                    if matches!(
                        op.lhs.ty.elem_type(),
                        ElemType::Float(_) | ElemType::UInt(UIntKind::U32)
                    ) =>
                {
                    (op, MirDivOp::get_concrete_op_info())
                }
                Arithmetic::Rem(op) if op.lhs.ty.elem_type() == ElemType::UInt(UIntKind::U32) => {
                    (op, MirRemOp::get_concrete_op_info())
                }
                other => return Err(format!("unsupported operation: Arithmetic::{other:?}")),
            };
            let lhs = state.resolve(ctx, &op.lhs)?;
            let rhs = state.resolve(ctx, &op.rhs)?;
            let out = inst.out.ok_or("binary arithmetic has no output variable")?;
            let ty = arith_result_type(ctx, state, out.ty.elem_type())?;
            let res = emit(ctx, state.current, mir, vec![ty], vec![lhs, rhs])
                .expect("binary arithmetic has a result");
            state.bind_val(ctx, inst.out, res)
        }

        // `lhs < rhs` -> mir.lt (a direct i1 result).
        Operation::Comparison(Comparison::Lower(op)) => {
            let lhs = state.resolve(ctx, &op.lhs)?;
            let rhs = state.resolve(ctx, &op.rhs)?;
            let i1_ty = state.i1_ty;
            let res = emit(
                ctx,
                state.current,
                MirLtOp::get_concrete_op_info(),
                vec![i1_ty],
                vec![lhs, rhs],
            )
            .expect("lt has a result");
            state.bind_val(ctx, inst.out, res)
        }

        // `lhs & rhs` on i1 predicates -> mir.bitand.
        Operation::Operator(Operator::And(op)) => {
            let lhs = state.resolve(ctx, &op.lhs)?;
            let rhs = state.resolve(ctx, &op.rhs)?;
            let i1_ty = state.i1_ty;
            let res = emit(
                ctx,
                state.current,
                MirBitAndOp::get_concrete_op_info(),
                vec![i1_ty],
                vec![lhs, rhs],
            )
            .expect("bitand has a result");
            state.bind_val(ctx, inst.out, res)
        }

        // `!val` on an i1 predicate -> mir.not.
        Operation::Operator(Operator::Not(op)) => {
            let input = state.resolve(ctx, &op.input)?;
            let i1_ty = state.i1_ty;
            let res = emit(
                ctx,
                state.current,
                MirNotOp::get_concrete_op_info(),
                vec![i1_ty],
                vec![input],
            )
            .expect("not has a result");
            state.bind_val(ctx, inst.out, res)
        }

        Operation::Branch(Branch::If(branch)) => {
            let cond = state.resolve(ctx, &branch.cond)?;
            let (yes, next) = (new_block(ctx, state, vec![]), new_block(ctx, state, vec![]));
            cond_branch(ctx, state.current, cond, yes, next);
            let body = branch.scope.instructions.borrow();
            let returns =
                body.len() == 1 && matches!(body[0].operation, Operation::Branch(Branch::Return));
            drop(body);
            if returns {
                emit(
                    ctx,
                    yes,
                    MirReturnOp::get_concrete_op_info(),
                    vec![],
                    vec![],
                );
            } else {
                lower_region(ctx, state, yes, &branch.scope)?;
                goto(ctx, state.current, next, vec![]);
            }
            state.current = next;
            Ok(())
        }

        // Loud failure on every other branch op.
        Operation::Branch(other) => Err(format!("unsupported operation: Branch::{other:?}")),

        Operation::Comparison(Comparison::GreaterEqual(op)) => {
            let lhs = state.resolve(ctx, &op.lhs)?;
            let rhs = state.resolve(ctx, &op.rhs)?;
            let result = emit(
                ctx,
                state.current,
                dialect_mir::ops::MirGeOp::get_concrete_op_info(),
                vec![state.i1_ty],
                vec![lhs, rhs],
            )
            .expect("comparison has a result");
            state.bind_val(ctx, inst.out, result)
        }

        Operation::Comparison(Comparison::Equal(op)) => {
            let lhs = state.resolve(ctx, &op.lhs)?;
            let rhs = state.resolve(ctx, &op.rhs)?;
            let result = emit(
                ctx,
                state.current,
                dialect_mir::ops::MirEqOp::get_concrete_op_info(),
                vec![state.i1_ty],
                vec![lhs, rhs],
            )
            .expect("comparison has a result");
            state.bind_val(ctx, inst.out, result)
        }

        // Loud failure on every other comparison op.
        Operation::Comparison(other) => {
            Err(format!("unsupported operation: Comparison::{other:?}"))
        }

        // Loud failure on every other operator.
        Operation::Operator(other) => Err(format!("unsupported operation: Operator::{other:?}")),

        // Loud failure on every other metadata op.
        Operation::Metadata(other) => Err(format!("unsupported operation: Metadata::{other:?}")),

        // Loud failure on every other memory op.
        Operation::Memory(other) => Err(format!("unsupported operation: Memory::{other:?}")),

        // Loud failure on every other operation kind.
        other => Err(format!("unsupported operation: {other:?}")),
    }
}

/// Result type for an arithmetic op, selecting the right domain: `f32` element
/// arithmetic maps to `FP32`, integer/unsigned (index) arithmetic maps to the
/// `i32` index domain shared by `ABSOLUTE_POS` and `ptr_offset`. Other element
/// types are out of M1 scope and fail loud.
fn arith_result_type(
    ctx: &mut Context,
    state: &Lowering,
    elem: ElemType,
) -> Result<TypeHandle, String> {
    match elem {
        ElemType::Float(_) => abi::mir_elem_type(ctx, elem),
        ElemType::Int(_) | ElemType::UInt(_) => Ok(state.i32_ty),
        other => Err(format!(
            "unsupported arithmetic result type: {other:?} (M1 supports f32 and integer index math)"
        )),
    }
}

/// The dialect-mir element type a load produces: from its output variable when
/// present, else the pointed-to buffer's element type.
fn elem_mir_type(
    ctx: &mut Context,
    inst: &cubecl_core::ir::Instruction,
    ptr: &Variable,
) -> Result<TypeHandle, String> {
    let elem: ElemType = inst
        .out
        .map(|o| o.ty.elem_type())
        .unwrap_or_else(|| ptr.ty.elem_type());
    abi::mir_elem_type(ctx, elem)
}
