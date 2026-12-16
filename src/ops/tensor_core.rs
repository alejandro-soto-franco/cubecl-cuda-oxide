//! Launch the warp-level TF32 kernel through the CubeCL command stream.

use cubecl_common::backtrace::BackTrace;
use cubecl_core::ir::{AddressType, ElemType, StorageType, UIntKind};
use cubecl_runtime::{
    compiler::{CompilationError, CubeTask},
    id::KernelId,
    kernel::{CompiledKernel, KernelMetadata},
    server::{CubeCount, CubeDim, ExecutionMode, KernelArguments, MetadataBindingInfo},
};

use crate::compiler::{CudaOxideCompiler, PtxRepresentation};

use super::{Matrix, Tensor, output};

const ENTRY: &str = "forge_tf32_linear";
const BLOCK: CubeDim = CubeDim { x: 128, y: 1, z: 1 };
const PTX: &str = include_str!("tensor_core.ptx");

struct Tf32Linear;

impl KernelMetadata for Tf32Linear {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(BLOCK)
            .address_type(AddressType::U32)
    }

    fn address_type(&self) -> StorageType {
        StorageType::Scalar(ElemType::UInt(UIntKind::U32))
    }
}

impl CubeTask<CudaOxideCompiler> for Tf32Linear {
    fn compile(
        &self,
        compiler: &mut CudaOxideCompiler,
        _: &(),
        _: ExecutionMode,
        _: StorageType,
    ) -> Result<CompiledKernel<CudaOxideCompiler>, CompilationError> {
        if compiler.device_arch().is_some_and(|arch| arch < 90) {
            return Err(CompilationError::Generic {
                reason: "ForgePTX TF32 kernels require CUDA compute capability 9.0 or newer".into(),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(CompiledKernel {
            entrypoint_name: ENTRY.into(),
            debug_name: Some(ENTRY),
            source: PTX.into(),
            repr: Some(PtxRepresentation {
                ptx: PTX.as_bytes().to_vec(),
                entry_name: ENTRY.into(),
                cube_dim: (BLOCK.x, BLOCK.y, BLOCK.z),
            }),
            cube_dim: BLOCK,
            debug_info: None,
        })
    }
}

/// Multiply two rank-two f32 tensor views using TF32 inputs and f32
/// accumulation. Input rounding happens in the kernel. Optional bias and
/// ReLU run before the output store. Requires compute capability 9.0 or newer.
pub fn tf32_linear(
    lhs: &Tensor,
    rhs: &Tensor,
    bias: Option<&Tensor>,
    relu: bool,
) -> Result<Tensor, String> {
    let a = Matrix::from_tensor(lhs)?;
    let b = Matrix::from_tensor(rhs)?;
    if a.cols != b.rows || lhs.device != rhs.device {
        return Err("matmul requires matching inner dimensions and devices".into());
    }
    if relu && bias.is_none() {
        return Err("the TF32 ReLU epilogue requires a bias tensor".into());
    }
    let (bias_binding, bias_stride, mode) = match bias {
        Some(bias) => {
            let layout = Matrix::from_tensor(bias)?;
            if layout.rows != 1 || layout.cols != b.cols || lhs.device != bias.device {
                return Err("bias must have one row and match the output width and device".into());
            }
            (
                bias.handle.clone().binding(),
                layout.col_stride,
                if relu { 2 } else { 1 },
            )
        }
        // The mode-zero path branches around all bias accesses.
        None => (lhs.handle.clone().binding(), 0, 0),
    };
    let grid_y = a.rows.div_ceil(16);
    if grid_y > 65535 {
        return Err("matrix has too many rows for the TF32 grid".into());
    }
    let (out, total) = output(lhs, a.rows, b.cols)?;
    if total != 0 {
        let words = [
            a.rows,
            b.cols,
            a.cols,
            a.row_stride,
            a.col_stride,
            b.row_stride,
            b.col_stride,
            bias_stride,
            mode,
            0,
        ];
        let info = MetadataBindingInfo::custom(
            words
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[lo, hi]| u64::from(lo) | (u64::from(hi) << 32))
                .collect(),
        );
        let bindings = KernelArguments::new()
            .with_buffer(lhs.handle.clone().binding())
            .with_buffer(rhs.handle.clone().binding())
            .with_buffer(bias_binding)
            .with_buffer(out.handle.clone().binding())
            .with_info(info);
        // SAFETY: Matrix validates each backing range. The PTX predicates
        // reads and writes for partial tiles, with a uniform finite K loop.
        unsafe {
            lhs.client.launch_unchecked(
                Box::new(Tf32Linear),
                CubeCount::Static(b.cols.div_ceil(32), grid_y, 1),
                bindings,
            );
        }
    }
    Ok(out)
}
