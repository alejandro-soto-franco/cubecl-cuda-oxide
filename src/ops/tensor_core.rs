//! Launch TF32 kernels through the CubeCL command stream.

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

const BLOCK: CubeDim = CubeDim { x: 128, y: 1, z: 1 };
const TILED_ROWS: u32 = 64;
const TILED_COLS: u32 = 64;
const TILED_INNER: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tf32Linear {
    Affine,
    Tiled,
}

impl Tf32Linear {
    /// Vector loads need aligned views and full tiles. The affine kernel
    /// handles tails, misaligned slices and other stride orders.
    fn select(lhs: &Tensor, rhs: &Tensor, a: &Matrix, b: &Matrix) -> Self {
        if a.rows.is_multiple_of(TILED_ROWS)
            && b.cols.is_multiple_of(TILED_COLS)
            && a.cols != 0
            && a.cols.is_multiple_of(TILED_INNER)
            && a.col_stride == 1
            && b.row_stride == 1
            && a.row_stride.is_multiple_of(4)
            && b.col_stride.is_multiple_of(4)
            && lhs.handle.offset_start.unwrap_or(0).is_multiple_of(16)
            && rhs.handle.offset_start.unwrap_or(0).is_multiple_of(16)
        {
            Self::Tiled
        } else {
            Self::Affine
        }
    }

    fn launch_grid(self, rows: u32, cols: u32) -> Result<CubeCount, String> {
        let (tile_rows, tile_cols) = match self {
            Self::Affine => (16, 32),
            Self::Tiled => (TILED_ROWS, TILED_COLS),
        };
        let grid_y = rows.div_ceil(tile_rows);
        if grid_y > 65535 {
            return Err("matrix has too many rows for the TF32 grid".into());
        }
        Ok(CubeCount::Static(cols.div_ceil(tile_cols), grid_y, 1))
    }
}

impl KernelMetadata for Tf32Linear {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .info(*self)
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
        let (entry, ptx) = match self {
            Self::Affine => ("forge_tf32_linear", include_str!("tensor_core.ptx")),
            Self::Tiled => ("forge_tf32_tiled", include_str!("tensor_core_tiled.ptx")),
        };
        Ok(CompiledKernel {
            entrypoint_name: entry.into(),
            debug_name: Some(entry),
            source: ptx.into(),
            repr: Some(PtxRepresentation {
                ptx: ptx.as_bytes().to_vec(),
                entry_name: entry.into(),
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
    let kernel = Tf32Linear::select(lhs, rhs, &a, &b);
    let grid = kernel.launch_grid(a.rows, b.cols)?;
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
        // SAFETY: Matrix validates all backing ranges and the output allocation
        // is contiguous. The tiled path requires full tiles and aligned vector
        // addresses. The affine path predicates accesses to partial tiles.
        unsafe {
            lhs.client
                .launch_unchecked(Box::new(kernel), grid, bindings);
        }
    }
    Ok(out)
}
