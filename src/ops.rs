//! GPU operations on rank-two Burn tensors with explicit element strides.

use burn_backend::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use cubecl_core::zspace::metadata::Metadata;
use cubecl_runtime::server::MemoryLayoutDescriptor;

use crate::CudaOxideRuntime;
mod tensor_core;
pub use tensor_core::tf32_linear;

/// Burn tensor storage used by the ForgePTX runtime.
pub type Tensor = CubeTensor<CudaOxideRuntime>;

const BLOCK: u32 = 128;

const TILE: usize = 16;
const REDUCE_TILE: usize = 32;
const REDUCE_LANES: usize = 8;

#[allow(
    clippy::collapsible_if,
    reason = "Emit nested CubeCL guards instead of short-circuit IR"
)]
#[cube(launch_unchecked)]
fn tiled_product(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    columns: usize,
    inner: usize,
    tiles: usize,
    lhs_row: usize,
    lhs_col: usize,
    rhs_row: usize,
    rhs_col: usize,
    #[comptime] rhs_inner_contiguous: bool,
) {
    let x = UNIT_POS_X as usize;
    let y = UNIT_POS_Y as usize;
    let row = (CUBE_POS_Y as usize) * TILE + y;
    let column = (CUBE_POS_X as usize) * TILE + x;
    let mut left = Shared::<[f32]>::new_slice(TILE * TILE);
    let mut right = Shared::<[f32]>::new_slice(TILE * (TILE + 1));
    let load_row = if rhs_inner_contiguous { x } else { y };
    let load_col = if rhs_inner_contiguous { y } else { x };
    let rhs_column = (CUBE_POS_X as usize) * TILE + load_col;
    let mut sum = 0.0f32;
    for tile in 0..tiles {
        let lk = tile * TILE + x;
        let rk = tile * TILE + load_row;
        let mut a = 0.0f32;
        let mut b = 0.0f32;
        if row < rows {
            if lk < inner {
                a = lhs[row * lhs_row + lk * lhs_col];
            }
        }
        if rhs_column < columns {
            if rk < inner {
                b = rhs[rk * rhs_row + rhs_column * rhs_col];
            }
        }
        left[y * TILE + x] = a;
        right[load_row * (TILE + 1) + load_col] = b;
        sync_cube();
        #[unroll]
        for k in 0..TILE {
            sum += left[y * TILE + k] * right[k * (TILE + 1) + x];
        }
        sync_cube();
    }
    if row < rows {
        if column < columns {
            out[row * columns + column] = sum;
        }
    }
}

#[allow(
    clippy::collapsible_if,
    reason = "Emit nested CubeCL guards instead of short-circuit IR"
)]
#[cube(launch_unchecked)]
fn parallel_axis_sum(
    input: &[f32],
    out: &mut [f32],
    outer: usize,
    inner: usize,
    chunks: usize,
    outer_stride: usize,
    inner_stride: usize,
    #[comptime] inner_contiguous: bool,
) {
    let x = UNIT_POS_X as usize;
    let y = UNIT_POS_Y as usize;
    let row = if inner_contiguous {
        (CUBE_POS_X as usize) * REDUCE_LANES + y
    } else {
        (CUBE_POS_X as usize) * REDUCE_TILE + x
    };
    let lane = if inner_contiguous { x } else { y };
    let lanes = if inner_contiguous {
        REDUCE_TILE
    } else {
        REDUCE_LANES
    };
    let mut scratch = Shared::<[f32]>::new_slice(REDUCE_TILE * REDUCE_LANES);
    let mut acc = 0.0f32;
    if row < outer {
        for chunk in 0..chunks {
            let col = chunk * lanes + lane;
            if col < inner {
                acc += input[row * outer_stride + col * inner_stride];
            }
        }
    }
    scratch[y * REDUCE_TILE + x] = acc;
    sync_cube();
    if lane == 0 {
        if row < outer {
            let mut sum = 0.0f32;
            if inner_contiguous {
                #[unroll]
                for k in 0..REDUCE_TILE {
                    sum += scratch[y * REDUCE_TILE + k];
                }
            } else {
                #[unroll]
                for k in 0..REDUCE_LANES {
                    sum += scratch[k * REDUCE_TILE + x];
                }
            }
            out[row] = sum;
        }
    }
}

#[allow(
    clippy::collapsible_if,
    reason = "CubeCL specialises the outer condition on the host"
)]
#[cube(launch_unchecked)]
fn linear_activation(
    input: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: usize,
    columns: usize,
    row_stride: usize,
    col_stride: usize,
    bias_stride: usize,
    repetitions: u32,
    #[comptime] relu: bool,
) {
    let pos = ABSOLUTE_POS;
    if pos >= total {
        terminate!();
    }
    let row = pos / columns;
    let col = pos % columns;
    let mut value =
        input[row * row_stride + col * col_stride] + bias[col * bias_stride] * repetitions as f32;
    if relu {
        if value < 0.0 {
            value = 0.0;
        }
    }
    out[pos] = value;
}

#[derive(Clone, Copy)]
struct Matrix {
    rows: u32,
    cols: u32,
    row_stride: u32,
    col_stride: u32,
    storage: usize,
}

impl Matrix {
    /// Prove every logical element offset fits the bound CUDA allocation and
    /// the kernel's u32 index domain. Zero strides represent broadcast views.
    fn from_tensor(tensor: &Tensor) -> Result<Self, String> {
        if tensor.dtype != DType::F32 || tensor.qparams.is_some() || tensor.meta.tiler.is_some() {
            return Err("expected an unquantised f32 tensor with affine strides".into());
        }
        let [rows, cols] = tensor.meta.shape().as_slice() else {
            return Err("expected a rank-two tensor".into());
        };
        let [row_stride, col_stride] = &**tensor.meta.strides() else {
            return Err("expected two element strides".into());
        };
        let to_index = |value| {
            i32::try_from(value)
                .map(|v| v as u32)
                .map_err(|_| "layout exceeds the PTX index range")
        };
        let storage = u32::try_from(tensor.handle.size_in_used() / 4)
            .map_err(|_| "buffer length exceeds u32 indexing")? as usize;
        let matrix = Self {
            rows: to_index(*rows)?,
            cols: to_index(*cols)?,
            row_stride: to_index(*row_stride)?,
            col_stride: to_index(*col_stride)?,
            storage,
        };
        if matrix.rows != 0 && matrix.cols != 0 {
            let last = u64::from(matrix.rows - 1) * u64::from(matrix.row_stride)
                + u64::from(matrix.cols - 1) * u64::from(matrix.col_stride);
            if last >= storage as u64 || last > i32::MAX as u64 {
                return Err("matrix strides exceed the available buffer or PTX index range".into());
            }
        }
        Ok(matrix)
    }
}

fn output(source: &Tensor, rows: u32, cols: u32) -> Result<(Tensor, u32), String> {
    let total = rows
        .checked_mul(cols)
        .filter(|n| *n <= i32::MAX as u32)
        .ok_or("output exceeds the PTX index range")?;
    let shape = Shape::from([rows as usize, cols as usize]);
    let layout = source
        .client
        .empty_tensors(vec![MemoryLayoutDescriptor::contiguous(shape.clone(), 4)])
        .remove(0);
    let result = CubeTensor::new(
        source.client.clone(),
        layout.memory,
        Metadata::new(shape, layout.strides),
        source.device.clone(),
        DType::F32,
    );
    Ok((result, total))
}

fn grid(total: u32) -> CubeCount {
    CubeCount::Static(total.div_ceil(BLOCK), 1, 1)
}

/// Multiply rank-two f32 tensors. Each input can have a different row and
/// column stride. The result is contiguous on the input device.
pub fn matmul(lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, String> {
    let left = Matrix::from_tensor(lhs)?;
    let right = Matrix::from_tensor(rhs)?;
    if left.cols != right.rows || lhs.device != rhs.device {
        return Err("matmul requires matching inner dimensions and devices".into());
    }
    let (out, total) = output(lhs, left.rows, right.cols)?;
    if total != 0 {
        // SAFETY: Matrix validation bounds both read ranges. Each live thread
        // writes its own element in the newly allocated output.
        unsafe {
            tiled_product::launch_unchecked(
                &lhs.client,
                CubeCount::Static(
                    right.cols.div_ceil(TILE as u32),
                    left.rows.div_ceil(TILE as u32),
                    1,
                ),
                CubeDim {
                    x: TILE as u32,
                    y: TILE as u32,
                    z: 1,
                },
                BufferArg::from_raw_parts(lhs.handle.clone(), left.storage),
                BufferArg::from_raw_parts(rhs.handle.clone(), right.storage),
                BufferArg::from_raw_parts(out.handle.clone(), total as usize),
                left.rows as usize,
                right.cols as usize,
                left.cols as usize,
                (left.cols as usize).div_ceil(TILE),
                left.row_stride as usize,
                left.col_stride as usize,
                right.row_stride as usize,
                right.col_stride as usize,
                right.row_stride < right.col_stride,
            );
        }
    }
    Ok(out)
}

/// Sum the requested dimension of a rank-two f32 tensor and retain that
/// dimension at length one. An empty reduction produces zero.
pub fn sum_dim(input: &Tensor, axis: usize) -> Result<Tensor, String> {
    let matrix = Matrix::from_tensor(input)?;
    let (outer, inner, outer_stride, inner_stride, rows, cols) = match axis {
        0 => (
            matrix.cols,
            matrix.rows,
            matrix.col_stride,
            matrix.row_stride,
            1,
            matrix.cols,
        ),
        1 => (
            matrix.rows,
            matrix.cols,
            matrix.row_stride,
            matrix.col_stride,
            matrix.rows,
            1,
        ),
        _ => return Err("sum_dim accepts axis 0 or 1".into()),
    };
    let (out, total) = output(input, rows, cols)?;
    let inner_contiguous = inner_stride <= outer_stride;
    let (outputs_per_block, lanes) = if inner_contiguous {
        (REDUCE_LANES, REDUCE_TILE)
    } else {
        (REDUCE_TILE, REDUCE_LANES)
    };
    if total != 0 {
        // SAFETY: Swapping the logical axes preserves the validated input
        // range. Each live thread writes one element of the fresh output.
        unsafe {
            parallel_axis_sum::launch_unchecked(
                &input.client,
                CubeCount::Static(total.div_ceil(outputs_per_block as u32), 1, 1),
                CubeDim {
                    x: REDUCE_TILE as u32,
                    y: REDUCE_LANES as u32,
                    z: 1,
                },
                BufferArg::from_raw_parts(input.handle.clone(), matrix.storage),
                BufferArg::from_raw_parts(out.handle.clone(), total as usize),
                outer as usize,
                inner as usize,
                (inner as usize).div_ceil(lanes),
                outer_stride as usize,
                inner_stride as usize,
                inner_contiguous,
            );
        }
    }
    Ok(out)
}

/// Add a one-row f32 bias to every row and optionally apply ReLU.
pub fn bias_activation(input: &Tensor, bias: &Tensor, relu: bool) -> Result<Tensor, String> {
    scaled_bias(input, bias, 1, relu)
}

/// Apply a linear layer to the sum of its input rows. This computes the
/// column sums of the layer output without constructing the full matrix.
/// The rewrite is for finite, non-empty batches. Compare floating-point
/// results with a tolerance because the order of operations changes.
pub fn linear_column_sums(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<Tensor, String> {
    let rows = Matrix::from_tensor(input)?.rows;
    if rows == 0 {
        return Err("the linear column-sum rewrite requires at least one input row".into());
    }
    let reduced = sum_dim(input, 0)?;
    let product = matmul(&reduced, weight)?;
    scaled_bias(&product, bias, rows, false)
}

fn scaled_bias(
    input: &Tensor,
    bias: &Tensor,
    repetitions: u32,
    relu: bool,
) -> Result<Tensor, String> {
    let x = Matrix::from_tensor(input)?;
    let b = Matrix::from_tensor(bias)?;
    if b.rows != 1 || b.cols != x.cols || input.device != bias.device {
        return Err("bias must have one row and match the input columns and device".into());
    }
    let (out, total) = output(input, x.rows, x.cols)?;
    if total != 0 {
        // SAFETY: Matrix validation bounds both strided read ranges. Each
        // active thread writes its own entry in the contiguous output.
        unsafe {
            linear_activation::launch_unchecked(
                &input.client,
                grid(total),
                CubeDim::new_1d(BLOCK),
                BufferArg::from_raw_parts(input.handle.clone(), x.storage),
                BufferArg::from_raw_parts(bias.handle.clone(), b.storage),
                BufferArg::from_raw_parts(out.handle.clone(), total as usize),
                total as usize,
                x.cols as usize,
                x.row_stride as usize,
                x.col_stride as usize,
                b.col_stride as usize,
                repetitions,
                relu,
            );
        }
    }
    Ok(out)
}

/// Sum a rank-two tensor to a single value in a `[1, 1]` tensor.
/// The two passes stay on the input device.
pub fn sum(input: &Tensor) -> Result<Tensor, String> {
    sum_dim(&sum_dim(input, 1)?, 0)
}
