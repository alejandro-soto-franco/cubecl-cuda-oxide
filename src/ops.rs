//! GPU operations on rank-two Burn tensors with explicit element strides.

use burn_backend::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use cubecl_core::zspace::metadata::Metadata;
use cubecl_runtime::server::MemoryLayoutDescriptor;

use crate::CudaOxideRuntime;

/// Burn tensor storage used by the ForgePTX runtime.
pub type Tensor = CubeTensor<CudaOxideRuntime>;

const BLOCK: u32 = 128;

#[cube(launch_unchecked)]
fn matrix_product(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    total: usize,
    columns: usize,
    inner: usize,
    lhs_row: usize,
    lhs_col: usize,
    rhs_row: usize,
    rhs_col: usize,
) {
    let pos = ABSOLUTE_POS;
    if pos >= total {
        terminate!();
    }
    let row = pos / columns;
    let column = pos % columns;
    let mut acc = 0.0f32;
    for k in 0..inner {
        acc += lhs[row * lhs_row + k * lhs_col] * rhs[k * rhs_row + column * rhs_col];
    }
    out[pos] = acc;
}

#[cube(launch_unchecked)]
fn axis_sum(
    input: &[f32],
    out: &mut [f32],
    rows: usize,
    columns: usize,
    row_stride: usize,
    col_stride: usize,
) {
    let row = ABSOLUTE_POS;
    if row >= rows {
        terminate!();
    }
    let mut acc = 0.0f32;
    for col in 0..columns {
        acc += input[row * row_stride + col * col_stride];
    }
    out[row] = acc;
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
    #[comptime] relu: bool,
) {
    let pos = ABSOLUTE_POS;
    if pos >= total {
        terminate!();
    }
    let row = pos / columns;
    let col = pos % columns;
    let mut value = input[row * row_stride + col * col_stride] + bias[col * bias_stride];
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
            matrix_product::launch_unchecked(
                &lhs.client,
                grid(total),
                CubeDim::new_1d(BLOCK),
                BufferArg::from_raw_parts(lhs.handle.clone(), left.storage),
                BufferArg::from_raw_parts(rhs.handle.clone(), right.storage),
                BufferArg::from_raw_parts(out.handle.clone(), total as usize),
                total as usize,
                right.cols as usize,
                left.cols as usize,
                left.row_stride as usize,
                left.col_stride as usize,
                right.row_stride as usize,
                right.col_stride as usize,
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
    if total != 0 {
        // SAFETY: Swapping the logical axes preserves the validated input
        // range. Each live thread writes one element of the fresh output.
        unsafe {
            axis_sum::launch_unchecked(
                &input.client,
                grid(total),
                CubeDim::new_1d(BLOCK),
                BufferArg::from_raw_parts(input.handle.clone(), matrix.storage),
                BufferArg::from_raw_parts(out.handle.clone(), total as usize),
                outer as usize,
                inner as usize,
                outer_stride as usize,
                inner_stride as usize,
            );
        }
    }
    Ok(out)
}

/// Add a one-row f32 bias to every row and optionally apply ReLU.
pub fn bias_activation(input: &Tensor, bias: &Tensor, relu: bool) -> Result<Tensor, String> {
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
