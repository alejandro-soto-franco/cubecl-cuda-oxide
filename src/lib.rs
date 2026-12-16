//! CubeCL backend that compiles kernels to PTX through cuda-oxide's
//! LLVM-NVPTX pipeline instead of nvrtc.
//!
//! ForgePTX adds reference f32 matrix operations on Burn tensor primitives.

#![deny(clippy::all)]

extern crate alloc;
#[macro_use]
extern crate derive_new;

pub mod compiler;
pub mod compute;
pub mod device;
pub mod ops;
pub mod runtime;

pub use runtime::{CudaOxideDevice, CudaOxideRuntime};

/// Burn backend backed by the cuda-oxide PTX pipeline.
///
/// `CubeBackend<CudaOxideRuntime>` is single-parameter at this rev of
/// burn-cubecl (matches `pub type Cuda = CubeBackend<CudaRuntime>` in
/// burn-cuda), so no element-type type parameters are needed here.
pub type ForgePtx = burn_cubecl::CubeBackend<CudaOxideRuntime>;

/// Compatibility alias for the original backend type name.
pub type CudaOxide = ForgePtx;
