# cubecl-cuda-oxide

A [CubeCL](https://github.com/tracel-ai/cubecl) backend that lowers CubeCL kernels to PTX through [cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide) and LLVM NVPTX. The CUDA driver loads and launches the generated PTX.

## Supported operations

The backend runs contiguous scalar `f32` arithmetic through Burn's backend traits: add, subtract, multiply and divide. It supports the buffer metadata and bounds checks those kernels use. Unsupported operations, tensor maps, extended buffer metadata and nontrivial clusters return compilation errors.

The backend still needs vectorised kernels and additional element types. Model coverage also requires reductions and matrix multiplication, followed by fusion and autotuning. Burn's high-level tensor API uses a compile-time list of backends. The example calls Burn's backend traits directly.

## Run

Use Rust 1.98.1 or newer, LLVM 22 with the NVPTX target and an NVIDIA driver compatible with the generated PTX. Put LLVM's `llc` and `opt` on `PATH`.

```sh
cargo run --locked --example tensor_add
```

The example returns `[11.0, 22.0, 33.0, 44.0]`. The runtime selects the PTX target from the device's compute capability. Set `CUDA_OXIDE_TARGET` before starting the process to override it. An explicit override bypasses the persistent PTX cache.

The manifest pins the upstream Git revisions and the lockfile records the transitive dependencies. Use this repository as a Git dependency until the required crate versions are available in the registry.

## Verify

```sh
cargo test --locked --all-features
cargo test --locked --test parity live_parity_oxide_vs_nvrtc -- --ignored
```

The main suite needs a CUDA GPU and `ptxas` with support for `sm_120`. It assembles representative PTX, checks compiler diagnostics and compares GPU output with reference output. The live comparison also needs NVRTC.

The runtime code under `src/compute` derives from CubeCL's CUDA backend at revision `1d628d7e`. The corresponding licence texts are in this repository.

## Licence

MIT or Apache-2.0.
