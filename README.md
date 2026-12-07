# kernel.sdr

Staged GPU/CPU Kernel, Decoupled SNode Data-Layout & Differentiable Compute framework for **Sidra**.

- **Plain ADTs as Structured Fields (`src/field.sdr`, `src/sparse.sdr`)**: Zero-keyword `Generic` deriving (`data Particle : FieldElem { x: Vec2, v: Vec2, c: Mat2, f: Mat2 }`) — switch between **SoA**, **AoS**, and **2D Morton (Z-order)** without changing a single line of kernel code, plus 2-level **Bitmasked Sparse SNode** (`SparseField2D`) with active-block tracking and empty-block skipping.
- **IR-Level Source-to-Source Reverse-Mode AD (`src/ad.sdr`)**: `compileWithGrad` transforms any forward `KernelIR` into a native backward adjoint kernel (supporting math ops, branches, mutable locals, and automatic `atomicAdd` scatter gradients) that runs on CPU, Metal, and CUDA.
- **Natural Math eDSL (`src/edsl.sdr`, `src/linalg.sdr`)**: Implicit active builder stack + mixed host/kernel Open Concept operators (`0.5 * (1.5 - fx) * (1.5 - fx)`, `dt * newC`, `tid / nGrid`), zero-overhead `Vec2`/`Mat2`, auto-captured buffers (`useFieldF` / `useStruct` / `useSparse2D`), `sharedMem` + `barrier()`, and `atomicAdd`.
- **Compile Once, Dispatch Hot (`src/run.sdr`, `src/ir.sdr`)**: `compileElements` / `compileTiled` / `compileWithGrad` separate tracing & SHA-256 caching from zero-overhead `dispatch(k)`. Runtime scalars use lossless 32-bit uniform slots (`f32` and full-range `i32`) for **0 recompilations** when shapes or hyperparameters change.
- **Zero-Copy External Buffer Bridge (`src/device.sdr`, `src/field.sdr`)**: `rawBufFromExternal` / `field1DFFromExternal` wrap external `ForeignPtr`/`MTLBuffer` storage (e.g. `tensor.sdr` Tensors) with zero copies.
- **Multi-Backend Execution (Zero C glue on macOS + Portable WebGPU WGSL)**:
  - **Apple Metal GPU (`src/metal.sdr`, `src/codegen_msl.sdr`)**: 0 lines of C/ObjC — direct ARM64 `objc_msgSend`, runtime MSL compilation, Unified Memory, deferred `MTLCommandBuffer` batching.
  - **WebGPU Compute (`src/codegen_wgsl.sdr`, `src/webgpu.sdr`, `host/web/kernel_webgpu.js`)**: 100% pure-Sidra frontend (`ir`/`edsl`/`linalg`/`ad`/`codegen_wgsl`/`webgpu`, zero native FFI — compiles directly to `wasm-gc` & `js`), lowering `KernelIR` (including `Vec3`/`Vec4`/`Mat3`/`Mat4`, workgroup shared memory, atomics, tiles, and reverse-mode AD) 1:1 to WGSL `@compute` shaders with zero-copy external `GPUBuffer` handle interop (e.g. `three.sdr`).
  - **Native CPU (`src/codegen_cpu.sdr`)**: Emits portable C11, compiles once with `clang -O3 -shared -fPIC` into `~/.sidra/cache/kernel/<sha256>.dylib`, loads via `sys.ffi.dlOpen`, fans out multi-core via POSIX `pthread`, and simulates `sharedMem` + `barrier()` deterministically.
  - **NVIDIA CUDA (`src/cuda.sdr`, `src/codegen_cuda.sdr`)**: Zero-`nvcc` runtime CUDA C codegen & dynamic `libnvrtc.so` / `libcuda.so.1` loader.

## Quickstart

```sh
sidra test
```

## Roadmap

- **M1 (Done)**: Staged eDSL + Structured SSA IR + Generic ADT `SoA`/`AoS` `StructField` + Multi-Core CPU & Zero-C Metal backends + MPM88 & tiled reduction.
- **M2 (Done)**: CUDA NVRTC/PTX codegen & dynamic runtime + zero-copy external buffer bridge (`tensor.sdr` interop).
- **M3 (Done)**: `Morton` Z-order 2D layout, `Bitmasked` 2D sparse SNode (`SparseField2D`), and IR-level source-to-source reverse-mode AD (`compileWithGrad`, verified by central-difference gradcheck & differentiable inverse ballistics on CPU & Metal).
- **M4 (Done)**: Zero-C GPU/CPU `Canvas`, binary PPM export, native macOS real-time `AppKit`/`CALayer` window (`src/gui.sdr`), and runnable Metal GPU demos (`examples/mpm88/`, `examples/julia/`).
