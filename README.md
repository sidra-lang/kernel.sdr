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

## Block kernels and atomics (0.3)

Use `kernel.run.launchTiled(device, name, groups, width, build)` on native devices
or `kernel.webgpu.compileWgslBlocks(name, groups, width, build)` on WebGPU.
Both trace `LaunchBlocks(width)`. Each group runs exactly `width` lanes. The
caller guards tail accesses and keeps every barrier in uniform control flow.
Element launches reject shared memory and barriers.

```sdr
// Inside a block kernel, using kernel.edsl and kernel.parallel
let gid = globalId();
let active = ltI(gid, paramI32(n));
let x = varNewI(i32(0));
ifThen(active, () -> varSetI(x, wgReadI(input, gid)));
let prefix = blockExclusiveScanI(varGetI(x));
ifThen(active, () -> wgWriteI(output, gid, prefix))
```

- `blockExclusiveScanI(value)` sums earlier lanes in this group. Each group
  starts at zero. It uses one shared i32 per lane and supports arbitrary positive
  workgroup widths within device limits. Pass a 0/1 predicate for local compaction.
- `globalId()`, `groupId()` and `localId()` are the x indices. Use `sharedMemI(n)`
  or `sharedMemF(n)` for scratch space. `workgroupBarrier()` orders shared memory
  and `storageBarrier()` orders storage memory within one group. A separate
  dispatch is needed for synchronization across groups.
- `kernel.field` exposes `atomicLoadI`, `atomicStoreI`, `atomicAddI`, `atomicMinI`,
  `atomicMaxI`, `atomicOrI`, `atomicFetchAddI`, `atomicFetchMinI`, `atomicFetchMaxI`,
  `atomicFetchOrI`, `atomicCasI`, `atomicLoadF`, `atomicStoreF` and `atomicAddF`.
  WebGPU uses the same operations with the `wgAtomic` prefix. Fetch operations
  return the old value. `wgAtomicCasI(h, i, expected, desired)` returns the observed
  value and replaces it only on equality. For unordered append, use
  `wgAtomicFetchAddI(counter, i32(0), i32(1))` as the destination index in a
  sufficiently large buffer. Capture a buffer once and reuse the handle so
  ordinary reads and writes on that binding also use atomic access.
- `kernel.edsl` provides `bitAnd`, `bitOr`, `bitXor`, `shl`, arithmetic `shr`,
  `f32ToBits` and `bitsToF32`. Shift counts use the low five bits.
  `kernel.parallel.kFloatToOrderedI32` encodes non-NaN floats for signed i32
  min/max. Positive values retain their IEEE bits. Decode with `kOrderedI32ToFloat`.
- For hand-built IR, `tryEmitMslKernel` and `tryEmitWgslKernel` return `Err`
  for unsupported atomic operations or invalid launch modes.

### Browser regression test

From the package root, generate the WGSL with
`sidra run --pkg kernel=src tests/webgpu_collectives.sdr`. Serve the root on
localhost and open `tests/webgpu_collectives.html` in a WebGPU browser.
The page uses the bundled host, checks shader diagnostics and validation scopes,
and compares append, fetch, CAS, bit keys and per-group scans against CPU results.

## Roadmap

- **M1 (Done)**: Staged eDSL + Structured SSA IR + Generic ADT `SoA`/`AoS` `StructField` + Multi-Core CPU & Zero-C Metal backends + MPM88 & tiled reduction.
- **M2 (Done)**: CUDA NVRTC/PTX codegen & dynamic runtime + zero-copy external buffer bridge (`tensor.sdr` interop).
- **M3 (Done)**: `Morton` Z-order 2D layout, `Bitmasked` 2D sparse SNode (`SparseField2D`), and IR-level source-to-source reverse-mode AD (`compileWithGrad`, verified by central-difference gradcheck & differentiable inverse ballistics on CPU & Metal).
- **M4 (Done)**: Zero-C GPU/CPU `Canvas`, binary PPM export, native macOS real-time `AppKit`/`CALayer` window (`src/gui.sdr`), and runnable Metal GPU demos (`examples/mpm88/`, `examples/julia/`).
