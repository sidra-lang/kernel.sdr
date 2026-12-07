// Thin WebGPU Compute Host for `kernel.sdr` (`host/web/kernel_webgpu.js`).
//
// Executes WGSL compute kernels emitted by `kernel.codegen_wgsl` / `kernel.webgpu`.
// Supports sharing external `GPUBuffer` handles zero-copy with 3D renderers such as `three.sdr`.

export class KernelWebGpuHost {
  /**
   * @param {GPUDevice} device
   * @param {Map<number, GPUBuffer>} [sharedBuffers] Optional shared handle table (e.g. from `three.sdr`)
   */
  constructor(device, sharedBuffers = null) {
    this.device = device;
    this.buffers = sharedBuffers ?? new Map();
    this.nextBufId = 100000;
    this.pipelines = new Map(); // id -> { pipeline, layout, sig }
    this.sigToPipeId = new Map();
    this.nextPipeId = 1;
    this.slots = [];
    this.slotCursor = 0;
  }

  /** Reset per-batch uniform slots before encoding a new GPUCommandEncoder. */
  beginBatch() {
    this.slotCursor = 0;
  }

  _acquireSlot(scBytes) {
    const idx = this.slotCursor++;
    let slot = this.slots[idx];
    if (!slot) {
      const cap = Math.max(256, scBytes);
      slot = {
        dimsBuf: this.device.createBuffer({
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }),
        scBuf: this.device.createBuffer({
          size: cap,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }),
        scCap: cap,
      };
      this.slots[idx] = slot;
    } else if (scBytes > slot.scCap) {
      slot.scBuf.destroy();
      slot.scCap = Math.max(scBytes, slot.scCap * 2);
      slot.scBuf = this.device.createBuffer({
        size: slot.scCap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    }
    return slot;
  }

  /** Register an existing GPUBuffer under an integer handle (or allocate a fresh handle). */
  registerBuffer(gpuBuf, explicitId = null) {
    const id = explicitId ?? this.nextBufId++;
    this.buffers.set(id, gpuBuf);
    return id;
  }

  /** Allocate a new WebGPU storage buffer (also usable as vertex/copy buffer). */
  allocStorageBuffer(byteLength, extraUsage = 0) {
    const size = Math.max(4, Math.ceil(byteLength / 4) * 4);
    const buf = this.device.createBuffer({
      size,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST |
        extraUsage,
    });
    return this.registerBuffer(buf);
  }

  /** Compile & cache a WGSL compute shader by topology signature. */
  compilePipeline(sig, entry, wgsl) {
    const existing = this.sigToPipeId.get(sig);
    if (existing !== undefined) return existing;
    const mod = this.device.createShaderModule({ code: wgsl });
    const pipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: { module: mod, entryPoint: entry || "k_main" },
    });
    const id = this.nextPipeId++;
    this.pipelines.set(id, { pipeline, sig });
    this.sigToPipeId.set(sig, id);
    return id;
  }

  /** Encode a compute dispatch into an existing GPUCommandEncoder (or submit standalone). */
  encodeDispatch(encoder, pipeId, bufIds, scalarBits, gridX, gridY, blockSize, wgX) {
    const entry = this.pipelines.get(pipeId);
    if (!entry) throw new Error(`[kernel_webgpu] unknown pipeline id ${pipeId}`);

    const scLen = Math.max(1, scalarBits ? scalarBits.length : 0);
    const slot = this._acquireSlot(scLen * 4);
    const dimsData = new Uint32Array([gridX >>> 0, blockSize >>> 0, gridY >>> 0, 0]);
    this.device.queue.writeBuffer(slot.dimsBuf, 0, dimsData);

    const scData = new Int32Array(scLen);
    if (scalarBits) {
      for (let i = 0; i < scalarBits.length; i++) scData[i] = scalarBits[i] | 0;
    }
    this.device.queue.writeBuffer(slot.scBuf, 0, scData);

    const entries = [
      { binding: 0, resource: { buffer: slot.dimsBuf } },
      { binding: 1, resource: { buffer: slot.scBuf } },
    ];
    for (let i = 0; i < bufIds.length; i++) {
      const bid = bufIds[i] | 0;
      if (bid < 0) continue;
      const gbuf = this.buffers.get(bid);
      if (!gbuf) throw new Error(`[kernel_webgpu] unknown buffer handle ${bid} at slot ${i}`);
      entries.push({ binding: i + 2, resource: { buffer: gbuf } });
    }

    const bindGroup = this.device.createBindGroup({
      layout: entry.pipeline.getBindGroupLayout(0),
      entries,
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(entry.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.max(1, wgX | 0), Math.max(1, gridY | 0), 1);
    pass.end();
  }

  dispatch(pipeId, bufIds, scalarBits, gridX, gridY, blockSize, wgX) {
    const encoder = this.device.createCommandEncoder();
    this.encodeDispatch(encoder, pipeId, bufIds, scalarBits, gridX, gridY, blockSize, wgX);
    this.device.queue.submit([encoder.finish()]);
  }
}
