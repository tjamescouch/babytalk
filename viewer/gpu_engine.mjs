// WebGPU execution engine for sel2metal-emitted WGSL compute graphs (`WGSL_SOURCE` + `WGSL_PLAN`).
// Executes forward evaluation, symbolic VJP backward gradients, attention probing, and
// bias-corrected Adam updates entirely in GPU storage buffers with on-device ping-ponging
// for multi-step bursts.

import { WGSL_SOURCE, WGSL_PLAN } from "./trainer_wgsl.mjs";

export class WebGpuSelEngine {
  constructor(device, adapterLabel) {
    this.device = device;
    this.adapterLabel = adapterLabel || "WebGPU";
    this.module = null;
    this.targets = new Map();
    this.lost = false;
  }

  static async create(onDeviceLost = null) {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu) return null;
    let adapter = null;
    try {
      adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) adapter = await gpu.requestAdapter();
    } catch {
      return null;
    }
    if (!adapter) return null;

    const wantLimits = {};
    if (adapter.limits?.maxStorageBufferBindingSize) {
      wantLimits.maxStorageBufferBindingSize = Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        268435456
      );
    }
    if (adapter.limits?.maxBufferSize) {
      wantLimits.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 268435456);
    }

    let device = null;
    try {
      device = await adapter.requestDevice({ requiredLimits: wantLimits });
    } catch {
      try {
        device = await adapter.requestDevice();
      } catch {
        return null;
      }
    }
    if (!device) return null;

    const info = adapter.info || {};
    const label = [info.vendor, info.architecture, info.device || info.description]
      .filter(Boolean)
      .join(" ")
      .trim() || "WebGPU f32";

    const engine = new WebGpuSelEngine(device, label);
    device.lost.then((lossInfo) => {
      engine.lost = true;
      if (onDeviceLost) onDeviceLost(lossInfo);
    });

    await engine._compileAll();
    return engine;
  }

  async _compileAll() {
    const d = this.device;
    d.pushErrorScope("validation");
    this.module = d.createShaderModule({ code: WGSL_SOURCE });
    const valErr = await d.popErrorScope();
    if (valErr) {
      throw new Error(`WGSL shader validation failed: ${valErr.message}`);
    }

    const U = GPUBufferUsage;
    // Compile each target lazily or upfront; upfront ensures zero hitch when switching rungs
    for (const t of WGSL_PLAN.targets) {
      const buffers = [];
      const inputMap = new Map();

      for (let i = 0; i < t.buffers.length; i++) {
        const spec = t.buffers[i];
        const numel = Math.max(1, spec.numel);
        const byteLen = numel * 4;
        const buf = d.createBuffer({
          size: byteLen,
          usage: U.STORAGE | U.COPY_SRC | U.COPY_DST,
        });
        if (spec.values) {
          d.queue.writeBuffer(buf, 0, new Float32Array(spec.values));
        } else if (typeof spec.fill === "number") {
          const arr = new Float32Array(numel);
          arr.fill(spec.fill);
          d.queue.writeBuffer(buf, 0, arr);
        }
        if (spec.input) {
          inputMap.set(spec.input, { index: i, buffer: buf, numel, byteLen });
        }
        buffers.push({ buffer: buf, numel, byteLen });
      }

      // Build compute pipelines in parallel for fast startup
      const pipelines = await Promise.all(
        t.steps.map((st) =>
          d.createComputePipelineAsync({
            layout: "auto",
            compute: { module: this.module, entryPoint: st.kernel },
          })
        )
      );

      const steps = t.steps.map((st, idx) => {
        const pipeline = pipelines[idx];
        const entries = st.buffers.map((bIdx, binding) => ({
          binding,
          resource: {
            buffer: buffers[bIdx].buffer,
            offset: 0,
            size: buffers[bIdx].byteLen,
          },
        }));
        const bindGroup = d.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries,
        });
        return {
          pipeline,
          bindGroup,
          groups: st.groups,
        };
      });

      const outSpec = t.outputs[0];
      const outBuf = buffers[outSpec.buffer];
      const readback = d.createBuffer({
        size: outBuf.byteLen,
        usage: U.MAP_READ | U.COPY_DST,
      });
      // Scalar loss readback for fast multi-step bursts without transferring full 136k vector every step
      const lossReadback = d.createBuffer({
        size: 64 * 4,
        usage: U.MAP_READ | U.COPY_DST,
      });

      this.targets.set(t.name, {
        name: t.name,
        buffers,
        inputMap,
        steps,
        outBuffer: outBuf.buffer,
        outNumel: outBuf.numel,
        outByteLen: outBuf.byteLen,
        readback,
        lossReadback,
      });
    }
  }

  writeInput(targetName, inputName, f32Data) {
    const rt = this.targets.get(targetName);
    const inp = rt.inputMap.get(inputName);
    this.device.queue.writeBuffer(inp.buffer, 0, f32Data.buffer, f32Data.byteOffset, inp.byteLen);
  }

  async runTarget(targetName, inputsObj = null) {
    const rt = this.targets.get(targetName);
    if (inputsObj) {
      for (const [k, arr] of Object.entries(inputsObj)) {
        if (rt.inputMap.has(k)) this.writeInput(targetName, k, arr);
      }
    }
    const enc = this.device.createCommandEncoder();
    for (const st of rt.steps) {
      const pass = enc.beginComputePass();
      pass.setPipeline(st.pipeline);
      pass.setBindGroup(0, st.bindGroup);
      pass.dispatchWorkgroups(st.groups[0], st.groups[1], st.groups[2]);
      pass.end();
    }
    enc.copyBufferToBuffer(rt.outBuffer, 0, rt.readback, 0, rt.outByteLen);
    this.device.queue.submit([enc.finish()]);
    await rt.readback.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rt.readback.getMappedRange()).slice();
    rt.readback.unmap();
    return out;
  }

  /**
   * Execute `batches.length` consecutive symbolic VJP + Adam steps on the GPU,
   * copying updated `(theta_new, m_new, v_new)` straight back into the input buffers
   * on-device between steps and reading back all per-step losses plus final state once!
   */
  async runTrainBurst(rung, theta, m, v, batches, startStep0Based, lr, syncInputs = true) {
    const targetName = `${rung}_train`;
    const rt = this.targets.get(targetName);
    const D = theta.length;
    const byteD = D * 4;

    const thInp = rt.inputMap.get(`theta_${rung}`);
    const mInp = rt.inputMap.get(`m_${rung}`);
    const vInp = rt.inputMap.get(`v_${rung}`);
    const xbInp = rt.inputMap.get("xb");
    const ybInp = rt.inputMap.get("yb");
    const cfgInp = rt.inputMap.get("adam_cfg");

    if (syncInputs) {
      this.writeInput(targetName, `theta_${rung}`, theta);
      this.writeInput(targetName, `m_${rung}`, m);
      this.writeInput(targetName, `v_${rung}`, v);
    }

    const losses = new Float32Array(batches.length);
    const cfgArr = new Float32Array(2);

    // Process each step via queue.writeBuffer + command encoder; readback only once at end of burst!
    // Wait: queue.writeBuffer executes before the subsequent queue.submit!
    // And copyBufferToBuffer into lossReadback at slot `s * 4` records each step's exact scalar loss!
    for (let s = 0; s < batches.length; s++) {
      const { xb, yb } = batches[s];
      if (xbInp) {
        this.device.queue.writeBuffer(xbInp.buffer, 0, xb.buffer, xb.byteOffset, xbInp.byteLen);
      }
      this.device.queue.writeBuffer(ybInp.buffer, 0, yb.buffer, yb.byteOffset, ybInp.byteLen);
      cfgArr[0] = lr;
      cfgArr[1] = startStep0Based + s + 1;
      this.device.queue.writeBuffer(cfgInp.buffer, 0, cfgArr);

      const enc = this.device.createCommandEncoder();
      for (const st of rt.steps) {
        const pass = enc.beginComputePass();
        pass.setPipeline(st.pipeline);
        pass.setBindGroup(0, st.bindGroup);
        pass.dispatchWorkgroups(st.groups[0], st.groups[1], st.groups[2]);
        pass.end();
      }
      // Record step loss [0..4 bytes] into lossReadback[s * 4]
      enc.copyBufferToBuffer(rt.outBuffer, 0, rt.lossReadback, s * 4, 4);
      // On-device feedback: outBuffer layout is [loss (1), th_new (D), m_new (D), v_new (D), grad (D)]
      enc.copyBufferToBuffer(rt.outBuffer, 4, thInp.buffer, 0, byteD);
      enc.copyBufferToBuffer(rt.outBuffer, 4 + byteD, mInp.buffer, 0, byteD);
      enc.copyBufferToBuffer(rt.outBuffer, 4 + 2 * byteD, vInp.buffer, 0, byteD);
      if (s === batches.length - 1) {
        enc.copyBufferToBuffer(rt.outBuffer, 0, rt.readback, 0, rt.outByteLen);
      }
      this.device.queue.submit([enc.finish()]);
    }

    await Promise.all([
      rt.lossReadback.mapAsync(GPUMapMode.READ),
      rt.readback.mapAsync(GPUMapMode.READ),
    ]);
    const lossMapped = new Float32Array(rt.lossReadback.getMappedRange());
    for (let s = 0; s < batches.length; s++) losses[s] = lossMapped[s];
    rt.lossReadback.unmap();

    const fullOut = new Float32Array(rt.readback.getMappedRange());
    theta.set(fullOut.subarray(1, 1 + D));
    m.set(fullOut.subarray(1 + D, 1 + 2 * D));
    v.set(fullOut.subarray(1 + 2 * D, 1 + 3 * D));
    const lastGrad = fullOut.subarray(1 + 3 * D, 1 + 4 * D).slice();
    rt.readback.unmap();

    return { losses, lastGrad };
  }

  destroy() {
    for (const rt of this.targets.values()) {
      for (const b of rt.buffers) b.buffer.destroy();
      rt.readback.destroy();
      rt.lossReadback.destroy();
    }
    this.targets.clear();
  }
}
