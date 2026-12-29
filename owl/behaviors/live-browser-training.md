# live-browser-training

end-to-end interactive flow from opening the static workbench to watching `talk` descend the `nats/char` ladder and babble coherent stories in real time.

## flow

1. reader opens `viewer/index.html` on GitHub Pages or a local static server; [babytalk-workbench](../components/babytalk-workbench.md) displays the verbatim `.sel` source of `talk` alongside the phosphor loss scope, `16 x 16` causal attention matrix, and story sampler.
2. [babytalk-workbench](../components/babytalk-workbench.md) spawns [webgpu-argmin-trainer](../components/webgpu-argmin-trainer.md) in a background Web Worker, which fetches `corpus.txt` (`255 KB`), constructs the exact `90/10` training and held-out window split from [sel-transformer-ladder](../components/sel-transformer-ladder.md), and compiles the lowered WebGPU pipelines.
3. before live training starts (or while scrubbing the timeline slider), the worker loads pre-baked checkpoints (`step 0 .. 4,000` plus silicon-distilled `taught`) so the reader can immediately compare `mumble`, `parrot`, `talk`, and `taught` attention maps and story samples.
4. reader starts live training from random initialization (`step 0`) or from any scrubbed checkpoint; the worker executes batched forward, symbolic reverse-mode backward, and Adam update dispatches on training windows and posts loss telemetry frames.
5. as steps advance, the phosphor loss trace drops from `~4.17 nats/char` past `mumble` (`~3.04 nats/char`) and `parrot` (`~2.30 nats/char`) toward `talk` (`~1.50 nats/char`), flipping `context_helps` and `attention_helps` positive as each rung is beaten.
6. at periodic step intervals and whenever the reader edits the 16-character probe prompt or temperature, the worker evaluates `attn_map` and streams a live token-by-token story sample progressing from random characters to TinyStories prose.

## failure modes

- WebGPU unavailable or adapter creation refused by the browser: [webgpu-argmin-trainer](../components/webgpu-argmin-trainer.md) switches automatically to the `Float32Array` CPU mini-batch fallback, badges the header `CPU Fallback`, and keeps checkpoint scrubbing, live stepping, attention inspection, and story generation operational.
- GPU device lost mid-training: the worker snapshots the latest host-mirrored weights and Adam moments, re-initializes the WebGPU pipeline (or degrades to CPU fallback), and resumes from the last committed step without losing the loss trace.
- reader enters characters outside `corpus.txt`'s 65-character vocabulary in the probe input: [babytalk-workbench](../components/babytalk-workbench.md) highlights unsupported characters inline and normalizes them cleanly before dispatching token indices to the worker.
