# webgpu-argmin-trainer

browser web-worker execution engine running `sel2metal`-lowered webgpu wgsl forward, symbolic vector-jacobian backward, and adam update kernels live over `corpus.txt`, with instant pre-baked checkpoint playback and a typed-array cpu mini-batch fallback.

## state

- tokenized `corpus.txt` (`uint8` stream over `V = 65` sorted characters) split identically to `src/corpus.sel` into `Dtr` (`229,854` windows of `L = 16`) and `Dte` (`25,540` windows) [not-implemented: webgpu browser trainer]
- gpu storage buffers (or `Float32Array` cpu fallback buffers) holding active model parameters, symbolic gradients, and adam first and second moments `(m, v)` for `mumble` (`65` params), `parrot` (`4,225` params), and `talk` (`34,112` params) [not-implemented: webgpu browser trainer]
- deterministic prng minibatch cursor, step counter, active learning rate, and rolling `Dtr` / `Dte` loss telemetry ring [not-implemented: webgpu browser trainer]
- bundled checkpoint snapshots along `talk`'s `0..4,000`-step training trajectory (plus converged `mumble`, `parrot`, and distilled `taught` weights) for zero-wait timeline scrubbing [not-implemented: webgpu browser trainer]

## capabilities

- execute `sel2metal`-lowered webgpu wgsl compute pipelines for `mumble`, `parrot`, and `talk` forward evaluation, symbolic reverse-mode vjp gradient accumulation, and bias-corrected adam steps (`batch = 64`, `lr = 0.01` for `talk`) inside a dedicated web worker [not-implemented: webgpu browser trainer]
- stream live per-step training `nats/char`, periodic held-out `Dte` `nats/char`, `16 x 16` causal `attn_map` weights on probe prompts, next-character probability distributions, and autoregressive story samples back to the main thread [not-implemented: webgpu browser trainer]
- scrub instantaneously across pre-baked training checkpoints (`step 0` through `step 4,000`, plus distilled `taught`) and resume live gradient updates from any selected checkpoint [not-implemented: webgpu browser trainer]
- fall back automatically to a deterministic `Float32Array` cpu mini-batch engine inside the same web worker when `navigator.gpu` is unavailable, reducing default batch size if needed to sustain interactive frame rates [not-implemented: webgpu browser trainer]

## interfaces

exposes:
- worker message protocol accepting `init`, `select-rung` (`mumble` | `parrot` | `talk` | `taught`), `play`, `pause`, `step`, `scrub-checkpoint`, `set-hyperparams`, and `sample-probe` commands [not-implemented: webgpu browser trainer]
- structured telemetry messages (`telemetry`, `probe-frame`, `sample-token`, `backend-status`, `error`) posted from worker to ui without blocking main-thread rendering [not-implemented: webgpu browser trainer]

depends on:
- [sel-transformer-ladder](sel-transformer-ladder.md) `.sel` definitions as the single mathematical source for lowered wgsl forward and symbolic vjp kernels
- static `corpus.txt` and pre-baked checkpoint bundle served alongside `viewer/` [not-implemented: webgpu browser trainer]

## invariants

- wgsl forward and vjp backward kernels are compiled from the exact `.sel` expressions in `src/models/*.sel` via `sel2metal` rather than hand-written gradient shaders [not-implemented: webgpu browser trainer]
- forward logits and `Dte` `nats/char` computed by the webgpu f32 and cpu fallback engines match the float64 reference (`synth/export.py`) within `1e-4 nats/char` on identical weights [not-implemented: webgpu browser trainer]
- live browser training strictly reads windows from `Dtr` (`indices < 229,854`) and never trains on `Dte` windows [not-implemented: webgpu browser trainer]
