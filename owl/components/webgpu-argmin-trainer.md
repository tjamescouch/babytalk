# webgpu-argmin-trainer

browser web-worker execution engine running lowered webgpu forward, symbolic vector-jacobian backward, and adam update kernels live over `corpus.txt`, with instant pre-baked checkpoint playback and a typed-array cpu fallback.

## state

- tokenized `corpus.txt` (`uint8` stream over `V = 65` sorted characters) partitioned identically to `src/corpus.sel` into `229,854` training windows and `25,540` held-out windows of length `L = 16`
- gpu storage buffers (or `Float32Array` cpu fallback buffers) holding active model parameters, symbolic gradients, and adam first and second moments for `mumble` (`65` weights), `parrot` (`4,225` weights), and `talk` (`34,112` weights)
- deterministic minibatch PRNG cursor, step counter, active learning rate, and rolling training and held-out `nats/char` telemetry ring
- bundled checkpoint snapshots along `talk`'s `0..4,000`-step training trajectory (plus converged `mumble`, `parrot`, and silicon-distilled `taught` weights) for zero-wait timeline scrubbing

## capabilities

- execute `sel2metal`-lowered WebGPU WGSL compute pipelines for `mumble`, `parrot`, and `talk` forward evaluation, symbolic reverse-mode gradient accumulation, and bias-corrected Adam steps (`batch = 64`, `lr = 0.01` for `talk`) inside a dedicated Web Worker
- stream live per-step training `nats/char`, periodic held-out `nats/char`, `16 x 16` causal attention weights on probe prompts, next-character probability distributions, and autoregressive story samples back to the main thread
- scrub instantaneously across pre-baked training checkpoints (`step 0` through `step 4,000`, plus distilled `taught`) and resume live gradient updates from any selected checkpoint
- fall back automatically to a deterministic `Float32Array` CPU mini-batch engine inside the same Web Worker when WebGPU is unavailable, scaling batch size if needed to sustain interactive frame rates

## interfaces

exposes:
- worker message protocol accepting rung selection (`mumble`, `parrot`, `talk`, `taught`), transport (`play`, `pause`, `step`), checkpoint scrubbing, hyperparameter updates, and probe sampling commands
- structured non-blocking worker events delivering loss telemetry, attention and probability probe frames, streamed sample characters, and active compute-backend status

depends on:
- [sel-transformer-ladder](sel-transformer-ladder.md) `.sel` definitions as the single mathematical source for lowered forward and symbolic gradient kernels
- static `corpus.txt` and pre-baked checkpoint bundle served alongside `viewer/`

## invariants

- forward and reverse-mode backward kernels are compiled directly from `src/models/*.sel` rather than hand-written gradient shaders
- forward logits and held-out `nats/char` computed by the WebGPU `f32` and CPU fallback engines match the `float64` reference within `1e-4 nats/char` on identical weights
- live browser training reads strictly from training windows (`indices < 229,854`) and never updates gradients on held-out windows
