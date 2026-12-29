# babytalk-workbench

zero-backend static browser instrument (`viewer/index.html`) presenting the exact 15-line `.sel` transformer program alongside a live `nats/char` phosphor loss curve, `16 x 16` causal attention heatmap, next-character belief bars, and live token-by-token story generation.

## state

- active rung selection (`mumble`, `parrot`, `talk`, or silicon-distilled `taught`), training transport state (`playing`, `paused`, `step`, `steps/sec`, active backend badge `WebGPU` vs `CPU Fallback`), and checkpoint slider position [not-implemented: webgpu browser trainer]
- phosphor-scope trace buffers holding `Dtr` minibatch loss, `Dte` held-out `nats/char` curve, horizontal rung reference markers (`mumble 3.044`, `parrot 2.298`, `talk 1.497`, `taught 1.430`), and live gap readouts (`context_helps`, `attention_helps`) [not-implemented: webgpu browser trainer]
- active 16-character inspection window (defaulting to held-out `"Once upon a time"`), `16 x 16` lower-triangular `attn_map` matrix, or `65 x 65` `parrot` transition heatmap when `parrot` is selected [not-implemented: webgpu browser trainer]
- live autoregressive story sampler state (seed prompt, temperature slider, generated character stream, and per-step evolution snapshots from step-0 gibberish to coherent TinyStories prose) [not-implemented: webgpu browser trainer]

## capabilities

- display the verbatim `.sel` source of the active model (`mumble.sel`, `parrot.sel`, or the 15-line `talk.sel` causal `@` program) with synchronized highlighting linking `embed`, `posenc`, `attn`, `ffn`, `out`, and `@` to their live visual panels [not-implemented: webgpu browser trainer]
- plot real-time training and held-out `nats/char` (and `bits/char`) on a calibrated phosphor graticule showing `talk` crossing below `mumble` and `parrot` as optimizer steps advance [not-implemented: webgpu browser trainer]
- render the `16 x 16` causal soft-selection heatmap `A[i, j]` on any user-typed or preset 16-character window, updating hover tooltips with exact query/key characters, dot-product scores, and next-character top-k probabilities (such as `','` after `"Once upon a time"`) [not-implemented: webgpu browser trainer]
- stream token-by-token autoregressive story continuations at fixed or user-chosen temperature and seed as training progresses, letting readers watch the exact same prompt evolve from uniform random characters (`~4.17 nats/char`) through letter frequencies (`mumble`), bigram syllables (`parrot`), and grammatical short stories (`talk`) [not-implemented: webgpu browser trainer]
- scrub a pre-baked checkpoint slider from step `0` to `4,000` for instant zero-compute inspection on mobile or low-power devices, then click `Train Live` to continue adam steps in-browser [not-implemented: webgpu browser trainer]

## interfaces

exposes:
- static zero-backend web application at `viewer/index.html` deployable directly to github pages or any static file server [not-implemented: webgpu browser trainer]
- accessible keyboard and pointer controls for rung switching, play/pause/reset, checkpoint scrubbing, prompt editing, and temperature tuning [not-implemented: webgpu browser trainer]

depends on:
- [webgpu-argmin-trainer](webgpu-argmin-trainer.md) for background training, checkpoint loading, attention probing, and token sampling
- [sel-transformer-ladder](sel-transformer-ladder.md) for verbatim `.sel` source files and `corpus.txt`

## invariants

- runs 100% client-side with zero backend api calls, zero telemetry pings, and zero external runtime frameworks [not-implemented: webgpu browser trainer]
- main-thread ui interactions remain responsive at 60 fps while training and sampling execute asynchronously inside the web worker [not-implemented: webgpu browser trainer]
- `.sel` code shown in the workbench is loaded directly from `src/models/*.sel` (or verified byte-identical generated bundle) so documentation and executed kernels never drift [not-implemented: webgpu browser trainer]
