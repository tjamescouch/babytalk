# babytalk-workbench

zero-backend static browser instrument (`viewer/index.html`) presenting the verbatim `.sel` transformer program alongside a live `nats/char` phosphor loss curve, `16 x 16` causal attention heatmap, next-character belief bars, and live token-by-token story generation.

## state

- active rung selection (`mumble`, `parrot`, `talk`, or silicon-distilled `taught`), training transport state (`playing`, `paused`, step count, throughput, active backend badge `WebGPU` vs `CPU Fallback`), and checkpoint slider position
- phosphor-scope trace buffers holding minibatch training loss, held-out `nats/char` curve, horizontal rung reference markers (`mumble 3.044`, `parrot 2.298`, `talk 1.497`, `taught 1.430`), and live gap readouts (`context_helps`, `attention_helps`)
- active 16-character inspection window (defaulting to held-out `"Once upon a time"`), `16 x 16` lower-triangular causal attention matrix, or `65 x 65` bigram transition heatmap when `parrot` is selected
- live autoregressive story sampler state (seed prompt, temperature control, generated character stream, and per-step evolution snapshots from step-0 gibberish to coherent TinyStories prose)

## capabilities

- display the verbatim `.sel` source of the active model (`mumble.sel`, `parrot.sel`, or the 15-line `talk.sel` causal `@` program) with synchronized highlighting linking `embed`, `posenc`, `attn`, `ffn`, `out`, and `@` to their live visual panels
- plot real-time training and held-out `nats/char` (and `bits/char`) on a calibrated phosphor graticule showing `talk` crossing below `mumble` and `parrot` as optimizer steps advance
- render the `16 x 16` causal soft-selection heatmap on any user-typed or preset 16-character window, updating hover tooltips with exact query/key characters, dot-product scores, and next-character top-k probabilities
- stream token-by-token autoregressive story continuations at fixed or user-chosen temperature and seed as training progresses, showing the exact same prompt evolve from uniform random characters (`~4.17 nats/char`) through letter frequencies (`mumble`), bigram syllables (`parrot`), and grammatical short stories (`talk` and `taught`)
- scrub a pre-baked checkpoint slider from step `0` to `4,000` for instant zero-compute inspection on mobile or low-power devices, then resume live Adam steps in-browser
- connect directly from the browser over `115200 8N1` USB serial to a plugged-in `iCESugar-Pro` FPGA to send custom 16-character prompts (`'P'`) and compare physical silicon characters side-by-side against the WebGPU model [not-implemented: live WebSerial browser-to-FPGA prompt and token streaming in the babytalk workbench]

## interfaces

exposes:
- static zero-backend web application at `viewer/index.html` deployable directly to GitHub Pages or any static file server
- keyboard and pointer controls for rung switching, play/pause/reset, checkpoint scrubbing, prompt editing, and temperature tuning

depends on:
- [webgpu-argmin-trainer](webgpu-argmin-trainer.md) for background training, checkpoint loading, attention probing, and token sampling
- [sel-transformer-ladder](sel-transformer-ladder.md) for verbatim `.sel` source files and `corpus.txt`

## invariants

- runs `100%` client-side with zero backend API calls, zero telemetry pings, and zero external runtime frameworks
- main-thread interactions remain responsive at `60` FPS while training and sampling execute asynchronously inside the Web Worker
- `.sel` source code displayed in the workbench matches `src/models/*.sel` byte for byte so shown math and executed kernels never drift
