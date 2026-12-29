# live-browser-training

end-to-end interactive flow from opening the static workbench to watching `talk` descend the `nats/char` ladder and babble coherent stories in real time.

## flow

1. reader opens `viewer/index.html` on github pages or a local static server; the workbench renders the verbatim `.sel` source of `talk` alongside the phosphor loss scope, `16 x 16` causal attention matrix, and story sampler [not-implemented: webgpu browser trainer].
2. [babytalk-workbench](../components/babytalk-workbench.md) spawns [webgpu-argmin-trainer](../components/webgpu-argmin-trainer.md) in a background web worker, which fetches `corpus.txt` (`255 KB`), constructs the exact 90/10 `Dtr`/`Dte` window split from [sel-transformer-ladder](../components/sel-transformer-ladder.md), and probes `navigator.gpu` to compile the `sel2metal`-lowered wgsl pipelines [not-implemented: webgpu browser trainer].
3. before live training starts (or while scrubbing the timeline slider), the worker loads pre-baked checkpoints (`step 0 .. 4,000`) so the reader can immediately compare `mumble`, `parrot`, `talk`, and distilled `taught` attention maps and story samples [not-implemented: webgpu browser trainer].
4. reader clicks `Train Live` from random initialization (`step 0`) or from any scrubbed checkpoint; the worker executes batched forward, symbolic vjp backward, and adam update dispatches on `Dtr` and posts loss telemetry frames [not-implemented: webgpu browser trainer].
5. as steps run, the phosphor loss trace drops from `~4.17 nats/char` past `mumble` (`~3.04 nats/char`) and `parrot` (`~2.30 nats/char`) toward `talk` (`~1.50 nats/char`), flipping `context_helps` and `attention_helps` indicators positive as each rung is beaten [not-implemented: webgpu browser trainer].
6. at periodic step intervals and whenever the reader edits the 16-character probe prompt or temperature, the worker evaluates `attn_map` and streams a live token-by-token story sample, visibly progressing from random gibberish to English words, punctuation, and TinyStories sentences [not-implemented: webgpu browser trainer].

## failure modes

- webgpu unavailable or adapter creation refused by the browser: [webgpu-argmin-trainer](../components/webgpu-argmin-trainer.md) switches automatically to the `Float32Array` cpu mini-batch fallback, badges the header `CPU Fallback`, and keeps checkpoint scrubbing, live mini-batch stepping, attention inspection, and story generation fully operational [not-implemented: webgpu browser trainer].
- gpu device lost mid-training (`device.lost`): worker snapshots the latest host-mirrored weights and adam state, re-initializes the webgpu pipeline (or degrades to cpu fallback), and resumes from the last committed step without losing the loss trace [not-implemented: webgpu browser trainer].
- user enters characters outside `corpus.txt`'s 65-character vocabulary in the probe input: workbench highlights unsupported characters inline and maps or strips them cleanly before dispatching token indices to the worker [not-implemented: webgpu browser trainer].
