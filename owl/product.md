# babytalk

character-level language model ladder defined as pure selection calculus `argmin` (`@`) expressions over a 255 kb story corpus, paired with verified q5.11 silicon rtl and a zero-backend in-browser webgpu training workbench.

## components

- [sel-transformer-ladder](components/sel-transformer-ladder.md) - three-rung pure `.sel` unigram, bigram, and causal soft-selection transformer `argmin` ladder plus q5.11 silicon datapath export
- [webgpu-argmin-trainer](components/webgpu-argmin-trainer.md) - `sel2metal`-lowered webgpu wgsl forward, symbolic vjp backward, and adam training worker with checkpoint playback and cpu fallback
- [babytalk-workbench](components/babytalk-workbench.md) - zero-backend static browser instrument displaying the 15-line `.sel` model beside live `nats/char` phosphor loss traces, causal attention heatmaps, and live story sampling

## behaviors

- [live-browser-training](behaviors/live-browser-training.md) - training or scrubbing `mumble`, `parrot`, and `talk` live in the browser while inspecting attention routing and evolving story prose
- [gradient-and-loss-verification](behaviors/gradient-and-loss-verification.md) - proving held-out ladder loss ordering, symbolic vjp parity, and byte-exact q5.11 silicon referee agreement

## constraints

see [constraints.md](constraints.md)
