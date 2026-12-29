# babytalk

character-level language model ladder defined as pure selection calculus `argmin` (`@`) expressions over a 255 kb story corpus, paired with physical ecp5 silicon deployment and a zero-backend webgpu training workbench.

## components

- [sel-transformer-ladder](components/sel-transformer-ladder.md) - three-rung `.sel` unigram, bigram, and causal soft-selection transformer `argmin` ladder plus byte-exact q5.11 `iCESugar-Pro` (`LFE5U-25F`) silicon deployment
- [webgpu-argmin-trainer](components/webgpu-argmin-trainer.md) - lowered webgpu forward, symbolic reverse-mode backward, and adam training worker with checkpoint playback and cpu fallback
- [babytalk-workbench](components/babytalk-workbench.md) - zero-backend browser instrument displaying the 15-line `.sel` model beside live `nats/char` phosphor loss traces, causal attention heatmaps, and story sampling

## behaviors

- [live-browser-training](behaviors/live-browser-training.md) - training or scrubbing `mumble`, `parrot`, `talk`, and `taught` live in the browser while inspecting attention routing and evolving story prose
- [gradient-and-loss-verification](behaviors/gradient-and-loss-verification.md) - proving held-out ladder loss ordering, symbolic gradient parity, and byte-exact q5.11 simulator and physical ecp5 silicon agreement

## constraints

see [constraints.md](constraints.md)
