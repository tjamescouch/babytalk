# constraints

invariants, closed-language boundaries, and deployment rules across the `.sel` ladder, physical ecp5 silicon target, and browser workbench.

## single source of model and gradients

> every language model on the ladder (`mumble`, `parrot`, `talk`) is defined once as a pure `@` (`argmin`) expression in `src/models/*.sel` with zero device, autograd, or training-loop annotations inside `net`; never hand-write wgsl backward shaders when lowering browser training kernels from `.sel` via `sel2metal`.

- keep `talk`'s core architecture (`embed(V, 64) >> posenc(L, 64) >> attn(64, 32) >> ffn(64, 128) >> out(64, V)` at `L = 16`, `34,112` weights at `V = 65`) unchanged so `src/models/talk.sel`, teacher-distilled `taught`, `synth/` q5.11 memories, the `iCESugar-Pro` FPGA bitstream, and the browser workbench share identical parameter shapes
- commit generated browser wgsl/js bundles and pre-baked checkpoint artifacts under `viewer/` once built so github pages and contributors run with zero server or local compiler setup

## closed-language rtl boundary

- `sel2rtl/src/check_closed.py --downstream .` scans every tracked and untracked non-ignored file in git for the hardware description module-closing keyword; only `sel2rtl` and the explicit entries in `closed.json` (`synth/distill_taught.py`, `synth/gen_parrot.py`, `synth/board_icesugar_pro/uart.v`, `synth/board_icesugar_pro/gen_board_lm.py`, and burn-down target `synth/gen_lm.py`) may emit hardware modules, and `closed.json`'s `burn_down` set may only shrink
- never include raw hardware module definitions or the hardware module-closing keyword inside markdown docs, `owl/` specs, or `viewer/` web assets

## stack and zero-backend deployment

- core model definitions and ci ladder: `sel` (`selection-calculus`), `sellab`, python 3.11, `jax[cpu]`, `numpy`, `matplotlib`
- silicon simulation and `iCESugar-Pro` (`LFE5U-25F-6BG256C`) synthesis path (`synth/`): `sel2rtl`, `iverilog`, node 22, `owaveform`, `yosys`, `nextpnr-ecp5`, `ecppack`, `icesprog`
- browser workbench (`viewer/`): static `viewer/index.html`, vanilla es modules, web workers, canvas 2d / svg phosphor rendering, and webgpu wgsl with typed-array cpu fallback (`0` backend servers, `0` third-party frontend frameworks)

## corpus isolation and licensing

- `corpus.txt` (`297` validation stories from TinyStories, `255,410` bytes) is redistributed under `CDLA-Sharing-1.0`; preserve that attribution whenever bundling `corpus.txt` for the browser viewer
- license all original `.sel` models, synthesis scripts, browser workbench code, and specifications under `MIT` (`LICENSE`)
- maintain strict `90/10` window isolation (`train(D, 0.9)` vs `test(D, 0.9)`): never evaluate or display held-out `nats/char` on windows used for gradient updates or teacher distillation
