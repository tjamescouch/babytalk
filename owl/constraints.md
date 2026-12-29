# constraints

invariants, closed-language boundaries, and deployment rules across the `.sel` ladder, silicon synthesis path, and browser workbench.

## single source of model & gradients

> every language model on the ladder (`mumble`, `parrot`, `talk`) is defined once as a pure `@` (`argmin`) expression in `src/models/*.sel` with zero device, autograd, or training-loop annotations inside `net`; never hand-write wgsl backward shaders when lowering browser training kernels from `.sel` via `sel2metal`.

- keep `talk`'s core architecture (`embed(V, 64) >> posenc(L, 64) >> attn(64, 32) >> ffn(64, 128) >> out(64, V)` at `L = 16`, `34,112` weights at `V = 65`) unchanged so `src/models/talk.sel`, distilled `taught`, `synth/` q5.11 roms, and the browser workbench share identical parameter shapes.
- commit generated browser wgsl/js bundles and pre-baked checkpoint artifacts under `viewer/` once built so github pages and contributors run with zero server or local compiler setup [not-implemented: webgpu browser trainer].

## closed-language rtl boundary (`closed.json`)

- `sel2rtl/src/check_closed.py --downstream .` scans every tracked and untracked non-ignored file in git for the verilog module-terminating keyword; only `sel2rtl` and the explicit entries in `closed.json` (`synth/distill_taught.py`, `synth/gen_parrot.py`, `synth/gen_lm.py`) may emit verilog modules, and `closed.json`'s `burn_down` set may only shrink.
- never include raw verilog module definitions or the verilog module-closing keyword inside markdown docs, `owl/` specs, or `viewer/` web assets.

## stack & zero-backend deployment

- core model definitions and ci ladder: `sel` (`selection-calculus`), `sellab`, python 3.11, `jax[cpu]`, `numpy`, `matplotlib`.
- silicon path (`synth/`): `sel2rtl`, `iverilog`, node 22, `owaveform`.
- browser workbench (`viewer/`): static `viewer/index.html`, vanilla es modules, web workers, canvas 2d / svg phosphor rendering, and webgpu wgsl with pure typed-array cpu fallback (`zero` backend servers, `zero` third-party frontend frameworks) [not-implemented: webgpu browser trainer].

## corpus isolation & licensing

- `corpus.txt` (297 validation stories from TinyStories, 255,410 bytes) is redistributed under `CDLA-Sharing-1.0`; preserve that attribution whenever bundling `corpus.txt` for the browser viewer.
- license all original `.sel` models, synthesis scripts, browser workbench code, and specifications under `MIT` (`LICENSE`).
- maintain strict 90/10 window isolation (`train(D, 0.9)` vs `test(D, 0.9)`): never evaluate or display held-out `nats/char` on windows used for gradient updates.
