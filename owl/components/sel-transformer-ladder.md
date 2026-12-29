# sel-transformer-ladder

three-rung pure selection calculus (`sel`) character-level language model ladder (`mumble`, `parrot`, `talk`) over 16-character story windows, together with held-out gap assertions and q5.11 fixed-point silicon lowering.

## state

- shared story corpus (`corpus.txt`, 297 stories, 255,410 bytes, `V = 65` character vocabulary) partitioned by `src/corpus.sel` into `L = 16` sliding windows with a 90/10 train/test split (`Dtr` = 229,854 windows, `Dte` = 25,540 windows)
- `mumble` parameters (`src/models/mumble.sel`): unigram logit vector `G[V]` (`65` weights)
- `parrot` parameters (`src/models/parrot.sel`): bigram transition logit table `B[V, V]` (`4,225` weights), plus `synth/chips/parrot_post.sel` and `synth/chips/parrot_pre.sel` integer tables
- `talk` parameters (`src/models/talk.sel`): single-layer causal transformer (`34,112` weights across `Em[65, 64]`, `P[16, 64]`, `Wq[32, 64]`, `Wk[32, 64]`, `Wv[64, 64]`, `W1[128, 64]`, `b1[128]`, `W2[64, 128]`, `b2[64]`, and `Wo[65, 64]`)
- quantized q5.11 weight memories (`talk_weights.npz`, `taught_lm_w.hex`) and 16-bit lfsr gumbel-max sampler state (`SEED = 0xACE1`) for hardware verification in `synth/`

## capabilities

- define `mumble`, `parrot`, and `talk` each as a single declarative `@` (`argmin`) objective minimizing mean per-character cross-entropy `+[i] xent(..., y[i]) / L` over `Dtr`
- express scaled dot-product causal self-attention inside `talk` purely via soft selection `%[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))`, masking future positions by adding `1e9` where `pos[j] > pos[i]` without a dedicated causal-mask primitive
- expose the `16 x 16` causal soft-selection matrix `attn_map(Wq, Wk, xs)` for any 16-character input window
- evaluate held-out cross-entropy (`mumble_heldout`, `parrot_heldout`, `talk_heldout`) in `nats/char` on `Dte` and compute `context_helps = mumble_heldout - parrot_heldout` and `attention_helps = parrot_heldout - talk_heldout` in `src/ladder.sel`
- replay `transcripts/parrot.txt` through `sellab` to render `parrot`'s learned `65 x 65` character-transition heatmap (`figures/parrot.png`)
- export `talk` and teacher-distilled `taught` (`synth/distill_taught.py`) into 32-bit q5.11 integer reference (`synth/qref.py`) and verilog (`talk_head.v`, `talk_lm.v`, `parrot_post.v`, `parrot_pre.v`) verified byte-for-byte across `qref.py`, icarus verilog, and `owaveform`

## interfaces

exposes:
- `.sel` program modules `src/corpus.sel`, `src/models/mumble.sel`, `src/models/parrot.sel`, `src/models/talk.sel`, and `src/ladder.sel` executable via `sel run` or `sel compile`
- exported float and q5.11 weight archives, held-out probe references (`talk_ref.json`, `talk_gen_ref.json`, `taught_report.json`), and diagnostic figures (`figures/*.png`)

depends on:
- `corpus.txt` at repository root
- `selection-calculus` (`sel`), `sellab`, `sel2rtl`, `iverilog`, and `owaveform` toolchains for cli training, plotting, and rtl simulation

## invariants

- held-out losses strictly descend at every rung on `Dte`: `context_helps > 0` (`mumble_heldout > parrot_heldout`) and `attention_helps > 0` (`parrot_heldout > talk_heldout`)
- `attn_map(Wq, Wk, xs)[i, j]` equals zero (to floating-point underflow `exp(-1e9 / sqrt(32))`) for every future index `j > i`, and every row sums to `1.0`
- zero target characters from `Dte` appear in `Dtr` or in teacher distillation (`synth/distill_taught.py`)
- all nine q5.11 32-bit saturation rails in `synth/qref.py` record zero engagements across held-out evaluation windows for both `talk` and distilled `taught`
