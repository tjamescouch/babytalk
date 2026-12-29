# sel-transformer-ladder

three-rung pure selection calculus (`sel`) character-level language model ladder (`mumble`, `parrot`, `talk`) over 16-character story windows, together with held-out gap assertions and byte-exact q5.11 silicon deployment on lattice ecp5 hardware.

## state

- shared story corpus (`corpus.txt`, `297` stories, `255,410` bytes, `V = 65` character vocabulary) partitioned into `L = 16` sliding windows with a `90/10` train/test split (`229,854` training windows, `25,540` held-out windows)
- `mumble` parameters (`src/models/mumble.sel`): unigram logit vector `G[65]` (`65` weights)
- `parrot` parameters (`src/models/parrot.sel`): bigram transition logit table `B[65, 65]` (`4,225` weights), plus post-trained and online-learning hardware bigram tables
- `talk` parameters (`src/models/talk.sel`): single-layer causal transformer (`34,112` weights across `Em[65, 64]`, `P[16, 64]`, `Wq[32, 64]`, `Wk[32, 64]`, `Wv[64, 64]`, `W1[128, 64]`, `b1[128]`, `W2[64, 128]`, `b2[64]`, and `Wo[65, 64]`)
- quantized signed 16-bit q5.11 weight memories (`[-3241, +3027]`), activation and lookup-table block RAMs, and 16-bit LFSR Gumbel-max sampler state (`SEED = 0xACE1`) driving simulation and physical `iCESugar-Pro` (`LFE5U-25F-6BG256C`) silicon

## capabilities

- define `mumble`, `parrot`, and `talk` each as a single declarative `@` (`argmin`) objective minimizing mean per-character cross-entropy over training windows
- express scaled dot-product causal self-attention inside `talk` purely via soft selection `%[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))`, masking future positions by adding `1e9` where `pos[j] > pos[i]` without a dedicated causal-mask primitive
- expose the `16 x 16` causal soft-selection matrix `attn_map(Wq, Wk, xs)` for any 16-character input window
- evaluate held-out cross-entropy in `nats/char` across all three rungs and compute `context_helps = mumble_heldout - parrot_heldout` and `attention_helps = parrot_heldout - talk_heldout`
- render `parrot`'s learned `65 x 65` character-transition heatmap by replaying `transcripts/parrot.txt`
- distil a 2-layer, 4-head, 64-character-context teacher (`111,360` weights) into the 34,112-weight `taught` student, lowering full held-out loss from `1.483` to `1.430 nats/char` in both `float64` and 32-bit q5.11
- export `talk`, distilled `taught`, and pre/post-trained `parrot` chips into 32-bit q5.11 integer hardware designs verified bit-for-bit and byte-for-byte across the Python integer reference, Icarus simulation, and `owaveform`
- synthesize, place, route, and run the full 34,112-weight distilled `taught` transformer on physical `iCESugar-Pro` (`LFE5U-25F-6BG256C`) silicon (`44 / 56` `DP16KD` block RAMs, `3 / 28` `MULT18X18D` DSP slices, `5,111 / 24,288` LUTs = `21%`, `45.55 MHz` `Fmax` running at `25 MHz`), streaming `256` autoregressive TinyStories characters at `33.7 chars/sec` over `115200 8N1` UART (`'G'`, `'P' + 16B`, `'N'` framing) with `100%` byte-exact parity against the q5.11 reference and captured live in `owaveform` (`transformer_silicon_capture.vcd`)
- compile the full 34,112-weight BRAM-pipelined causal transformer core directly from `.sel` without hand-written emitter scripts [not-implemented: compile the full 34,112-weight BRAM-pipelined causal transformer core directly through sel2rtl slice.py to retire the final hand-written gen_lm.py burn-down emitter]

## interfaces

exposes:
- `.sel` program modules `src/corpus.sel`, `src/models/mumble.sel`, `src/models/parrot.sel`, `src/models/talk.sel`, and `src/ladder.sel`
- exported float and q5.11 weight archives, held-out probe references, `owaveform` VCD silicon capture (`synth/board_icesugar_pro/transformer_silicon_capture.vcd`), `iCESugar-Pro` bitstream (`babytalk_lm.bit`), and UART host driver (`babble.py`)

depends on:
- `corpus.txt` at repository root
- `selection-calculus`, `sellab`, `sel2rtl`, `iverilog`, `owaveform`, and Lattice ECP5 open-source synthesis tools (`yosys`, `nextpnr-ecp5`, `ecppack`)

## invariants

- held-out losses strictly descend at every rung: `context_helps > 0` (`mumble_heldout > parrot_heldout`) and `attention_helps > 0` (`parrot_heldout > talk_heldout`)
- `attn_map(Wq, Wk, xs)[i, j]` equals zero (to floating-point underflow `exp(-1e9 / sqrt(32))`) for every future index `j > i`, and every row sums to `1.0`
- zero target characters from held-out windows appear in training windows or teacher distillation
- all nine q5.11 32-bit saturation rails record zero engagements across held-out evaluation windows for both `talk` and distilled `taught`, and physical `LFE5U-25F` UART output matches `synth/qref.py` byte for byte
