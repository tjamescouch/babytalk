# babytalk

A character-level language model whose entire definition is an argmin
you can read. No framework, no training loop, no python — the repo is
[sel](https://github.com/tjamescouch/sel), pngs, and text. The model is
a selection; training is what `@` means.

**[Live WebGPU `@` Workbench → `tjamescouch.github.io/babytalk`](https://tjamescouch.github.io/babytalk/)** — train or scrub `mumble`, `parrot`, `talk`, and silicon-distilled `taught` directly in the browser on `sel2metal`-emitted WebGPU WGSL forward + symbolic VJP + Adam shaders (with automatic `Float32Array` CPU fallback).

<img src="viewer/hero.png" width="880" alt="babytalk zero-backend WebGPU @ Workbench: verbatim talk.sel soft-selection transformer source, phosphor held-out loss ladder (mumble -> parrot -> talk -> taught), 16x16 causal attention matrix on 'Once upon a time', and live autoregressive story sampler">

```math
\hat\theta \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i} \mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\; y_i\big)
```

```sel
talk = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
talk via adam(0.01, 4000) batch 64
```

where `net` is a causal transformer in five lines — its attention
block exactly

```math
y_i \;=\; x_i + \sum_{j \le i} \frac{e^{(W_q x_i)\cdot(W_k x_j)/\sqrt{d_k}}}{\sum_{j' \le i} e^{(W_q x_i)\cdot(W_k x_{j'})/\sqrt{d_k}}}\; W_v x_j
```

```sel
embed(v, d)  ? Em[v, d] = \x. Em[x]
posenc(n, d) ? P[n, d]  = \xs. xs + P

attn(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\x. x + W2 relu(W1 x + b1) + b2)

out(dm, v) ? Wo[v, dm] = map(\x. Wo norm(x))

net = embed(V, 64) >> posenc(L, 64) >> attn(64, 32) >> ffn(64, 128) >> out(64, V)
```

The causal mask is not a feature. A soft selection weights position `j`
by `exp(-score/t)`, so adding `1e9` to every future position's score
removes it exactly — the mask is one indexed definition, `M`.

## The ladder

Three models climb over the same corpus, one selection per file in
[`src/models/`](src/models/) over a shared [`src/corpus.sel`](src/corpus.sel),
and the claim of this page is the ordering of their held-out losses:

| model | knows | held out (nats/char) |
|---|---|---|
| `mumble` | which letters are common | 3.044 |
| `parrot` | which letter follows which | 2.298 |
| `talk` | sixteen letters of context, by attention | **1.497** |

```math
\mathrm{context\ helps:}\ \ell_{\mathrm{mumble}} - \ell_{\mathrm{parrot}} > 0,
\qquad \mathrm{attention\ helps:}\ \ell_{\mathrm{parrot}} - \ell_{\mathrm{talk}} > 0
```

`context_helps = mumble_heldout - parrot_heldout` and
`attention_helps = parrot_heldout - talk_heldout` live in
[`src/ladder.sel`](src/ladder.sel); `sel run` concatenates the files
into one program. CI re-trains all three from scratch on every push
and fails if either gap comes out non-positive.

<img src="figures/parrot.png" width="640" alt="The parrot's 65x65 letter-transition table as a heatmap: the dense lowercase block, sparse uppercase rows that only start sentences, and the punctuation bands -- the corpus's spelling, visible as structure">

The figure is `parrot`'s entire learned state — the letter-transition
table, with the corpus's spelling visible as structure: the dense
lowercase block, the uppercase rows that only start sentences, the
punctuation bands. The title carries the objective and the solver's
verdict. It is drawn by [sellab](https://github.com/tjamescouch/sellab)
replaying [`transcripts/parrot.txt`](transcripts/parrot.txt), three
lines of text; CI replays it too.

<img src="figures/attn.png" width="860" alt="talk's 16x16 causal attention matrix on held-out 'Once upon a time', paired with its next-character belief distribution placing 76.9% probability on the true held-out continuation ','">

Exposing the soft selection inside `attn(64, 32)` as `attn_map(Wq, Wk, xs)`
in [`src/models/talk.sel`](src/models/talk.sel) shows what the third rung
actually routes on an untouched held-out window (`"Once upon a time"`):
strictly lower-triangular causal weights where query `'e'` attends back
across `"time"` and phrase boundaries to place **76.9%** mass on the
true held-out continuation `','`.

## Scaled up: bigbabytalk

[bigbabytalk](https://github.com/tjamescouch/bigbabytalk) is the same
idea taken further. babytalk is the small end: one attention layer,
sixteen characters of context, 255 KB of stories, trained on a laptop
CPU in seconds, and small enough to put on silicon. bigbabytalk keeps
the model a single `@` on one page of sel, with the same `embed`,
`posenc`, `ffn` and `out` and the same soft-selection attention, and
grows everything around it: stacked multi-head blocks, the full 2.23 GB
TinyStories corpus, and training on Apple Silicon GPUs through
[sel2metal](https://github.com/tjamescouch/sel2metal). Start here to
read the model; go there to see how far it scales.

## Run it

```sh
pip install selection-calculus         # or: pip install git+https://github.com/tjamescouch/sel
sel run src/corpus.sel src/models/*.sel src/ladder.sel --show-all
                                       # the whole ladder, ~35 s on a laptop
sel compile src/corpus.sel src/models/talk.sel -o talk.py
                                       # the transformer as standalone JAX
```

## What is checked

- the ladder's ordering: CI re-trains all three models and gates on
  both gaps being positive, numbers parsed from `sel run --show-all`;
- the figures: CI replays the sellab transcript and renders the
  attention and simulator waveform traces;
- the table above is pasted from the last local run; the losses CI
  measures drift slightly with hardware and seeds, the ordering may not.

## The corpus

`corpus.txt` is 297 complete stories (255 KB) from the validation split
of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Eldan & Li, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)),
redistributed under
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Everything else in
this repository is MIT.

## On silicon

In [`synth/`](synth/), the whole 34,112-weight transformer (`talk_lm.v`)
runs as all-32-bit Q5.11 Verilog — embed + positional encoding, causal
attention with LUT softmax and a 32-step restoring divider, ReLU FFN,
exact variance + one-step Newton `rsqrt` LayerNorm, output head, and a
16-bit LFSR Gumbel-max sampler feeding each sampled character back into
the sliding 16-character window. Across **40 autoregressive characters**
(`5,037,803` clock cycles, `50,378,035` simulation units), three
independent referees agree **byte for byte**: the integer reference
(`qref.py`), Icarus Verilog, and
[owaveform](https://github.com/tjamescouch/owaveform) (`sim_lm.mjs`).

<img src="figures/wave_lm.png" width="860" alt="The full 34,112-weight Q5.11 storyteller talk_lm.v simulated in owaveform across 40 autoregressive characters (50.4M sim units), matching qref.py and Icarus byte for byte, with a zoomed view inside character 1's 21-state FSM pass">

Distilling a 2-layer, 4-head, 64-character-context teacher (`111,360`
weights, `1.313` nats/char strided tail) back into the exact same
34,112-weight `talk` student (`synth/distill_taught.py`) lowers full
held-out `Dte` loss from **`1.483` to `1.430` nats/char** in both
float64 and Q5.11 (`97.0%` integer-datapath top-1 agreement, zero
saturation rails triggered), and its exported `taught_lm_w.hex` runs on
**unmodified `talk_lm.v`** byte-for-byte against `qref.py`. Synthesising
all four RTL designs against Lattice ECP5 in Yosys (`synth/ecp5_audit.py`)
places `parrot_post.v` (`1,788` `LUT4`) and
`parrot_pre.v` (`362` `LUT4`, `2` `MULT18X18D`, `15` block RAMs) straight onto an
`LFE5U-25F`, while [`synth/board_icesugar_pro/`](synth/board_icesugar_pro/README.md)
places, routes, and runs the **entire 34,112-weight distilled `taught`
transformer on physical `iCESugar-Pro` (`LFE5U-25F-6BG256C`) silicon** (`44 / 56`
`DP16KD` block RAMs, `3 / 28` `MULT18X18D` DSP slices, `5,111 / 24,288` LUTs = `21%`,
`45.55 MHz` `Fmax`), streaming **256 TinyStories characters at `33.7 chars/sec` over
`115200 8N1` UART with 100% byte-for-byte parity against `qref.py`**
(**[Open Live Silicon Capture (`transformer_silicon_capture.vcd`) in `owaveform` →](https://tjamescouch.github.io/owaveform/?vcd=https://raw.githubusercontent.com/tjamescouch/babytalk/main/synth/board_icesugar_pro/transformer_silicon_capture.vcd)**).

And the parrot is on silicon **both ways** through
[sel2rtl](https://github.com/tjamescouch/sel2rtl) →
[owaveform](https://github.com/tjamescouch/owaveform): a post-trained
chip with SEL's table baked in, and a pre-trained one whose circuit IS
the training rule — one BRAM increment per character — which starts
empty, catches the baked chip inside a thousand characters, and
finishes within half a point of it on held-out text (ahead, on the last
local run: 30.3% vs 29.8%; CI gates the gap at two points), every
learning-curve point bit-exact in two simulators.

<img src="figures/parrot_chip.png" width="860" alt="Two parrot chips: the pre-trained learner's cumulative accuracy climbing from 20% to ride the post-trained chip's line within a thousand streamed characters -- every point verified bit for bit against the integer reference">

<img src="figures/wave_head.png" width="860" alt="The prediction head simulated in owaveform: start and done pulses for 8 held-out contexts, the pred staircase, and the character the chip picked annotated at each done pulse -- every pick equals the float model's argmax">
