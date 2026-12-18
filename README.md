# babytalk

A character-level language model whose entire definition is an argmin
you can read. No framework, no training loop, no python — the repo is
[sel](https://github.com/tjamescouch/sel), pngs, and text. The model is
a selection; training is what `@` means.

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

## Run it

```sh
pip install git+https://github.com/tjamescouch/sel
sel run src/corpus.sel src/models/*.sel src/ladder.sel --show-all
                                       # the whole ladder, ~35 s on a laptop
sel compile src/corpus.sel src/models/talk.sel -o talk.py
                                       # the transformer as standalone JAX
```

## What is checked

- the ladder's ordering: CI re-trains all three models and gates on
  both gaps being positive, numbers parsed from `sel run --show-all`;
- the figure: CI replays the sellab transcript and requires the png;
- the table above is pasted from the last local run; the losses CI
  measures drift slightly with hardware and seeds, the ordering may not.

## The corpus

`corpus.txt` is 297 complete stories (255 KB) from the validation split
of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Eldan & Li, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)),
redistributed under
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Everything else in
this repository is MIT.

## Where this goes

- **babble** — sampling from `talk` in-language needs a categorical
  draw family in sel; when it lands, the generated text joins this page.
- **the attention map** — exposing the trained head's weights on a
  held-out window as a drawable definition.
- **silicon** — underway in [`synth/`](synth/): Q5.11 carries the
  model at 99.8% next-char agreement, and the prediction head already
  runs as generated Verilog — bit-exact in Icarus, argmax-exact in
  owaveform, with the waveform figure drawn from the simulator's own
  change lists — through
  [sel2rtl](https://github.com/tjamescouch/sel2rtl) →
  [owaveform](https://github.com/tjamescouch/owaveform). The attention
  block is the next stage. And the parrot is on silicon **both ways**:
  a post-trained chip with SEL's table baked in, and a pre-trained one
  whose circuit IS the training rule — one BRAM increment per
  character — which starts empty, catches the baked chip inside a
  thousand characters, and finishes within half a point of it on
  held-out text (ahead, on the last local run: 30.3% vs 29.8%; CI
  gates the gap at two points), every learning-curve point bit-exact
  in two simulators.

<img src="figures/parrot_chip.png" width="860" alt="Two parrot chips: the pre-trained learner's cumulative accuracy climbing from 20% to ride the post-trained chip's line within a thousand streamed characters -- every point verified bit for bit against the integer reference">

<img src="figures/wave_head.png" width="860" alt="The prediction head simulated in owaveform: start and done pulses for 8 held-out contexts, the pred staircase, and the character the chip picked annotated at each done pulse -- every pick equals the float model's argmax">
