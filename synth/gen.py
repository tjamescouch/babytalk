"""Stage 1 of the silicon path: generate Verilog for the prediction
head -- Wo times the normalised hidden state, 65 logits and a hardware
argmax, so the chip picks the next character.

Needs a sel2rtl checkout (the emitter lives there):

    SEL2RTL=~/dev/sel2rtl python synth/gen.py       # after export.py

Writes synth/out/talk_head.v and talk_head_tb.v; the testbench expects
the bit-exact integer logits of sel2rtl's own reference forward.
"""
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"

sel2rtl_dir = pathlib.Path(os.environ.get("SEL2RTL", HERE.parent.parent / "sel2rtl"))
if not (sel2rtl_dir / "src" / "sel2rtl" / "__init__.py").exists():
    sys.exit(f"sel2rtl not found at {sel2rtl_dir}; set SEL2RTL=/path/to/sel2rtl")
sys.path.insert(0, str(sel2rtl_dir / "src"))

from sel2rtl import Layer, emit_verilog_seq, prove_no_overflow, q_ref_forward, quantize  # noqa: E402


def main():
    W = np.load(OUT / "talk_weights.npz")
    ref = json.loads((OUT / "talk_ref.json").read_text())
    frac = ref["frac"]

    head = [Layer(name="out0", W=np.asarray(W["Wo"]), b=np.zeros(W["Wo"].shape[0]),
                  relu=False)]
    # the head input is a layernormed vector: |x| is bounded by sqrt(d)
    headroom = prove_no_overflow(head, frac, x_abs_max=8.0)
    print(f"no-overflow headroom: {headroom:.1f} bits")
    assert headroom > 0

    x_tests_q = np.asarray(ref["head_in"], dtype=np.int64)
    design, tb = emit_verilog_seq(head, x_tests_q, frac=frac)
    (OUT / "talk_head.v").write_text(design)
    (OUT / "talk_head_tb.v").write_text(tb)

    # the chip's argmax must be the model's next character on every probe
    for i, xq in enumerate(x_tests_q):
        yq, pred = q_ref_forward(head, xq, frac)
        assert pred == ref["argmax"][i], (i, pred, ref["argmax"][i])
        gap = np.max(np.abs(yq / (1 << frac) - np.asarray(ref["logits"][i])))
        assert gap < 0.25, gap
    print(f"8 probes: quantized head agrees with the float model's argmax, "
          f"logit gap < 0.25")
    print(f"wrote {OUT / 'talk_head.v'} and talk_head_tb.v "
          f"({len(design.splitlines())} + {len(tb.splitlines())} lines)")


if __name__ == "__main__":
    main()
