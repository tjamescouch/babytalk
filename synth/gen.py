"""Stage 1 of the silicon path: the prediction head -- Wo times the
normalised hidden state, 65 logits and the character they pick -- compiled
by sel2rtl from synth/head.sel. No Verilog is written here.

Needs a sel2rtl checkout:

    SEL2RTL=~/dev/sel2rtl python synth/gen.py       # after export.py

Writes synth/out/talk_head.v, talk_head_tb.v and talk_head_ints.json, the
integer logits of sel2rtl's reference run on the 8 probes. The testbench
demands them bit for bit; verify.py reads them.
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

from sel2rtl import formal  # noqa: E402
from sel2rtl import slice as sl  # noqa: E402

V = 65                  # outputs y__0..y__64 are the logits, y__65 the pick


def main():
    W = np.load(OUT / "talk_weights.npz")
    ref = json.loads((OUT / "talk_ref.json").read_text())
    sc = json.loads((HERE / "head.json").read_text())
    frac = sc["format"]["fraction"]
    assert frac == ref["frac"], (frac, ref["frac"])
    sc["constants"] = {"Wo": np.asarray(W["Wo"]).tolist()}
    probes = np.asarray(ref["head_in"], dtype=np.float64) / (1 << frac)

    rep = sl.build(HERE / "head.sel", sc, OUT, {"x": probes.tolist()})
    print(f"compiled: {len(probes)} probes, max error vs SEL "
          f"{rep['max_error_vs_sel']:.2g} (bound {rep['error_bound']})")

    # The head input is a layernormed vector: each |x[i]| <= sqrt(64) = 8.
    # Over that box a logit reaches 264 (row 36) and top compares logits
    # that differ by up to 357: 20 bits hold 256, so the word is 22 bits,
    # where every wire's interval fits and the proof needs no solver.
    r = formal.prove(HERE / "head.sel", sc, sc["constants"])
    assert r["status"] == "proved", r
    print(f"no-overflow proof: no value leaves the {sc['format']['width']}-bit "
          f"word for any |x[i]| <= 8 (headroom: {r['headroom_bits']} bit)")

    d = sl.read_design((HERE / "head.sel").read_text(), sc)
    ints = sl.reference_run(d, {sl._elem("x", j): probes[:, j].tolist() for j in range(64)})
    logits = np.array([ints[f"y__{k}"] for k in range(V)]).T
    picks = np.array(ints[f"y__{V}"]) >> frac
    # the chip's pick must be the model's next character on every probe
    for i in range(len(probes)):
        assert picks[i] == logits[i].argmax() == ref["argmax"][i], (i, picks[i], ref["argmax"][i])
        gap = np.max(np.abs(logits[i] / (1 << frac) - np.asarray(ref["logits"][i])))
        assert gap < sc["float_check"]["max_error"], gap
    print(f"{len(probes)} probes: the integer head picks the float model's next "
          f"character, every logit within {sc['float_check']['max_error']} of it")
    (OUT / "talk_head_ints.json").write_text(json.dumps(
        {"frac": frac, "logits": logits.tolist(), "pred": picks.tolist()}))
    print(f"wrote {OUT / 'talk_head.v'}, talk_head_tb.v and talk_head_ints.json")


if __name__ == "__main__":
    main()
