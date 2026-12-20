"""Stage 1's referee: simulate the compiled head with Icarus Verilog and
require, through two independent links, that the RTL's integer logits are
the head's own fixed-point arithmetic:

  1. Icarus: the RTL equals the integers its testbench demands (sel2rtl's
     reference run, saved by gen.py), bit for bit;
  2. numpy, knowing nothing of sel2rtl: those integers are Wo x in Q.11,
     each product rounded to nearest and then summed.

And the RTL's pick is the float model's next character on every probe.

    python synth/verify.py           # after gen.py
"""
import json
import pathlib
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"


def main():
    ref = json.loads((OUT / "talk_ref.json").read_text())
    ints = json.loads((OUT / "talk_head_ints.json").read_text())
    W = np.load(OUT / "talk_weights.npz")
    frac = ref["frac"]
    assert ints["frac"] == frac

    subprocess.run(["iverilog", "-o", str(OUT / "head.vvp"),
                    str(OUT / "talk_head.v"), str(OUT / "talk_head_tb.v")], check=True)
    sim = subprocess.run(["vvp", str(OUT / "head.vvp")], check=True,
                         capture_output=True, text=True).stdout
    n = len(ref["argmax"])
    assert f"RTL OK: {n} steps bit-exact" in sim, sim[-2000:]

    wq = np.rint(np.asarray(W["Wo"]) * (1 << frac)).astype(np.int64)
    xq = np.asarray(ref["head_in"], dtype=np.int64)
    want = ((xq[:, None, :] * wq[None] + (1 << (frac - 1))) >> frac).sum(-1)
    assert np.array_equal(np.asarray(ints["logits"]), want), "logits differ from numpy"
    assert ints["pred"] == want.argmax(1).tolist() == ref["argmax"], "picks differ"
    print(f"RTL == reference on all {n} probes, bit for bit (Icarus), and the "
          f"reference == numpy's Q.{frac} MAC; hardware pick == the float "
          f"model's next character on each")


if __name__ == "__main__":
    main()
