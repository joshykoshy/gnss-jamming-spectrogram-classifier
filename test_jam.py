import numpy as np, subprocess, sys, glob
from jam import *
import run_eval

def test_shapes_and_jammer_power():
    rng = np.random.default_rng(0)
    for c in CLASSES:
        x = make_iq(c, 20, rng); assert x.shape == (N,) and features(x).shape == (7,)
    assert np.mean(abs(make_iq("cw", 30, rng)) ** 2) > 10 * np.mean(abs(make_iq("clean", 0, rng)) ** 2)

def test_eval_and_cli():
    overall, pfa, pd_by = run_eval.main(ntrain=150, ntest=20, npd=40)
    assert overall >= 0.9
    assert 0.003 < pfa < 0.02
    assert all(v[-1] > 0.95 for v in pd_by.values())
    for c in CLASSES:
        out = subprocess.run([sys.executable, "classify.py", f"samples/{c}.npy"], capture_output=True, text=True).stdout
        assert out.strip().endswith(c), out
