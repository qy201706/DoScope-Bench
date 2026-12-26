"""Verify default and calibrated decisions for the paired CPU implementations."""

import numpy as np
import torch

from doscope.data import SEEDS, split
from doscope.metrics import apply_calibration, calibrate
from doscope.model import frozen
from doscope.native import Native

from .fitting import Study


def check_native():
    torch.set_num_threads(2)
    s = Study()
    net = frozen(SEEDS[0])
    ids = split("calibration")
    ref = s.probabilities(net, np.arange(len(s.y)))
    cal = calibrate([s.labels[i] for i in ids], ref[ids])
    decision = apply_calibration(ref, cal)[1]
    for mode in ("dense", "ewp"):
        native = Native(net, mode)
        rows = []
        for words, h in zip(s.words.numpy(), s.history.numpy()):
            active = words[(words != 0).any(1)]
            if not len(active):
                active = words[:1, :1]
            else:
                active = active[:, : 1 + np.nonzero(active)[1].max()]
            rows.append(native.probability(active, h, cal))
        p = np.asarray(rows)
        np.testing.assert_array_equal(p.argmax(1), ref.argmax(1))
        np.testing.assert_array_equal(apply_calibration(p, cal)[1], decision)
        np.testing.assert_allclose(p, ref, rtol=0, atol=1e-5)
