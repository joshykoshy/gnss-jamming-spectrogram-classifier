"""Synthetic GNSS-band IQ jammers, features, and a CFAR-style detector."""
import numpy as np
from scipy import signal, stats

FS = 4e6          # complex baseband sample rate (Hz), ~L1 C/A main lobe
N = 16384         # samples per snapshot (~4 ms)
CLASSES = ["clean", "chirp", "pulse", "cw", "wideband"]
# J/S is referenced to a nominal signal level 10 dB below the unit noise floor
# (real C/A is ~20 dB below; this keeps the 0-40 dB sweep in a testable range).
S_DB = -10.0
# (sweep period s, pulse period samples, duty cycle). "seen" is what training draws from; the others never appear in training.
SETTINGS = {
    "seen": ((0.3e-3, 1.5e-3), (400, 1600), (0.1, 0.3)),
    "faster": ((0.05e-3, 0.3e-3), (100, 400), (0.02, 0.1)),   # faster sweep; shorter, sparser pulses
    "slower": ((1.5e-3, 6e-3), (1600, 6000), (0.3, 0.7)),     # slower sweep; longer, denser pulses
}


def _noise(rng, n=N):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def make_iq(cls, js_db, rng, settings="seen"):
    """Unit-variance complex noise floor plus a jammer of `cls` at J/S `js_db`."""
    sweep, period, duties = SETTINGS[settings]
    x = _noise(rng)
    if cls == "clean":
        return x
    t = np.arange(N) / FS
    p = 10 ** ((js_db + S_DB) / 10)                    # jammer average power
    if cls == "chirp":                                 # sawtooth sweep across +-1.5 MHz
        T = rng.uniform(*sweep)
        f = -1.5e6 + 3e6 * ((t / T + rng.random()) % 1)
        j = np.exp(2j * np.pi * np.cumsum(f) / FS)
    elif cls == "pulse":                               # bursts of wideband noise
        per = rng.integers(*period); duty = rng.uniform(*duties)
        gate = ((np.arange(N) + rng.integers(per)) % per) < duty * per
        j = _noise(rng) * gate
    elif cls == "cw":                                  # single tone
        j = np.exp(2j * np.pi * (rng.uniform(-1.8e6, 1.8e6) * t + rng.random()))
    elif cls == "wideband":
        j = _noise(rng)
    else:
        raise ValueError(cls)
    return x + j * np.sqrt(p / np.mean(np.abs(j) ** 2))


def features(x):
    """Return [power_dB, flatness, kurtosis, occupied_bw, peak/median, if_slope, if_std]."""
    f, pxx = signal.welch(x, FS, nperseg=512, return_onesided=False)
    pxx = np.fft.fftshift(pxx); pxx /= np.median(pxx)
    flat = np.exp(np.mean(np.log(pxx))) / np.mean(pxx)
    occ = np.mean(pxx > 3 * np.mean(pxx[pxx < np.percentile(pxx, 50)]))
    a = np.abs(x)
    _, _, S = signal.spectrogram(x, FS, nperseg=256, noverlap=128, return_onesided=False)
    S = np.fft.fftshift(S, axes=0)
    track = np.argmax(S, axis=0) * (FS / 256) / 1e6     # peak frequency per frame, MHz
    d = np.diff(track)
    return np.array([10 * np.log10(np.mean(a ** 2)), flat, stats.kurtosis(a),
                     occ, pxx.max(), np.median(np.abs(d)), np.std(d)])


def batch(cls_list, js_list, rng, settings="seen"):
    X = np.array([features(make_iq(c, j, rng, settings)) for c, j in zip(cls_list, js_list)])
    return X


class Detector:
    """Energy + kurtosis, thresholds set by Monte-Carlo on clean noise (CFAR-style)."""
    def __init__(self, pfa=0.01, ncal=2000, rng=None):
        rng = rng or np.random.default_rng(0)
        F = batch(["clean"] * ncal, [0] * ncal, rng)
        self.k0 = np.median(F[:, 2])
        q = 1 - pfa / 2                                  # union of two tests <= pfa
        self.te = np.quantile(F[:, 0], q)
        self.tk = np.quantile(np.abs(F[:, 2] - self.k0), q)

    def __call__(self, F):
        F = np.atleast_2d(F)
        return (F[:, 0] > self.te) | (np.abs(F[:, 2] - self.k0) > self.tk)
