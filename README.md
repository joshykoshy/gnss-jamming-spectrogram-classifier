# GNSS jamming classifier from raw IQ

Detects and classifies GNSS-band jammers (chirp, pulse, CW, wideband noise) from synthetic L1 C/A baseband IQ, using spectrogram/PSD features, a random forest, and a CFAR-style energy + kurtosis detector. Pure NumPy/SciPy/scikit-learn.

**Complexity:** complex — a signal generator, hand-designed spectral features, a Monte-Carlo-calibrated CFAR detector and an ML classifier, evaluated against J/S with tests and a CLI.

![Confusion matrix and accuracy vs J/S](out/confusion_accuracy.png)
![Pd vs J/S at 1% Pfa](out/pd_vs_js.png)

| Result (seed 1) | Value |
|---|---|
| Classifier accuracy, J/S >= 10 dB (5 classes) | 100% (92% at 0 dB, 100% from 5 dB) |
| Detector false-alarm rate (target 1%) | 0.9% on fresh noise-only data |
| Detector Pd, all four jammers | ~0.93-0.96 at -25 dB J/S, 1.0 from -20 dB |

## How it works
- `jam.py`: IQ generator (4 Msps, 16384 samples) for clean/chirp/pulse/CW/wideband at a chosen J/S; 7 features (power, spectral flatness, amplitude kurtosis, occupied bandwidth, peak/median, instantaneous-frequency slope and spread); `Detector` with energy and kurtosis thresholds set by Monte Carlo on noise-only data.
- `run_eval.py`: trains the forest, prints results, writes `out/*.png` and `samples/*.npy`.
- `classify.py`: CLI that labels IQ files.

## Run
```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Linux/macOS: .venv/bin/pip
.venv/Scripts/python run_eval.py                  # ~2 min; writes out/ and samples/
.venv/Scripts/python classify.py samples/chirp.npy samples/cw.npy
.venv/Scripts/python -m pytest                    # runs a reduced eval plus the CLI on all classes
```
`classify.py` needs `out/model.joblib`, which `run_eval.py` creates.

## Limits
- Synthetic data only. J/S is referenced to a nominal signal 10 dB below the unit noise floor (real C/A is about 20 dB below), so J/S is a relative scale, not a calibrated one.
- The 100% figures reflect clean synthetic jammers and a 4 ms record. Real captures (impairments, ADC clipping, multiple jammers) will be harder.
- Jammer parameters (sweep period, duty cycle) come from the same ranges in training and test.

## Next steps
Test on real captures, add multi-jammer and spoofer-plus-jammer classes, estimate J/S and output a graded trust score.

License: MIT
