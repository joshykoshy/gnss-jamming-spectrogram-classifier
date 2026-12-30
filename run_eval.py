"""Train RF, write confusion matrix + Pd curve + sample files."""
import numpy as np, joblib, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from jam import *

def held_out(rf, seed=1, n=100, js_levels=(10, 20, 30, 40)):
    """Recall on jammer settings the classifier never trained on, beside new samples of the seen ones."""
    out = {}
    for s in SETTINGS:
        rng = np.random.default_rng(seed + 100)       # own generator, so the results above do not move
        for c in ("chirp", "pulse"):                  # the other classes have no sweep, period or duty cycle
            y = [c] * n * len(js_levels)
            p = rf.predict(batch(y, np.repeat(js_levels, n), rng, s))
            out[s, c] = np.mean(p == c)
            wrong = {str(k): int(v) for k, v in zip(*np.unique(p[p != c], return_counts=True))}
            print(f"held-out {s:6s} {c:5s} recall {out[s, c]:.3f}  mistaken for {wrong or 'nothing'}")
    return out

def main(seed=1, ntrain=400, ntest=40, npd=100):
    rng = np.random.default_rng(seed)
    JS = list(range(0, 41, 5))
    ytr = np.repeat(CLASSES, ntrain); jtr = rng.uniform(0, 40, len(ytr))
    rf = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(batch(ytr, jtr, rng), ytr)
    os.makedirs("out", exist_ok=True); os.makedirs("samples", exist_ok=True)
    joblib.dump(rf, "out/model.joblib")

    # accuracy vs J/S (clean has no J/S; it is included at every level)
    acc = []; yt_all = []; yp_all = []
    for js in JS:
        y = np.repeat(CLASSES, ntest); p = rf.predict(batch(y, [js] * len(y), rng))
        acc.append(np.mean(p == y))
        if js >= 10: yt_all += list(y); yp_all += list(p)
    overall = np.mean(np.array(yt_all) == np.array(yp_all))
    print(f"overall accuracy at J/S>=10 dB: {overall:.3f}")
    print("accuracy by J/S:", dict(zip(JS, np.round(acc, 3))))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay(confusion_matrix(yt_all, yp_all, labels=CLASSES), display_labels=CLASSES).plot(ax=ax[0], colorbar=False)
    ax[0].set_title(f"Confusion, J/S >= 10 dB (acc {overall:.1%})")
    ax[1].plot(JS, acc, "o-"); ax[1].set_xlabel("J/S (dB)"); ax[1].set_ylabel("accuracy"); ax[1].grid(alpha=.3)
    ax[1].set_title("Classifier accuracy vs J/S")
    plt.tight_layout(); plt.savefig("out/confusion_accuracy.png", dpi=120); plt.close()

    # detector
    JSPD = list(range(-30, 41, 5))  # extended below 0 dB to show the detection knee
    det = Detector(0.01, rng=np.random.default_rng(seed + 1))
    pfa = det(batch(["clean"] * 2000, [0] * 2000, rng)).mean()
    print(f"measured Pfa on fresh clean data: {pfa:.4f}")
    plt.figure(figsize=(5, 4)); pd_by = {}
    for c in CLASSES[1:]:
        pd_by[c] = [det(batch([c] * npd, [js] * npd, rng)).mean() for js in JSPD]
        plt.plot(JSPD, pd_by[c], "o-", label=c); print("Pd", c, np.round(pd_by[c], 2))
    plt.axhline(pfa, color="gray", ls=":", label=f"Pfa={pfa:.3f}")
    plt.xlabel("J/S (dB)"); plt.ylabel("Pd"); plt.title("Pd vs J/S at Pfa = 1%"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig("out/pd_vs_js.png", dpi=120); plt.close()

    for c in CLASSES:   # saved samples at J/S = 20 dB
        np.save(f"samples/{c}.npy", make_iq(c, 20, rng).astype(np.complex64))
    return overall, pfa, pd_by, held_out(rf, seed)

if __name__ == "__main__":
    main()
