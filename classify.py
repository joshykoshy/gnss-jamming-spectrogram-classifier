"""Usage: python classify.py file.npy [...]   (complex IQ, 4 Msps)"""
import sys, numpy as np, joblib
from jam import features
rf = joblib.load("out/model.joblib")
for f in sys.argv[1:]:
    x = np.load(f)[:16384].astype(complex)
    print(f"{f}: {rf.predict([features(x)])[0]}")
