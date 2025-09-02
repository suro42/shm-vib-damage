import numpy as np
from scipy.signal import get_window, welch

STAT_FUNCS = {
    "rms": lambda x: float(np.sqrt(np.mean(x**2))),
    "kurtosis": lambda x: float(np.mean(((x - x.mean()) / (x.std() + 1e-8)) ** 4)),
    "skew": lambda x: float(np.mean(((x - x.mean()) / (x.std() + 1e-8)) ** 3)),
    "crest_factor": lambda x: float(np.max(np.abs(x)) / (np.sqrt(np.mean(x**2)) + 1e-8)),
}


def segment_signal(x, sr, seconds, overlap):
    n, L = len(x), int(seconds * sr)
    H = max(int(L * (1 - overlap)), 1)
    for start in range(0, max(n - L + 1, 1), H):
        yield x[start : start + L]


def band_powers(x, sr, bands, window="hann"):
    w = get_window(window, len(x), fftbins=True)
    f, Pxx = welch(x * w, fs=sr, nperseg=min(len(x), 2048))
    return [float(Pxx[(f >= lo) & (f < hi)].sum()) for lo, hi in bands]


def featurize_signal(x, cfg):
    feats = {name: STAT_FUNCS[name](x) for name in cfg["features"]["stats"]}
    bp = band_powers(
        x,
        sr=cfg["features"]["sample_rate"],
        bands=cfg["features"]["spectral_bands_hz"],
        window=cfg["features"]["window"],
    )
    feats.update({f"bp_{i}": v for i, v in enumerate(bp)})
    return feats
