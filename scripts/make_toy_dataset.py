from pathlib import Path

import numpy as np


def main() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    sr = 2048
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    for i in range(80):
        f = rng.uniform(5, 15)
        clean = np.sin(2 * np.pi * f * np.arange(n) / sr)
        noise = rng.normal(0, 0.02, n)
        if rng.random() < 0.5:
            sig, lab = clean + noise, 0
        else:
            sig, lab = clean + noise + rng.normal(0, 0.08, n), 1
        np.savez(
            f"data/raw/rec_{i:03d}.npz",
            signal=sig.astype(np.float32),
            label=lab,
        )


if __name__ == "__main__":
    main()
