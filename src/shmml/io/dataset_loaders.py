from pathlib import Path
from typing import Tuple

import numpy as np


def load_npz_folder(folder: Path) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for f in sorted(Path(folder).glob("*.npz")):
        d = np.load(f)
        X.append(d["signal"])
        y.append(int(d["label"]))
    return np.array(X, dtype=object), np.array(y)
