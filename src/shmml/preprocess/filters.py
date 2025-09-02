import numpy as np
from scipy.signal import detrend


def clean_signal(x: np.ndarray) -> np.ndarray:
    return detrend(x)
