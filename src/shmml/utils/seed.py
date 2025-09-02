import random

from numpy.random import seed as np_seed


def set_seed(s: int):
    random.seed(s)
    np_seed(s)
