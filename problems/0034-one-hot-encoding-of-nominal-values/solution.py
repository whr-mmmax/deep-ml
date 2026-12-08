import numpy as np

def to_categorical(x, n_col=None):
    # Your code here
    one_hot_encode = np.zeros((x.shape[0], max(x) + 1 if n_col is None else n_col))

    one_hot_encode[np.arange(x.shape[0]), x] = 1.0

    return one_hot_encode
