import numpy as np

def random_split(data: np.ndarray, train_frac: float, validation_frac: float, seed: int = 123) -> list:
    """
    Randomly split a dataset into train, validation, and test subsets.
    """
    # Your code here
    rng = np.random.default_rng(seed)
    n = data.shape[0]
    indices = rng.permutation(n)

    train_end = int(n * train_frac)
    val_end = train_end + int(n * validation_frac)

    train_set = data[indices[:train_end]]
    val_set = data[indices[train_end:val_end]]
    test_set = data[indices[val_end:]]

    return [train_set, val_set, test_set]