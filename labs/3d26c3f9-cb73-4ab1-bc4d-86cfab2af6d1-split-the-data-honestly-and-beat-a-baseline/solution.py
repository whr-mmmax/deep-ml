import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    """Split rows into train/val/test folds, fit something on the training fold, predict the test fold.

    Returns
    -------
    test_predictions : np.ndarray, shape (len(test_idx),)
    train_idx, val_idx, test_idx : 1-D integer arrays forming a partition of range(len(y))
    """
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]

    #data preparing
    indices = rng.permutation(n_samples)
    train_end = int(n_samples * train_frac)
    val_end = train_end + int(n_samples * val_frac)

    ## get indexs
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    ## get data-subset
    X_train = X[train_idx, :]
    X_val = X[val_idx, :]
    X_test = X[test_idx, :]
    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    #train 
    bias = np.ones((len(train_idx), 1))
    X_bias = np.hstack([X_train, bias])
    X2 = X_bias.T @ X_bias
    Equel = X_bias.T @ y_train 
    theta = np.linalg.pinv(X2) @ Equel

    #prediction
    X_test_bias = np.hstack([X_test, np.ones((len(test_idx), 1))])
    test_predictions = X_test_bias @ theta

    return test_predictions, train_idx, val_idx, test_idx

