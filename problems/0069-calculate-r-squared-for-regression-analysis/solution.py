
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    y_mean = np.mean(y_true)
    error = y_true - y_pred 
    lz_mse = np.sum((y_true - y_mean) ** 2)
    pred_mse = np.sum(error ** 2)

    return 1 - pred_mse / lz_mse
