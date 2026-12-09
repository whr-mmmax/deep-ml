
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    n = y_true.size

    if y_true.size is 0 or y_pred.size is 0 or y_true.shape != y_pred.shape:
        raise ValueError 

    else:
        rmse_res = (np.sum((y_true - y_pred) ** 2) / n) ** 0.5

        return round(rmse_res,3)
