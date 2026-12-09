def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    import numpy as np 

    lz_mse = np.sum((np.array(actual) - np.mean(actual)) ** 2)
    pred_mse = np.sum((np.array(actual) - np.array(predicted)) ** 2)

    gass_score = 1 - pred_mse / lz_mse
    
    return gass_score
