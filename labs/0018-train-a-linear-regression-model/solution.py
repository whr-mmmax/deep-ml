import numpy as np

def train(X, y, W, b):
    """
    Train linear regression weights on standardized data.
    
    Args:
        X: numpy array of shape (n_samples, n_features) -- standardized features
        y: numpy array of shape (n_samples,) -- standardized targets
        W: numpy array of shape (n_features,) -- initial random weights
        b: float -- initial bias (0.0)
    
    Returns:
        W: numpy array of shape (n_features,) -- trained weights
        b: float -- trained bias
    """
    # TODO: implement your training strategy here
    # You can use ANY approach: gradient descent, normal equation,
    # momentum, adaptive learning rates, mini-batching, etc.
    
    #get gradient
    n_samples = X.shape[0]

    X_aug = np.hstack([X, np.ones((n_samples, 1))])
    theta = np.linalg.pinv(X_aug) @ y
    W = theta[:-1]
    b = theta[-1]

    return W, b
    
    
    
    
    
