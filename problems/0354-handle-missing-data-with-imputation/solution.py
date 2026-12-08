import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    """
    Impute missing values in a 2D array using the specified strategy.
    
    Args:
        data: 2D numpy array with missing values represented as np.nan
        strategy: Imputation strategy - 'mean', 'median', or 'mode'
        
    Returns:
        2D numpy array with missing values imputed
    """
    # Your code here
    match strategy:
        case 'mean':
            means = np.nanmean(data, axis = 0)
            data = np.where(np.isnan(data), means, data)
        
        case 'median':
            medians = np.nanmedian(data, axis = 0)
            data = np.where(np.isnan(data), medians, data)

        case 'mode':
            modes = []

            for col in data.T:
                clean_col = col[~np.isnan(col)]
                unique, counts = np.unique(clean_col, return_counts = True)

                modes.append(unique[np.argmax(counts)])

            data = np.where(np.isnan(data), modes, data)

            
    return data