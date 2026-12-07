def final_grade(scores, weights):
    # scores: one per piece of work, e.g. [80, 90, 70]
    # weights: how much each one counts, e.g. [20, 30, 50]
    # return one final grade
    import numpy as np
    sum_weights = np.sum(weights)

    average_grade = np.sum(np.dot(scores, weights)) / sum_weights

    return average_grade