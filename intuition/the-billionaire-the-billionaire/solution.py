def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    import numpy as np

    salaries_sort = np.sort(salaries)

    return np.median(salaries_sort)

    
