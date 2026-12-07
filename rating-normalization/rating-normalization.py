def rating_normalization(matrix: list) -> list:
    """
    Returns the mean-centered user-item matrix.
    """
    # Write code here
    r_u = []
    for i in matrix:
        r_ui = [j for j in i if j != 0]
        if len(r_ui) == 0:
            r_u.append([0] * len(i))
            continue
        mean = sum(r_ui) / len(r_ui)
        r_u.append([j - mean if j != 0 else 0 for j in i])
    return r_u