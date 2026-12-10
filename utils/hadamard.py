import numpy as np


def hadamard_matrix(n):
    if n == 1:
        return np.array([[1]])
    else:
        h = hadamard_matrix(n // 2)
        return np.block([[h, h], [h, -h]])


def hadamard_row_order(side: int, ordering: str = "lowfreq") -> np.ndarray:
    """Order of the rows of H_{side^2} = H_side (x) H_side used when truncating to m patterns.

    natural : Sylvester order (truncation folds the image: do not use for compression).
    lowfreq : increasing 2D sequency (number of sign changes), i.e. coarse patterns first.
    """
    n = side * side
    if ordering == "natural":
        return np.arange(n)
    if ordering != "lowfreq":
        raise ValueError(f"Unknown ordering '{ordering}'")
    h = hadamard_matrix(side)
    seq = (np.diff(h, axis=1) != 0).sum(axis=1)  # sequency of each 1D Walsh function
    a, b = np.divmod(np.arange(n), side)  # row a*side + b  <->  kron(h_a, h_b)
    return np.lexsort((b, a, np.maximum(seq[a], seq[b]), seq[a] + seq[b]))
