"""Numba implementation of the reference PS search."""

import numpy as np
from numba import njit


@njit
def get_max_idxs(
    arr: np.ndarray, row_looks: int, col_looks: int
) -> tuple[np.ndarray, np.ndarray]:
    window_height, window_width = row_looks, col_looks
    height, width = arr.shape

    # Calculate the number of windows
    new_height = height // window_height
    new_width = width // window_width

    row_indices = []
    col_indices = []

    for i in range(new_height):
        for j in range(new_width):
            window = arr[
                i * window_height : (i + 1) * window_height,
                j * window_width : (j + 1) * window_width,
            ]

            max_value = -np.inf
            max_row, max_col = -1, -1

            for row in range(window_height):
                for col in range(window_width):
                    value = window[row, col]
                    if not np.isnan(value) and value > max_value:
                        max_value = value
                        max_row = row
                        max_col = col

            # If max_row and max_col are still -1, it means the window was all NaNs
            if max_row != -1 and max_col != -1:
                row_indices.append(i * window_height + max_row)
                col_indices.append(j * window_width + max_col)

    return np.array(row_indices), np.array(col_indices)
