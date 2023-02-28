import numpy as np


def calculate_1d_crop_idx(full_size, crop_size):
    f_idx = np.zeros((1, full_size), dtype=bool)
    f_idx[1:crop_size] = True
    f_idx = np.roll(f_idx, -np.floor(crop_size / 2), axis=1)

    return f_idx