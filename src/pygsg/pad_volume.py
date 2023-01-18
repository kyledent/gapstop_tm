import numpy as np

def pad_volume(volume, new_size):

    if new_size.size == 1:
        padsize = np.ones((1, 3)) * new_size
    elif new_size.size == 3:
        padsize = new_size
    else:
        raise ValueError('ACHTUNG!!! new_size must be either 1 or 3 elements!!!')

    padvol = np.zeros(padsize, like=volume)

    volsize = volume.size

    x_start = np.ceil((padsize[0] - volsize[0]) / 2) + 1
    y_start = np.ceil((padsize[1] - volsize[1]) / 2) + 1
    z_start = np.ceil((padsize[2] - volsize[2]) / 2) + 1

    x_end = x_start + volsize[0] - 1
    y_end = y_start + volsize[1] - 1
    z_end = z_start + volsize[2] - 1

    padvol[x_start:x_end, y_start:y_end, z_start:z_end] = volume

    return padvol