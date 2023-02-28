import numpy as np

def crop_image(img, crop_size, center=None):
    dims = img.shape
    if center is None:
        center = np.floor(dims / 2 + 1)

    if np.size(crop_size) == 1:
        crop_size = np.full((1, 2), crop_size)
    elif np.size(crop_size) != 2:
        raise ValueError('ACHTUNG!!! Invalid number of inputs for "crop_size"')

    if np.size(center) == 1:
        center = np.full((1, 2), center)
    elif np.size(center) != 2:
        raise ValueError('ACHTUNG!!! Invalid number of inputs for "center"')

    s = center - np.floor(crop_size / 2)
    e = s + crop_size - 1

    return img[s[0]:e[0], s[1]:e[1]]
