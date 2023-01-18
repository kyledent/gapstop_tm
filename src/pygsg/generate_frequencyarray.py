import numpy as np


def generate_frequencyarray(image, pixelsize):
    dimx, dimy, dimz = image.shape

    x, y, z = np.mgrid[
              -dimx // 2:-dimx // 2 + dimx - 1,
              -dimy // 2:-dimy // 2 + dimy - 1,
              -dimz // 2:-dimz // 2 + dimz - 1]

    rx = x / (dimx * pixelsize)
    ry = y / (dimy * pixelsize)
    rz = z / (dimz * pixelsize)

    return np.sqrt(rx ** 2 + ry ** 2 + rz ** 2)
