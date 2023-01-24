import numpy as np
import scipy


from .check_param import check_param

def prepare_tiles_tm(p, f, v):

    if check_param(p, 'apply_laplacian'):
        v.tile = scipy.ndimage.laplace(v.tile)

    v.ft_tile = np.fft.fftn(v.tile)
    v.ft_tile = v.ft_tile * f.tile_filt
    v.ft_tile[1, 1, 1] = 0

    v.conjTile = np.conj(v.ft_tile)
    filt_tile = np.real(np.fft.ifftn(v.ft_tile))
    v.conjTile2 = np.conj(np.fft.fftn(filt_tile ** 2))

    return v