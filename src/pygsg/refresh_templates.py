import numpy as np
import scipy
from .check_param import check_param
from .read_vol import read_vol
from .symmetrize_volume import symmetrize_volume


def refresh_templates(p, o, s):
    # TODO: [0] to just an object
    o.ang = [None]

    try:
        o.ang[0] = np.genfromtxt(f'{p.rootdir}{o.inputdir}{p.anglist_name}')
    except Exception:
        raise IOError('ACHTUNG!!! Error reading angle list!!!')

    o.n_ang = o.ang[0].shape[1]

    o.tmpl = [None]
    o.mask = [None]
    tmpl_name = f'{o.inputdir}/{p.tmpl_name}'
    o.tmpl[0] = read_vol(s, p.rootdir, tmpl_name)
    o.tmpl[0] = symmetrize_volume(o.tmpl[0], p.symmetry)

    if check_param(p, 'apply_laplacian'):
        # TODO: Need to correct
        o.tmpl[0] = scipy.ndimage.filters.laplace(o.tmpl[0])

    o.tmpl_size = o.tmpl[0][0].ndim

    if np.any(o.tmpl[0][0].ndim != o.tmpl_size):
        raise ValueError(f'ACHTUNG!!! Boxsize mismatch for {p.tmpl_name}!!! Booxsize set to: {o.tmpl_size}!!!')
    elif np.any(o.mask[0][0].ndim != o.tmpl_size):
        raise ValueError(f'ACHTUNG!!! Boxsize mismatch for {p.mask_name}!!! Booxsize set to: {o.tmpl_size}!!!')

    return o
