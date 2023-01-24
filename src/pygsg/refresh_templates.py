import numpy as np
import scipy
from .check_param import check_param
from .read_vol import read_vol
from .symmetrize_volume import symmetrize_volume


def refresh_templates(p, o, s):
    try:
        o.ang = np.genfromtxt(f'{p.rootdir}{o.inputdir}{p.anglist_name}')
    except Exception:
        raise IOError('ACHTUNG!!! Error reading angle list!!!')

    o.n_ang = o.ang[0].shape[1]

    tmpl_name = f'{o.inputdir}/{p.tmpl_name}'
    o.tmpl = read_vol(s, p.rootdir, tmpl_name)
    o.tmpl = symmetrize_volume(o.tmpl, p.symmetry)

    if check_param(p, 'apply_laplacian'):
        o.tmpl = scipy.ndimage.laplace(o.tmpl)

    mask_name = f'{o.inputdir}/{p.mask_name}'
    o.mask = read_vol(s, p.rootdir, mask_name)
    o.tmpl_size = o.tmpl.shape

    if np.any(o.tmpl.shape != o.tmpl_size):
        raise ValueError(f'ACHTUNG!!! Boxsize mismatch for {p.tmpl_name}!!! Booxsize set to: {o.tmpl_size}!!!')
    elif np.any(o.mask.shape!= o.tmpl_size):
        raise ValueError(f'ACHTUNG!!! Boxsize mismatch for {p.mask_name}!!! Booxsize set to: {o.tmpl_size}!!!')

    return o
