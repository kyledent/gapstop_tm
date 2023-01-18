import numpy as np
from .check_param import check_param
from .round_to_even import round_to_even
from utils import factorize


def determine_tile_size(p, o, s):
    if check_param(p, 'tomo_mask_name'):
        tomo_size = round_to_even(o.bounds[3, :])
    else:
        tomo_size = o.tomo_size

    f = factorize(o.n_cores)
    n_f = len(f)

    if n_f % 3:
        f = np.concatenate((f, [1] * ((-n_f) % 3)))

    grid = np.prod(np.reshape(f, (3, -1)), axis=0)
    sort_grid = np.sort(grid)
    sort_rows = np.column_stack((range(3), tomo_size))
    sort_idx = sort_rows[:, 1].argsort()
    sort_tomo_size = sort_rows[sort_idx]
    sort_patchsize = np.ceil(sort_tomo_size[:, 1]/sort_grid - 1)
    patchsize = np.transpose(sort_patchsize[sort_tomo_size[sort_idx, 0]])

    o.grid = sort_grid[sort_tomo_size[sort_idx, 0]]

    o.patchsize = round_to_even(patchsize)

    if s.scoring_fcn == 'flcf':
        o.padsize = o.tmpl_size
    elif s.scoring_fcn == 'scf':
        o.padsize = o.tmpl_size * 2
    else:
        raise(ValueError("ACHTUNG!!! Invalid scoring function!!!"))

    o.tilesize = o.patchsize + o.tmpl_size
    return o
