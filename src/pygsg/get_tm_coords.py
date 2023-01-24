import numpy as np
from functools import reduce
from .check_param import check_param


def get_tm_coords(o, p):
    if check_param(o, 'full_tilesize'):
        tilesize = o.full_tilesize
    else:
        tilesize = o.tilesize

    tomo_size = o.tomo_size

    starts = [0, 0, 0]
    for i in range(3):
        if check_param(p, 'tomo_mask_name'):
            starts[i] = np.ceil(np.linspace(o.bounds[0, i], o.bounds[2, i], o.grid[i] + 1))
        else:
            starts[i] = np.ceil(np.linspace(1, o.tomo_size[i], o.grid[i] + 1))

    ends = [0, 0, 0]
    for i in range(3):
        ends[i] = starts[i][:-1] + np.diff(starts[i]) - 1
        ends[i][-1] += 1

    sx, sy, sz = np.mgrid[starts[0][:-1], starts[1][:-1], starts[2][:-1]]
    ex, ey, ez = np.mgrid[ends[0], ends[1], ends[2]]

    bs = reduce(lambda prev, value: np.append(prev, value, axis=1), [sx, sy, sz])
    be = reduce(lambda prev, value: np.append(prev, value, axis=1), [ex, ey, ez])
    n_tiles = be.ndim

    for i in range(3):
        temp_idx = be[:, i] > tomo_size[i]
        be[temp_idx, i] = tomo_size[i]

    t_size = be - bs + 1

    es = bs - np.full((n_tiles, 3), o.padsize // 2)
    ee = es + np.full((n_tiles, 1), tilesize - 1)

    ts = np.ones((n_tiles, 3))
    te = np.full((n_tiles, 1), tilesize)

    d_start = 1 - es
    d_start_idx = d_start > 0
    ts[d_start_idx] = ts[d_start_idx] + d_start[d_start_idx]
    es[d_start_idx] = 1

    end_array = np.full((n_tiles, 1), tomo_size)
    d_end = end_array - ee
    d_end_idx = d_end < 0
    ee[d_end_idx] = end_array[d_end_idx]
    te[d_end_idx] = te[d_end_idx] + np.double(d_end[d_end_idx])

    cs = np.full((n_tiles, 3), o.padsize // 2 + 1)
    ce = cs + t_size - 1

    o.c = {
        'bs': bs,
        'be': be,
        'es': es,
        'ee': ee,
        'ts': ts,
        'te': te,
        'cs': cs,
        'ce': ce
    }
    o.n_tiles = n_tiles
    return o
