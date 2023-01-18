import numpy as np
import mrcfile as mrc


def tm_check_mask(o, p):
    print('Tomogram mask detected...')

    idx_name = f'tomo{str(p.tomo_num)}_bounds.csv'

    mask = mrc.read(p.tomo_mask_name)

    def squeeze(_mask, axis_a, axis_b):
        return np.squeeze(np.sum(np.sum(_mask, axis_a), axis_b))

    proj = [
        squeeze(mask, 2, 3),
        squeeze(mask, 1, 3),
        squeeze(mask, 2, 1)
    ]

    o.bounds = np.zeros((3, 3))
    for i in range(3):
        indices = np.argwhere(proj[i] > 0)
        o.bounds[0, i] = indices[0]
        o.bounds[1, i] = indices[-1]
        o.bounds[2, i] = o.bounds[1, i] - o.bounds[0, i] + 1

    np.savetext(f'{p.rootdir}/{o.tempdir}/{idx_name}', o.bounds)
    print('Boundaries of tomogram mask determined!!!')
    return o

