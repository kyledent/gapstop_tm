import numpy as np
import mrcfile as mrc
from .check_param import check_param
from .read_vol import read_vol
from .write_vol import write_vol


def stopgap_final_tm(p, o, s):
    print(f'Finalizing template matching for tomo: {p.tomo_num}...')

    s_map = np.zeros(o.tomo_size, 'single')
    o_map = np.zeros(o.tomo_size, 'int16')
    if check_param(p, 'noise_corr'):
        n_map = np.zeros(o.tomo_size, 'single')

    print('Compiling final maps...')

    for i in range(o.n_cors):
        s_name = f'{o.tempdir}{p.smap_name}_{p.tomo_num}_{i}{s.vol_ext}'
        o_name = f'{o.tempdir}{p.omap_name}_{p.tomo_num}_{i}{s.vol_ext}'

        s_map[
            o.c['bs'][i, 0]:o.c['be'][i, 0],
            o.c['bs'][i, 1]:o.c['be'][i, 1],
            o.c['bs'][i, 2]:o.c['be'][i, 2]] = read_vol(s, p.rootdir, s_name)
        o_map[
            o.c['bs'][i, 0]:o.c['be'][i, 0],
            o.c['bs'][i, 1]:o.c['be'][i, 1],
            o.c['bs'][i, 2]:o.c['be'][i, 2]] = read_vol(s, p.rootdir, o_name)

        if p.noise_corr:
            n_name = f'{o.tempdir}noise_{p.smap_name}_{p.tomo_num}_{i}{s.vol_ext}'
            n_map[
                o.c['bs'][i, 0]:o.c['be'][i, 0],
                o.c['bs'][i, 1]:o.c['be'][i, 1],
                o.c['bs'][i, 2]:o.c['be'][i, 2]] = read_vol(s, p.rootdir, n_name)

    if p.noise_corr:
        rs_map = s_map
        s_map = (s_map - n_map) / (1 - n_map)
        s_map *= (s_map > 0)

    if check_param(p, 'tomo_mask_name'):
        tomo_mask = mrc.read(p.tomo_mask_name)

        s_map *= float(tomo_mask)
        o_map *= int(tomo_mask)

    print('Writing final maps...')

    s_name = f'{o.outputdir}{p.smap_name}_{p.tomo_num}{s.vol_ext}'
    o_name = f'{o.outputdir}{p.omap_name}_{p.tomo_num}{s.vol_ext}'

    write_vol(o, s, p.rootdir, s_name, s_map)
    write_vol(o, s, p.rootdir, o_name, o_map)

    if s.write_raw:
        if p.noise_corr:
            n_name = f'{o.outputdir}noise_{p.smap_name}_{p.tomo_num}{s.vol_ext}'
            write_vol(o, s, p.rootdir, n_name, n_map)
            rs_name = f'{o.outputdir}raw_{p.smap_name}_{p.tomo_num}{s.vol_ext}'
            write_vol(o, s, p.rootdir, rs_name, rs_map)

    print('Template matching for tomo', p.tomo_num, 'complete!!!!!!!')
