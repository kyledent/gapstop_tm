import numpy as np

from .read_tm_tiles import read_tm_tiles
from .prepare_tiles_tm import prepare_tiles_tm
from .rotate_vol import rotate_vol
from .pad_volume import pad_volume
from .normalize_under_mask import normalize_under_mask
from .autocorreclation import autocorreclation
from .calculate_flcf import calculate_flcf
from .write_vol import write_vol

def stopgap_parallel_tm(p,o,s,f):
    print(f'{s.nn} Initializing volumes for template matching...')
    v = dict()

    print(f'{s.nn} Reading tile')
    v.tile = read_tm_tiles(p, o, 'tomo')

    c_size = o.c.ce[o.procnum, :] - o.c.cs[o.procnum, :] + 1

    v.s_map = np.ones(c_size, 'single') * -2
    v.o_map = np.zeros(c_size, 'int16')

    if o.noise_corr:
        v.n_map = np.ones(c_size, 'single') * -2

    print(f'{s.nn} Preparing tiles...')
    v = prepare_tiles_tm(p, f, v)

    print(f'{s.nn} Performing parallel template matching on tomogram {p.tomo_num}...')
    tot_ang = np.sum(o.n_ang)

    for j in range(o.n_ang[0]):
        euler = o.n_ang[0][:, j]

        rot_tmpl = rotate_vol(o.tmpl[0], euler, [], 'linear')
        rot_mask = rotate_vol(o.mask[0], euler, [], 'linear')
        rot_mask[rot_mask < np.exp(-2)] = 0

        rot_tmpl = np.real(np.fft.ifftn(np.fft.fftn(rot_tmpl) * f.tmpl_filt))

        rTmpl = pad_volume(rot_tmpl, o.tilesize)
        rMask = pad_volume(rot_mask, o.tilesize)

        rTmpl = normalize_under_mask(rTmpl, rMask)
        if np.any(s.scoring_fcn == 'scf'):
            acf = autocorreclation(rTmpl, rMask)
            acf = normalize_under_mask(acf, rMask)

        score_map = calculate_flcf(rTmpl,rMask,v.conjTile,v.conjTile2)

        if np.any(s.scoring_fcn == 'scf'):
            conjScore = np.conj(np.fft.fftn(score_map))
            conjScore2 = np.conj(np.fft.fftn(score_map ** 2))
            score_map = calculate_flcf(acf, rMask, conjScore, conjScore2)

        crop_map = score_map[
            o.c.cs[o.procnum, 1]:o.c.ce[o.procnum, 1],
            o.c.cs[o.procnum, 2]:o.c.ce[o.procnum, 2],
            o.c.cs[o.procnum, 3]:o.c.ce[o.procnum, 3],
        ]

        top_idx = crop_map > v.s_map
        v.s_map[top_idx] = crop_map[top_idx]
        v.o_map[top_idx] = j

        if o.noise_corr:
            for k in range(o.noise_corr):
                rraTmpl = rotate_vol(o.pr_tmpl[0][k], euler, [], 'linear')
                rraTmpl = np.real(np.fft.ifftn(np.fft.fftn(rraTmpl) * f.tmpl_filt))
                raTmpl = pad_volume(rraTmpl, o.tilesize)

                raTmpl = normalize_under_mask(raTmpl, rMask)

                noise_map = calculate_flcf(raTmpl, rMask, v.conjTile, v.conjTile2)

                crop_noise_map = noise_map[
                    o.c.cs[o.procnum, 1]:o.c.ce[o.procnum, 1],
                    o.c.cs[o.procnum, 2]:o.c.ce[o.procnum, 2],
                    o.c.cs[o.procnum, 3]:o.c.ce[o.procnum, 3],
                ]

                top_idx = crop_noise_map > v.n_map
                v.n_map[top_idx] = crop_noise_map[top_idx]

        print(f'{s.nn} Matching complete!!! Writing outputs...')
        s_name = f'{s.tempdire}{p.smap_name}_{p.tomo_num}_{o.procnum}{s.vol_ext}'
        o_name = f'{s.tempdire}{p.pmap_name}_{p.tomo_num}_{o.procnum}{s.vol_ext}'

        write_vol(s, o, p.rootdir, s_name, v.s_map)
        write_vol(s, o, p.rootdir, o_name, v.o_map)

        if o.noise_corr:
            n_name = f'{s.tempdire}noise_{p.smap_name}_{p.tomo_num}_{o.procnum}{s.vol_ext}'
            write_vol(s, o, p.rootdir, n_name, v.n_map)



    # TODO: Implement stopgap_parallel_tm
    raise NotImplementedError
