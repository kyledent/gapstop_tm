import numpy as np
from math import floor, ceil
from .check_param import check_param
from .bandpass_filter_1d import bandpass_filter_1d
from .generate_frequencyarray import generate_frequencyarray


def generate_tm_bpf(p, o):
    if check_param(p, 'lp_sigma'):
        lp_sigma = p.lp_sigman
    else:
        lp_sigma = 2

    # TODO: question: maybe 'hp_sigma' instead of 'lp_sigma'?
    if check_param(p, 'hp_sigma'):
        hp_sigma = p.hp_sigma
    else:
        hp_sigma = 2

    o['tmpl_cen'] = floor(o['tmpl_size'] / 2) + 1
    o['tile_cen'] = floor(o['tilesize'] / 2) + 1

    print('Calculating bandpass filters...')

    radius = ceil(o['tmpl_size'] / 2)
    o['r_1d'] = np.arange(0, radius) / radius
    o['bpf_1d'] = bandpass_filter_1d(radius, p.lp_rad, lp_sigma, p.hp_rad, hp_sigma)

    # TODO: correct interpolate function
    o['r_tmpl'] = generate_frequencyarray(o['tmpl'][0], 0.5)
    tmpl_bpf = np.interp(o['r_1d'], o['bpf_1d'], o['r_tmpl'], 'pchip', 0)   # <- need to be corrected
    o['tmpl_bpf'] = np.fft.ifftshift(tmpl_bpf)

    o['r_tile'] = generate_frequencyarray(np.zeros(o['tilesize'], 0.5))
    tile_bpf = np.interp(o['r_1d'], o['bpf_1d'], o['r_tile'], 'pchip', 0)   # <- need to be corrected
    o['tile_bpf'] = np.fft.ifftshift(tile_bpf)


