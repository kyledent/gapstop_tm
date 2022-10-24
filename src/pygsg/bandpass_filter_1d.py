import numpy as np


def p_filter(dist, p_rad, p_sigma):
    pf = np.zeros(len(dist))
    p_idx = dist > p_rad
    pf[p_idx] = np.exp(-((dist[p_idx] - p_rad) / p_sigma) ** 2)
    pf[pf < np.exp(-2)] = 0
    return pf


def bandpass_filter_1d(radius, lp_rad, lp_sigma, hp_rad, hp_sigma):
    dist = np.arange(0, radius)

    lpf = p_filter(dist, lp_rad, lp_sigma)
    hpf = p_filter(dist, hp_rad, hp_sigma)

    return lpf - hpf
