import numpy as np

from pygsg.filter.bandpass import generate_bpf


def test_bpf():
    p = {"lp_rad": 30., "hp_rad": 3., "lp_sigma": 1., "hp_sigma": 1}
    bpf = generate_bpf([(72,72), (144,144)], p)
    assert len(bpf) == 2
    assert np.sum(bpf[0].astype('bool')) == 3176
    assert np.sum(bpf[1].astype('bool')) == 12736
