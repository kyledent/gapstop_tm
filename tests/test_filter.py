import numpy as np

from pygsg.filter import _generate_bpf_legacy


def test_bpf():
    bpf = _generate_bpf_legacy([(72,72), (144,144)], 30, 3, lps=1, hps=1)
    assert len(bpf) == 2
    assert np.sum(bpf[0].astype('bool')) == 3176
    assert np.sum(bpf[1].astype('bool')) == 12736
