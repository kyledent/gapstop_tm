import numpy as np
from .update_tm_param import update_tm_param
from .get_tm_settings import get_tm_settings
from .generate_tm_bpf import generate_tm_bpf
from .store_random_seed import store_random_seed
from .initialize_phase_randomization import initialize_phase_randomization
from .tm_filter import TMFilter
from .tm_object import TMObject


def preprocess(rootdir, param_name, n_cores, random_seed, call_from_python=None):
    s = {}

    print('Initializing...')

    print('Reading parameter file...')
    p = update_tm_param(rootdir, param_name)

    s = get_tm_settings(s, p.rootdr, 'tm_settings.txt')

    o = TMObject(n_cores, p, s)

    o.tomo_num = str(p.tomo_num)

    o = generate_tm_bpf(p, o)

    if call_from_python is None:
        if str.isalpha(random_seed):
            rs = np.loadtxt(random_seed)
        else:
            rs = random_seed
        o.rseed = rs

    o = store_random_seed(o)

    o = initialize_phase_randomization(p, o)

    # optimize_fft_wisdom(o.tilesize, np.single)

    f = TMFilter(p, o, s)

    if call_from_python:

        wf = o.wedgelist[0].keys
        for i in range(len(wf)):
            setattr(o.tmp, wf[i], [getattr(o.wedgelist, wf[i])])
        o.wedgelist = o.tmp

    return p, o, s, f


