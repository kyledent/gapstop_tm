import numpy as np
from .update_tm_param import update_tm_param
from .get_tm_settings import get_tm_settings
from .parse_tm_directories import parse_tm_directories
from .refresh_wedgelist import refresh_wedgelist
from .refresh_templates import refresh_templates
from .prepare_parallel_tm import prepare_parallel_tm
from .generate_tm_bpf import generate_tm_bpf
from .store_random_seed import store_random_seed
from .initialize_phase_randomization import initialize_phase_randomization


def preprocess(rootdir, param_name, n_cores, random_seed, call_from_python=None):
    s = {}

    print('Initializing...')

    print('Reading parameter file...')
    p = update_tm_param(s, rootdir, param_name)

    s = get_tm_settings(s, p.rootdr, 'tm_settings.txt')

    o = {'n_cores': n_cores}

    o = parse_tm_directories(p, o, s)
    o = refresh_wedgelist(p, o)
    o = refresh_templates(p, o, s)
    o = prepare_parallel_tm(p, o, s)

    o_tomo_num = str(p.tomo_num)

    o = generate_tm_bpf(p, o)

    if call_from_python is None:
        if str.isalpha(random_seed):
            rs = np.loadtxt(random_seed)
        else:
            rs = random_seed
        o['rseed'] = rs

    o = store_random_seed(o)

    o = initialize_phase_randomization(p, o)

    # "this one is probably not needed - will be done on GPU" - BT
    # optimize_fft_wisdom(o.tilesize, np.single)

    if call_from_python:
        # TODO: unknown fields function src: wf = fields(o.wedgelist(1))
        fields = lambda *_: None

        wf = fields(o['wedgelist'][0])
        for i in range(len(wf)):
            setattr(o['tmp'], wf[i], [getattr(o['wedgelist'], wf[i])])
        o['wedgelist'] = o['tmp']



