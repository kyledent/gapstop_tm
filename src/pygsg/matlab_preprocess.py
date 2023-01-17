"""Temporary module running preprocessing from matlab."""
import os
import pickle
import pathlib

import numpy as np

def _mton(posf, parent=None, pos=None):
    """matlab to numpy array in posf structure hierarchy."""
    if isinstance(posf, dict):
        for k,v in posf.items():
            _mton(v, posf, k)
    elif isinstance(posf, list):
        for i,v in enumerate(posf):
            _mton(v, posf, i)
    elif hasattr(posf, "tomemoryview"):
        parent[pos] = np.array(posf.tomemoryview(), copy=False)

def tmp_preprocess(rootdir, param_name, n_cores, random_seed=None, write=False):
    """Temporarily hook into matlab to run preprocessing.

    Attach to matlab or fail verbosely. Needs matlab's python engine
    and env-var 'SGROOT' pointing to the matlab sources.
    """
    # get parameters, setting, data and filter
    import matlab.engine
    m = matlab.engine.start_matlab()
    m.addpath(os.environ["SGROOT"])
    args = (rootdir, param_name, n_cores, write)
    if not random_seed is None:
        args += (random_seed,)
    p, o, s, f = m.wrap_gsg_preprocess(*args, nargout=4)
    posf = {"p": p, "o": o, "s": s, "f": f}
    _mton(posf)

    if write:
        posf_file = pathlib.Path("params.pkl")
        with open(posf_file, "wb") as fp:
            pickle.dump((p, o, s, f), fp)

    return p, o, s, f

