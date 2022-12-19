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

def tmp_preprocess(rootdir, param_name, n_cores, random_seed=None):
    """Temporarily hook into matlab to run preprocessing.

    Attach to matlab or fail verbosely. Needs shared matlab
    session with name 'foo' and env-var 'SGROOT' pointing to the
    matlab sources
    """
    # get parameters, setting, data and filter

    posf_file = pathlib.Path("params.pkl")

    if not posf_file.exists():
        import matlab.engine
        m = matlab.engine.connect_matlab('foo')
        m.addpath(os.environ["SGROOT"])
        args = (rootdir, param_name, n_cores, True)
        if not random_seed is None:
            args += (random_seed,)
        p, o, s, f = m.wrap_gsg_preprocess(*args, nargout=4)
        posf = {"p": p, "o": o, "s": s, "f": f}
        _mton(posf)
        with open("params.pkl", "wb") as fp:
            pickle.dump((posf["p"], posf["o"], posf["s"], posf["f"]), fp)

    with open(posf_file, "rb") as fp:
        p, o, s, f = pickle.load(fp)

    return p, o, s, f

