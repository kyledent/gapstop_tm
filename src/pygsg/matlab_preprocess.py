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

def connect_matlab():
    """Start or connect to matlab engine."""
    import matlab.engine

    # start or connect
    sessions = matlab.engine.find_matlab()
    if not len(sessions) == 0:
        print(f"Using shared matlab session {sessions[0]}", flush=True)
        eng = matlab.engine.connect_matlab(sessions[0])
    else:
        mnt = os.getenv('MATLAB_NUM_THREADS')
        if mnt is None:
            print("Starting matlab with a single thread", flush=True)
            eng = matlab.engine.start_matlab('-singleCompThread')
        else:
            print(f"Starting matlab with {mnt} threads", flush=True)
            eng = matlab.engine.start_matlab()
            eng.maxNumCompThreads(int(mnt))

    # add path to matlab sources
    sgr = os.getenv('SGROOT')
    if sgr is None:
        eng.quit() # relase otherwise dangling engine
        msg = 'pygsg with matlab needs path to matlab sources in SGROOT'
        raise RuntimeError(msg)
    sgr_path = pathlib.Path(sgr).resolve()
    eng.addpath(str(sgr_path))

    return eng

def tmp_preprocess(rootdir, param_name, n_cores, random_seed=None, write=False):
    """Temporarily hook into matlab to run preprocessing."""
    # get parameters, setting, data and filter
    m = connect_matlab()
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

