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

    matlab_root = pathlib.Path(__file__).parent / 'matlab'
    if not matlab_root.exists():
        msg = 'pygsg with matlab needs path to matlab sources.'
        raise RuntimeError(msg)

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
    try:
        eng.addpath(str(matlab_root.resolve()))
    except Exception as e:
        eng.quit() # relase otherwise dangling engine
        msg = 'Failed adding matlab sources to path.'
        raise RuntimeError(msg)

    # compile rotations
    rot_src = matlab_root / 'tom_rotatec.c'
    if not rot_src.exists():
        eng.quit() # relase otherwise dangling engine
        msg = "Cannot find 'tom_rotatec.c'"
        raise RuntimeError(msg)

    mexext = "." + eng.mexext()
    if not rot_src.with_suffix(mexext).exists():
        try:
            print("Compiling rotations ...")
            eng.mex(str(rot_src.resolve()), '-outdir', str(matlab_root.resolve()))
        except Exception as e:
            eng.quit() # relase otherwise dangling engine
            msg  = "Compilation of 'tom_rotate.c' failed. Exiting matlab ..."
            raise e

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
        posf_file = pathlib.Path(rootdir) / "params.pkl"
        with open(posf_file, "wb") as fp:
            pickle.dump((p, o, s, f), fp)

    return p, o, s, f

