"""Stopgap template matching.

Driver module for template matching, which can be started with
func:`template_match`.
"""
import pathlib

import numpy as np
import jax
import h5py
import mrcfile
import emfile

from .stopgap_parallel_tm import stopgap_parallel_tm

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

def _write_maps_cryo_format(p, o, s):
    """Transform output to em or mrc format."""

    # static parameters
    tmpdir = pathlib.Path(p["rootdir"], o["tempdir"])
    outdir = pathlib.Path(p["rootdir"], o["outputdir"])
    ext    = s["vol_ext"]

    # write cryo-output from 'temporary' hdf5-storage
    fname  = "{}" + "_{}{}".format(int(p["tomo_num"]), ext)
    with h5py.File(tmpdir.joinpath('maps.h5'), 'r') as output:
        s_name = outdir.joinpath(fname.format(p["smap_name"]))
        o_name = outdir.joinpath(fname.format(p["omap_name"]))

        def _write_vol(vol, name):
            if ext == ".em":
                emfile.write(name, vol, overwrite=True)
            elif ext == ".mrc":
                mrcfile.write(name, vol, voxes_size=1, overwrite=True)
            else:
                raise ValueError("Unsupported file extension: {}".format(ext))

        scores = np.transpose(output["scores"])
        angles = np.transpose(output["angles"])

        _write_vol(scores, s_name)
        _write_vol(angles, o_name)

        if s["write_raw"] and p["noise_corr"]:
            n_name = outdir.joinpath(fname.format("noise_" + p["smap_name"]))
            r_name = outdir.joinpath(fname.format("raw_" + p["smap_name"]))

            noise = np.transpose(output["noise"])
            raw   = np.transpose(output["scores_raw"])

            _write_vol(noise.T, n_name)
            _write_vol(raw.T, r_name)

def template_match(rootdir, param_name, n_cores, random_seed=None):
    """Run template matching.

    Starts template matching.

    Parameters
    ----------
    rootdir: str
        Root directory containing simulation parameters and input- and
        output folders.
    param_name: str
        Filename of the input parameters.
    n_cores: int
        Number of tiles the tomogram is decomposed into.
    random_seed: str (optional)
        Filename containing a random seed used for deterministic simulation
        setup during testing.
    """

    # ------- temporarily hook into matlab or fail verbosely
    # ------- needs shared matlab session with name 'foo' and
    # ------- env-var 'SGROOT' pointing to the matlab sources
    # get parameters, setting, data and filter
    import matlab.engine
    import os
    m = matlab.engine.connect_matlab('foo')
    m.addpath(os.environ["SGROOT"])
    args = (rootdir, param_name, n_cores, True)
    if not random_seed is None:
        args += (random_seed,)
    p, o, s, f = m.wrap_gsg_preprocess(*args, nargout=4)
    posf = {"p": p, "o": o, "s": s, "f": f}
    _mton(posf)
    p, o, s, f = posf["p"], posf["o"], posf["s"], posf["f"]
    # -------

    # initialize output
    # TODO: adapt to parallel IO, i.e.: driver=mpio
    shape     = tuple(o["tomo_size"][0].astype('int'))
    outdir    = pathlib.Path(p["rootdir"], o["tempdir"])
    with h5py.File(outdir.joinpath('maps.h5'), 'w') as output:
        score_out = output.create_dataset(
            'scores',
            shape=shape,
            dtype=np.float32,
            fillvalue=0,
        )
        score_raw_out = output.create_dataset(
            'scores_raw',
            shape=shape,
            dtype=np.float32,
            fillvalue=0,
        )
        noise_out = output.create_dataset(
            'noise',
            shape=shape,
            dtype=np.float32,
            fillvalue=0,
        )
        angle_out = output.create_dataset(
            'angles',
            shape=shape,
            dtype=np.int32,
            fillvalue=0,
        )

        # prepare for batches of tile indices
        batch_size = jax.device_count()
        n_batches  = np.ceil(n_cores / batch_size).astype('int')
        # modifications for the last batch
        last_size_mod    = n_batches * batch_size - n_cores
        last_batch_start = (n_batches - 1 ) * batch_size

        # compute scores
        for i in range(0, n_cores, batch_size):

            # set batch
            if i == last_batch_start:
                batch_size -= last_size_mod
            batch = np.arange(i, i + batch_size)

            # dispatch score computation over batch
            scores, angles, noise, raw = stopgap_parallel_tm(p, o, s, f, batch)

            # store results
            for i,t in enumerate(batch):
                # TODO: these are indices coming from matlab (see also comment
                # in read_tm_tiles); adjust once prepocessing comes from python
                cs   = o["c"]["cs"][t].astype("int") - 1
                ce   = o["c"]["ce"][t].astype("int")
                cidx = tuple([slice(cs[j], ce[j]) for j in range(3)])
                bs   = o["c"]["bs"][t].astype("int") - 1
                be   = o["c"]["be"][t].astype("int")
                bidx = tuple([slice(bs[j], be[j]) for j in range(3)])

                score_out[bidx]     = scores[i][cidx]
                score_raw_out[bidx] = raw[i][cidx]
                angle_out[bidx]     = angles[i][cidx]
                noise_out[bidx]     = noise[i][cidx]

    # TODO: this can later only be done by rank 0
    _write_maps_cryo_format(p, o, s)
