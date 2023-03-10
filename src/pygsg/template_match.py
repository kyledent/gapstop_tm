"""Stopgap template matching.

Driver module for template matching, which can be started with
func:`template_match`.
"""
import pathlib
import pickle

import numpy as np
import jax
from mpi4py import MPI
import h5py
import mrcfile
import emfile

from .stopgap_parallel_tm import stopgap_parallel_tm
from .matlab_preprocess import tmp_preprocess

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

        scores = output["scores"][:]
        angles = output["angles"][:]

        mask_name = p.get("tomo_mask_name")
        if not mask_name is None and not mask_name == "none":
            mask = mrcfile.read(mask_name)
            scores *= mask.astype(np.float32)
            angles += 1
            angles *= mask.astype(np.int32)
            angles -= 1

        _write_vol(scores, s_name)
        _write_vol(angles, o_name)

        if s["write_raw"] and p["noise_corr"]:
            n_name = outdir.joinpath(fname.format("noise_" + p["smap_name"]))
            r_name = outdir.joinpath(fname.format("raw_" + p["smap_name"]))

            noise = output["noise"][:]
            raw   = output["scores_raw"][:]

            _write_vol(noise, n_name)
            _write_vol(raw, r_name)

def _parallel_prepare_tiles(rank, comm, n_tiles=None):
    """Prepare tiles in batches and distribute to ranks."""

    n_ranks    = comm.Get_size()
    batch_size = jax.device_count()
    n_tiles    = n_ranks * batch_size if n_tiles is None else n_tiles
    n_batches  = np.ceil(n_tiles / batch_size).astype('int')

    if n_batches < n_ranks:
        msg  = f"Not enough tiles to be distributed to {n_ranks} ranks."
        msg += "\nReduce number of ranks, increase number of tiles"
        msg += "\nor consider auto-determination of the number of tiles"
        msg += "\nby not specifying '--ntiles'."
        raise RuntimeError(msg)

    # modifications for the last batch
    last_size_mod    = n_batches * batch_size - n_tiles
    last_batch_start = (n_batches - 1 ) * batch_size

    # get start index for this rank
    start = np.ceil(n_batches / n_ranks).astype('int') * rank

    def _iterbatches():
        for i in range(start, n_tiles, batch_size):
            bs = batch_size
            if i == last_batch_start:
                bs -= last_size_mod
            yield np.arange(i, i + bs)

    return n_tiles, _iterbatches()

def template_match(rootdir, param_name, n_tiles=None, random_seed=None):
    """Run template matching.

    Starts template matching.

    Parameters
    ----------
    rootdir: str
        Root directory containing simulation parameters and input- and
        output folders.
    param_name: str
        Filename of the input parameters.
    n_tiles: int
        Number of tiles the tomogram is decomposed into.
    random_seed: str (optional)
        Filename containing a random seed used for deterministic simulation
        setup during testing.
    """

    # parallel setup
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    n_tiles, batch_iter = _parallel_prepare_tiles(rank, comm, n_tiles)

    # preprocessing
    if rank == 0:
        # TODO: once available replace with the new preprocessing routine
        p, o, s, f = tmp_preprocess(rootdir, param_name, n_tiles, random_seed)
        data = {"p": p, "o": o, "s": s, "f": f}
    else:
        data = None
    data = comm.bcast(data, root=0)
    p, o, s, f = data.values() #TODO: require python >= 3.7?

    # initialize output
    shape   = tuple(o["tomo_size"][0][[2,1,0]].astype('int'))
    tmpfile = pathlib.Path(p["rootdir"], o["tempdir"]).joinpath('maps.h5')
    with h5py.File(tmpfile, 'w', driver='mpio', comm=comm) as output:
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
            fillvalue=-1,
        )

        # compute scores
        for batch in batch_iter:

            # dispatch score computation over batch
            scores, angles, noise, raw = stopgap_parallel_tm(p, o, s, f, batch)

            # store results
            for i,t in enumerate(batch):
                # TODO: these are indices coming from matlab (see also comment
                # in read_tm_tiles); adjust once prepocessing comes from python
                cs   = o["c"]["cs"][t].astype("int")[[2,1,0]] - 1
                ce   = o["c"]["ce"][t].astype("int")[[2,1,0]]
                cidx = tuple([slice(cs[j], ce[j]) for j in range(3)])
                bs   = o["c"]["bs"][t].astype("int")[[2,1,0]] - 1
                be   = o["c"]["be"][t].astype("int")[[2,1,0]]
                bidx = tuple([slice(bs[j], be[j]) for j in range(3)])

                score_out[bidx]     = scores[i][cidx]
                score_raw_out[bidx] = raw[i][cidx]
                angle_out[bidx]     = angles[i][cidx]
                noise_out[bidx]     = noise[i][cidx]

    if rank == 0:
        _write_maps_cryo_format(p, o, s)
