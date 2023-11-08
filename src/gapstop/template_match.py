"""Stopgap template matching.

Driver module for template matching, which can be started with
func:`template_match`.
"""
import pathlib
import pickle
import time
import os
import io
import traceback

import numpy as np
import jax
from mpi4py import MPI
from mpi4py.util import pkl5
import h5py
import mrcfile
import emfile

from .stopgap_parallel_tm import stopgap_parallel_tm
from .setup import setup
from .util import write_volume
from .config import read_params
from .log import logrotate
from . import __version__

def _write_maps_cryo_format(idx, params, tmpfile, voxel_size=1.0, rmtmp=False):
    """Transform output to em or mrc format."""

    print("\n-- Writing cryo-maps ...")

    # static parameters
    outdir = pathlib.Path(params["outputdir"])
    ext    = params["vol_ext"]

    # write cryo-output from 'temporary' hdf5-storage
    fname  = "{}" + "_{}_{}{}".format(idx, params["tomo_num"], ext)
    with h5py.File(tmpfile, 'r') as output:
        s_name = outdir.joinpath(fname.format(params["smap_name"]))
        o_name = outdir.joinpath(fname.format(params["omap_name"]))

        scores = output["scores"][:]
        angles = output["angles"][:]

        mask_name = params.get("tomo_mask_name")
        if not mask_name is None and not mask_name == "none":
            mask = mrcfile.read(mask_name)
            scores *= mask.astype(np.float32)
            angles += 1
            angles *= mask.astype(np.int32)
            angles -= 1

        write_volume(s_name, scores, voxel_size)
        write_volume(o_name, angles, voxel_size)
        print(f"  {'/'.join(s_name.parts[-2:])}")
        print(f"  {'/'.join(o_name.parts[-2:])}")

        if params["write_raw"] and params["noise_corr"]:
            n_name = outdir.joinpath(fname.format("noise_" + params["smap_name"]))
            r_name = outdir.joinpath(fname.format("raw_" + params["smap_name"]))

            noise = output["noise"][:]
            raw   = output["scores_raw"][:]

            write_volume(n_name, noise, voxel_size)
            write_volume(r_name, raw, voxel_size)
            print(f"  {'/'.join(n_name.parts[-2:])}")
            print(f"  {'/'.join(r_name.parts[-2:])}")

    if rmtmp:
        size = int(os.stat(tmpfile).st_size/1024/1024)
        os.remove(tmpfile)
        print(f"Cleaning up temporary output: {tmpfile} ({size}M)")
      

def _parallel_prepare_tiles(rank, n_ranks, n_tiles=None):
    """Distribute tiles in batches and return iterator over local batches."""
    batch_size = jax.device_count()
    n_tiles    = n_ranks * batch_size if n_tiles is None else n_tiles
    batches    = np.array_split(np.arange(n_tiles), np.ceil(n_tiles/batch_size))
    my_batches = np.array_split(np.arange(len(batches)), n_ranks)[rank]
    def _iterbatches():
        for batch_idx in my_batches:
            yield batches[batch_idx]

    return n_tiles, _iterbatches()

def _run_tm(idx, params, n_tiles, random_seed, comm=MPI.COMM_WORLD):
    """'single-line' template matching.

    Parameters
    ----------
    idx:    int
        index for this run
    params: pd.Series or dict-like
        parameters for a single run of template matching
    n_tiles: int
        Number of tiles the tomogram is decomposed into.
    random_seed: int or None
        random seed used for deterministic simulation setup during testing.
    """

    rank    = comm.Get_rank()
    n_ranks = comm.Get_size()

    outdir = pathlib.Path(params["outputdir"])

    # init-output
    if rank == 0:
        try:
            logname = pathlib.Path(
                params["outputdir"],
                f"{idx}.log"
            )
            if not outdir.exists():
                outdir.mkdir()
            logrotate(logname)
            errc = 0
        except Exception as e:
            errc = traceback.format_exc()
    else:
        errc = None
    errc = comm.bcast(errc, root=0)

    if not errc == 0:
        if rank == 0:
            msg = f"Initializing output failed for row {idx}. Skipping ..."
            raise RuntimeWarning(msg) from Exception(errc)
        return 1

    # setup-info
    if rank == 0:
        print(f"gapstop: template matching (version {__version__})")
        print("\n-- Backend:")
        print(f"tm is running on {jax.default_backend()}")
        print(f"tiles are batched over {jax.device_count()} device(s) per rank")

        print("\n-- Parameters:")
        print(params.to_string())

    # process tiles
    n_tiles, batch_iter = _parallel_prepare_tiles(rank, n_ranks, n_tiles)

    # preprocessing
    if rank == 0:
        try:
            inp  = setup(params, n_tiles, random_seed)
            data = {"inp": inp, "errc": 0}
        except Exception as e:
            tb = traceback.format_exc()
            data = {"inp": None, "errc": tb}
    else:
        data = None
    data = comm.bcast(data, root=0)

    inp, errc = data.values() #TODO: require python >= 3.7?
    if not errc == 0:
        if rank == 0:
            msg = f"Setup failed for row {idx}. Skipping ..."
            raise RuntimeError(msg) from Exception(errc)
        return 1

    # setup tempfile
    tmpfile = outdir / f"maps_{idx}.h5"
    with h5py.File(tmpfile, 'w', driver='mpio', comm=comm) as output:
        shape   = inp["tomo_size"].astype('int')
        tiles_log = output.create_dataset(
            'tiles_log',
            shape=(n_tiles,),
            dtype=np.int8,
            fillvalue=0,
        )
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
        if rank == 0:
            tic = time.time()
            print("\n-- Computing scores...")

        for batch in batch_iter:
            # dispatch score computation over batch
            scores, angles, noise, raw = stopgap_parallel_tm(
                params,
                inp["angles"],
                inp["tmpl"],
                inp["mask"],
                inp["tmpl_filt"],
                inp["tile_filt"],
                inp["c"],
                inp["tilesize"],
                inp["pr_tmpl"],
                batch,
            )

            # store results
            for i,t in enumerate(batch):
                cs   = inp["c"]["cs"][t].astype("int")
                ce   = inp["c"]["ce"][t].astype("int")
                cidx = tuple([slice(cs[j], ce[j]) for j in range(3)])
                bs   = inp["c"]["bs"][t].astype("int")
                be   = inp["c"]["be"][t].astype("int")
                bidx = tuple([slice(bs[j], be[j]) for j in range(3)])

                score_out[bidx]     = scores[i][cidx]
                score_raw_out[bidx] = raw[i][cidx]
                angle_out[bidx]     = angles[i][cidx]
                noise_out[bidx]     = noise[i][cidx]
                tiles_log[t]        = 1

            if rank == 0:
                print(f"  processed {np.sum(tiles_log[:])}/{n_tiles} tiles")

        comm.Barrier()
        if rank == 0:
            print(f"\n Score computation took {time.time()-tic:.4g}s")


    if rank == 0:
        _write_maps_cryo_format(idx, params, tmpfile, inp["pixelsize"], True)

def template_match(param_name, n_tiles=None, random_seed=None):
    """Run template matching.

    Starts template matching.

    Parameters
    ----------
    param_name: pathlib.Path or str
        path to the input parameters star-file.
    n_tiles: int
        Number of tiles the tomogram is decomposed into.
    random_seed: int or None
        random seed used for deterministic simulation setup during testing.
    """

    # parallel setup
    comm = pkl5.Intracomm(MPI.COMM_WORLD)
    rank = comm.Get_rank()

    if rank == 0:
        try:
            params = read_params(param_name)
            data = {"params": params, "errc": 0}
        except Exception as e:
            tb = traceback.format_exc()
            data = {"params": None, "errc": tb}
    else:
        data = None
    data = comm.bcast(data, root=0)

    params, errc = data.values()
    if not errc == 0:
        if rank == 0:
            raise RuntimeError("Reading params failed. Aborting ...") \
                from Exception(errc)
        return 1

    for idx, line in params.iterrows():
        _run_tm(idx, line, n_tiles, random_seed, comm)
