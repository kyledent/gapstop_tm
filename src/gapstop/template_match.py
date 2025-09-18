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
import warnings
import concurrent.futures
import threading

import numpy as np
try:
    import jax
except ModuleNotFoundError as e:
    msg = (
        "\ngapstop requires jax; please make sure jax is available."\
        "\nFor a cpu-only version, please run:"\
        "\n  pip install gapstop[cpu]"
        "\nFor a version supported by cuda12, please run:"
        "\n  pip install gapstop[cuda12]"
    )
    raise ImportError(msg) from e
from jax.experimental.multihost_utils import sync_global_devices
from jax.sharding import PartitionSpec as P, NamedSharding
import mrcfile
import emfile

from .stopgap_parallel_tm import _stopgap_parallel_tm
from .setup import setup
from .util import tomo_size_from_mrc, mmap_volume, init_volume
from .config import read_params
from .log import logrotate
from .storage import TileStore, TileQueue, TileStaging
from .dd import TileIdx
from .read_tm_tiles import read_tm_tiles
from . import __version__

def _opt_start_trace(rank):
    if not os.environ.get("GAPSTOP_CAPTURE_PROFILE") is None:
        logdir=f"gs-profile/rank-{rank}/"
        jax.profiler.start_trace(logdir, create_perfetto_trace=True)

def _opt_stop_trace():
    if not os.environ.get("GAPSTOP_CAPTURE_PROFILE") is None:
        try:
            jax.profiler.stop_trace()
        except:
            print("Failed to stop tracing")

def _write_maps_cryo_format(
    idx,
    params,
    tiles,
    tilestore,
    tidx,
    voxel_size=1.0,
    rmtmp=False,
    ):
    """Transform output to em or mrc format.

    The baroque logic of conditions under which to write
    certain files or not is replaying stopgaps output logic.
    """

    print("\n-- Writing cryo-maps ...")
    tic = time.time()

    # static parameters
    outdir = pathlib.Path(params["outputdir"])
    ext    = params["vol_ext"]

    # prepare output names
    fname  = "{}" + "_{}_{}{}".format(idx, params["tomo_num"], ext)
    s_name = outdir.joinpath(fname.format(params["smap_name"]))
    o_name = outdir.joinpath(fname.format(params["omap_name"]))
    n_name = outdir.joinpath(fname.format("noise_" + params["smap_name"]))
    r_name = outdir.joinpath(fname.format("raw_" + params["smap_name"]))

    # init files
    tomo_size = tuple(tomo_size_from_mrc(params["tomo_name"]))
    init_volume(s_name, tomo_size, voxel_size, True)
    init_volume(o_name, tomo_size, voxel_size, True)
    if params["write_raw"] and params["noise_corr"]:
        init_volume(n_name, tomo_size, voxel_size, True)
        init_volume(r_name, tomo_size, voxel_size, True)

    # write tiles
    for t in tiles:
        bidx = tidx["box"][t]

        scores = tilestore["scores"][t]
        angles = tilestore["angles"][t]
        noise  = tilestore["noise"][t] if params["noise_corr"] else None

        if params["write_raw"] and params["noise_corr"]:
            with mmap_volume(r_name) as out:
                out[bidx] = scores
            with mmap_volume(n_name) as out:
                out[bidx] = noise

        if not noise is None:
            scores = (scores - noise) / ( 1.0 - noise )
            scores = np.where(scores > 0, scores, 0)

        mask_name = params.get("tomo_mask_name")
        if not mask_name is None and not mask_name == "none":
            with mmap_volume(mask_name) as mask:
                _mask = mask[bidx].astype(np.float32)
                scores *= _mask
                angles *= _mask.astype(np.int32)

        with mmap_volume(s_name) as out:
            out[bidx] = scores
        with mmap_volume(o_name) as out:
            out[bidx] = angles
        
    print(f"  {'/'.join(s_name.parts[-2:])}")
    print(f"  {'/'.join(o_name.parts[-2:])}")
    if params["write_raw"] and params["noise_corr"]:
        print(f"  {'/'.join(n_name.parts[-2:])}")
        print(f"  {'/'.join(r_name.parts[-2:])}")

    toc = time.time()
    print(f"\n Cryo-IO took {toc-tic:.4g}s")

    if rmtmp:
        print("\n  Cleaning up temporary output")
        tilestore.remove()
        os.remove(outdir / f"queue_{idx}.lock")

def _tile_agg(s, a, n, _s, _a, _n, offset):
    """Aggregates tile-data.

    s,a,n,:       already accumulated (raw-)scores, angles, noise
    _s, _a, _n,:  new scores, angles, noise
    offset:       offset index for angles

    This function is intendend to do IO via storage.TileStaging.
    """
    _a += offset
    if any([i is None for i in [s, a, n]]):
        return {"scores": _s, "angles": _a, "noise": _n}
    scores  = np.stack([s, _s])
    max_idx = np.argmax(scores, axis=0)
    scores  = np.max(scores, 0)
    angles  = np.where(max_idx == 1, _a , a)
    noise   = np.maximum(n, _n)
    return {"scores": scores, "angles": angles, "noise": noise}

def _run_tm(
    idx,
    params,
    n_tiles,
    n_epochs,
    random_seed, 
    restart=False,
    cleanup=True,
    ):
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
    restart: bool
        whether to restart from previous queue.
    """

    rank          = jax.process_index()
    n_ranks       = jax.process_count()
    local_devices = jax.local_devices()
    n_device      = jax.device_count()
    batch_size    = len(local_devices)

    outdir = pathlib.Path(params["outputdir"])

    # init-output
    init_output = f"init output {idx} ok"
    if rank == 0:
        try:
            logname = pathlib.Path(
                params["outputdir"],
                f"{idx}.log"
            )
            if not outdir.exists():
                outdir.mkdir()
            logrotate(logname)
        except Exception as e:
            init_output = traceback.format_exc()
    sync_global_devices(init_output)

    # setup-info
    if rank == 0:
        print(f"gapstop: template matching (version {__version__})")
        print("\n-- Backend:")
        print(f"tm is running on {jax.default_backend()}")
        print(f"total number of devices: {n_device}")
        print(f"tiles are batched over {batch_size} device(s) per rank")

    # setup parallel tile queue
    queuename = outdir / f"queue_{idx}"
    # check restart
    if restart and queuename.exists():
        tilequeue = TileQueue(queuename, n_tiles, overwrite=False)
        state     = tilequeue.status
        total     = state["n_tiles"]
        pending   = state["pending"]
        epochs    = state["n_iter"]
        if pending == 0:
            if rank == 0:
                print("\nLine {idx} already complete. Skipping restart ...")
            return 0
        if rank == 0:
            msg = f"\nRestarting calculations for {pending} pending tiles "\
                  f"from {total} total tiles."
            print(msg)
            if (not n_tiles is None) and (not n_tiles == total):
                warnings.warn(
                    f"Restart is ignoring explicitly given '--ntiles = {n_tiles}'",
                    category=RuntimeWarning,
                )
        n_tiles = total
    else:
        #TODO: backup existing output to prevent accidental overwriting?
        n_tiles   = n_ranks * batch_size if n_tiles is None else n_tiles
        # decide on epochs
        if n_epochs is None:
            epochs = int(np.lcm(n_device, n_tiles))//n_tiles if n_device > n_tiles else 1
        else:
            epochs = n_epochs
        tilequeue = TileQueue(queuename, n_tiles, n_iter=epochs, overwrite=True)

    if rank == 0:
        if epochs > 1:
            print(f"angles are split into {epochs} epochs")
        print("\n-- Parameters:")
        print(params.to_string())

    # preprocessing
    doing_setup_ok = "doing setup ok"
    try:
        inp = setup(params, n_tiles, random_seed, verbose=rank==0)
        # These are not needed on device and can remain on host
        c         = inp.pop("c")
        tilesize  = inp.pop("tilesize")
        padsize   = inp.pop("padsize")
        pixelsize = inp.pop("pixelsize")
    except Exception as e:
        doing_setup_ok = traceback.format_exc()
    sync_global_devices(doing_setup_ok)

    if not doing_setup_ok == "doing setup ok":
        if rank == 0:
            raise RuntimeError("Running setup failed. Aborting ...") \
                from Exception(doing_setup_ok)
        return 1

    # split angles
    if epochs > 1:
        l      = len(inp["angles"])
        l_fill = 0 if (l % epochs) == 0 else (epochs - (l % epochs))
        if l_fill:
            inp["angles"] = np.append(
                inp["angles"],
                np.array([inp["angles"][-1]]*l_fill),
                axis=0,
            )
        li = len(inp["angles"]) // epochs
        angles_idx = [slice(i*li,(i+1)*li) for i in range(epochs)]
        if (l_fill / li) > 0.7:
            warnings.warn(
                f"the combination of {n_tiles} tiles with the number of angles"\
                " {l} results in an inefficient distribution of workload on"\
                " the available number of GPUs ({n_device}). Please adjust the"\
                " number of tiles, the number of angles and/or the number of"\
                " GPU devices.",
                category=RuntimeWarning,
            )
    else:
        angles_idx = [slice(0,len(inp["angles"]))]

    # make device-mesh
    mesh = jax.make_mesh((batch_size,), ('batch',), devices=local_devices)
    sharding = NamedSharding(mesh, P('batch'))
    replicated_sharding = NamedSharding(mesh, P())

    # put data on devices
    inp = jax.device_put(inp, replicated_sharding)

    # wrap indices for tiles
    tidx = TileIdx(c)

    # tile storage
    tilestore = TileStore(outdir / f"maps_{idx}")
    score_out = tilestore.create_dataset('scores')
    noise_out = tilestore.create_dataset('noise')
    angle_out = tilestore.create_dataset('angles')

    # compute scores
    if rank == 0:
        tic = time.time()
        print("\n-- Computing scores...")

    _opt_start_trace(rank)

    io_exec    = concurrent.futures.ThreadPoolExecutor()
    io_futures = []

    # threading lock is to prevent race conditions just in
    # case computation overtakes io which could potentially
    # happen in `too small tiles + few angles` settings.
    _thread_lock = threading.Lock()

    def _do_io(maps, tiles, offsets):
        with _thread_lock:
            stage = TileStaging(tilestore)
            for i,(t,o) in enumerate(zip(tiles, offsets)):
                cidx = tidx["crop"][t]
                agg = lambda *x: _tile_agg(*x, o)
                stage.set(
                    t,
                    {
                        "scores": maps[0][i][cidx],
                        "angles": maps[1][i][cidx],
                        "noise":  maps[2][i][cidx],
                    },
                    agg,
                )

    mask_name = params.get("tomo_mask_name")

    def _skip_check_tile(t):
        if mask_name is None:
            return True
        bidx = tidx["box"][t] 
        with mmap_volume(mask_name) as vol:
            tile_mask = vol[bidx]
        nz = np.count_nonzero(tile_mask > 0) / tile_mask.size
        return True if nz > params["skip_tile_frac"] else False

    skip_check = None if mask_name is None else _skip_check_tile

    n_pr = set()
    for batch, epoch in tilequeue.process(batch_size, check=skip_check):
        # read batch of tiles
        batch_ = batch + [batch[-1]] * (batch_size - len(batch))
        tiles  = [read_tm_tiles(params["tomo_name"], c, tilesize, t) for t in batch_]
        tiles  = jax.device_put(np.stack(tiles), sharding)
        # prepare angles
        angles = jax.numpy.stack([inp["angles"][angles_idx[i]] for i in epoch])
        offset = [angles_idx[i].start for i in epoch]

        # dispatch score computation over local_devices
        maps = _stopgap_parallel_tm(
            tiles, 
            angles,
            inp["tmpl"],
            inp["mask"],
            padsize,
            inp["tmpl_filt"],
            inp["tile_filt"],
            inp["pr_tmpl"],
            params["scoring_fcn"],
            params["apply_laplacian"],
        )

        io_futures.append(io_exec.submit(_do_io, maps, batch, offset))

        if rank == 0:
            # this is only some rough information
            tot = n_tiles * epochs
            npr = f"{noise_out.size() * (epochs-max(epoch))/tot:.1f}"
            if len(n_pr.intersection({npr})) == 0:
                print(f"  processed {npr}% of {n_tiles} tiles")
                n_pr.add(npr)

    _opt_stop_trace()

    # let io finish
    io_errs = [f.exception() for f in io_futures]
    io_errs = [e for e in io_errs if not e is None]

    sync_global_devices("done")
    toc = time.time()
    io_exec.shutdown()

    n_skipped   = tilequeue.status["skipped"]
    n_processed = n_tiles - n_skipped

    # in case, savely raise first error here since there is no more sync
    if len(io_errs) >= 1:
        raise io_errs[0]

    if rank == 0:
        if not tilestore.size(check=True) == n_processed:
            warnings.warn(
                f"Processing of tiles is incomplete but {tilestore.size()}",
                category=RuntimeWarning,
            )
        print(f"  finished {n_processed}/{n_tiles} tiles")
        if n_skipped > 0:
            print(f"  skipped {n_skipped}/{n_tiles} empty tiles")
        print(f"\n Score computation took {toc-tic:.4g}s")
        if n_processed*epochs < n_device:
            msg = f"Resource overallocation: {n_device} gpus are allocated "\
            "but only {n_processed} tiles have been processed."
            warnings.warn(msg, category=RuntimeWarning)

    if rank == 0:
        _write_maps_cryo_format(
            idx,
            params,
            tilequeue.processed_tiles(),
            tilestore,
            tidx,
            pixelsize,
            cleanup,
        )

def template_match(
    param_name,
    n_tiles=None,
    n_epochs=None,
    random_seed=None,
    restart=False,
    cleanup=True,
    multi_process=True,
    ):
    """Run template matching.

    Starts template matching.

    Parameters
    ----------
    param_name: pathlib.Path or str
        path to the input parameters star-file.
    n_tiles: int
        Number of tiles the tomogram is decomposed into.
    n_epochs: int
        Number of epochs to split angles into.
    random_seed: int or None
        random seed used for deterministic simulation setup during testing.
    restart: bool
        whether to restart to process unfinished tiles
    cleanup: bool
        cleanup temporary output files
    multi_process: bool
        Running with multiple coordinated processes. If true multi-host
        initialization from jax is used.
    """

    # multi-process setup
    rank = 0
    if multi_process:
        jax.distributed.initialize()
        rank = jax.process_index()

    read_params_ok = "check reading parameters ok"
    try:
        params = read_params(param_name)
    except:
        read_params_ok = traceback.format_exc()
    sync_global_devices(read_params_ok)

    # stop in case of failure
    if not read_params_ok == "check reading parameters ok":
        if rank == 0:
            raise RuntimeError("Reading params failed. Aborting ...") \
                from Exception(read_params_ok)
        return 1

    for idx, line in params.iterrows():
        _run_tm(idx, line, n_tiles, n_epochs, random_seed, restart, cleanup)
