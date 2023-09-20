"""Setting up stopgap template matching."""

from .config import read_config, read_wedgelist, read_angles
from .prepare_template import get_template_and_mask
from .dd import compute_tiles
from .filter import generate_filters, generate_bpf
from .pr import init_phase_randomization
from .util import tomo_size_from_mrc


def setup(rootdir, param_name, n_tiles=None, random_seed=None, legacy_tiles=False):
    """Setup data structures to run template matching.
    
    Parameters
    ----------
    rootdir: pathlib.Path or str
        Root directory containing simulation parameters and input- and
        output folders.
    param_name: str
        Filename of the input parameters.
    n_tiles: int
        Number of tiles the tomogram is decomposed into.
    random_seed: str (optional)
        Filename containing a random seed used for deterministic simulation
        setup during testing.
    legacy_tiles: Bool (optional)
        Tiling consistent with legacy matlab code
    """

    # read config files
    params    = read_config(rootdir, param_name)
    rootdir   = params["rootdir"]
    wl_name   = rootdir / params["inputdir"] / params["wedgelist_name"]
    ang_name  = rootdir / params["inputdir"] / params["anglist_name"]
    wedgelist = read_wedgelist(wl_name)
    angles    = read_angles(ang_name)

    pixelsize = (wedgelist.loc[params["tomo_num"]]["pixelsize"]
                 * params["binning"])

    tmpl, mask = get_template_and_mask(params)

    c, tilesize = compute_tiles(params, n_tiles, tmpl, legacy_tiles)

    tmpl_bpf, tile_bpf = generate_bpf([tmpl.shape, tilesize], params)

    pr_tmpl = init_phase_randomization(tmpl, tmpl_bpf, params, random_seed)

    tmpl_filt, tile_filt = generate_filters(
        tmpl_bpf,
        tile_bpf,
        wedgelist,
        params,
    )

    out = {
        "angles": angles,
        "pixelsize": pixelsize,
        "tmpl": tmpl,
        "mask": mask,
        "c": c,
        "tilesize": tilesize,
        "pr_tmpl": pr_tmpl,
        "tmpl_filt": tmpl_filt,
        "tile_filt": tile_filt,
        "tomo_size": tomo_size_from_mrc(params["tomo_name"]),
    }

    return params, out
