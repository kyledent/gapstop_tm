"""Stopgap tm command line interface.

Command line interface to run template matching. See `gapstop --help`.
"""

import argparse
import importlib
from . import __version__

_descr = f"""Stopgap template matching. ({__version__})

This application can be used to run stopgap template matching.
"""

def _tm(params, ntiles, random_seed):
    """Lazy-load tm only at tm-dispatch so cli can work without MPI."""
    tm = importlib.import_module(".template_match", "gapstop")
    tm.template_match(params, ntiles, random_seed)

def sg_tm():
    """Shell entrypoint to run template matching."""

    parser = argparse.ArgumentParser(
        description=_descr,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "params",
        help="path to input parameters star-file.",
        type=str,
    )
    parser.add_argument(
        "-n",
        "--ntiles",
        help="(optional) number of tiles to decompose tomogram.",
        type=int,
    )
    parser.add_argument(
        "--random-seed",
        help="(optional) random seed used for testing.",
        type=int,
    )

    args = parser.parse_args()
    _tm(args.params, args.ntiles, args.random_seed)
