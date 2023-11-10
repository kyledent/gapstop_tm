"""Stopgap tm command line interface.

Command line interface to run template matching. See `gapstop --help`.
"""

import argparse
import importlib

from . import __version__
from .util import batch_params
from .config import write_defaults

_descr = f"""Stopgap template matching. ({__version__})

This application can be used for stopgap template matching.
"""

def _tm(args):
    """Lazy-load tm only at tm-dispatch so cli can work without MPI."""
    tm = importlib.import_module(".template_match", "gapstop")
    tm.template_match(args.params, args.ntiles, args.random_seed)

def _batch_params(args):
    """Create multiline params from tomo-batch."""
    batch_params(args.batch, args.template, args.output)

def _config(args):
    """Write parameter file with defauls."""
    write_defaults(args.output)

def sg_tm():
    """Shell entrypoint to run template matching."""

    parser = argparse.ArgumentParser(
        description=_descr,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.set_defaults(func=lambda x: parser.print_usage())

    subparsers = parser.add_subparsers(
        title="subcommands",
        description=None,
    )

    # tm
    tm_descr = "Run template matching."
    run_tm = subparsers.add_parser(
        "run_tm",
        description=tm_descr,
        help="run template matching"
    )
    run_tm.add_argument(
        "params",
        help="path to input parameters star-file.",
        type=str,
    )
    run_tm.add_argument(
        "-n",
        "--ntiles",
        help="(optional) number of tiles to decompose tomogram.",
        type=int,
    )
    run_tm.add_argument(
        "--random-seed",
        help="(optional) random seed used for testing.",
        type=int,
    )
    run_tm.set_defaults(func=_tm)

    # batch
    batch_descr = "Create multiline parameters from list of tomo-nums."
    batch = subparsers.add_parser(
        "batch_params",
        description=batch_descr,
        help="create batched parameters from tomo-list"
    )
    batch.add_argument(
        "-t",
        "--template",
        help="path to templated input parameters star-file. " + \
             "The parameter 'tomo_name' must contain one or more unique " + \
             " replacement tokens that can be found by the regex '\$[xX]+' " + \
             " i.e., a sequence of 'x' or 'X' preceded by '$'",
        required=True,
    )
    batch.add_argument(
        "-b",
        "--batch",
        help="path to input tomo-list. Must be a file with a sequence of " + \
             "tomogram numbers that can be read with numpy.loadtxt.",
        required=True,
    )
    batch.add_argument(
        "-o",
        "--output",
        help="(optional) output file; default: <template-name>.batch.<suffix>",
    )
    batch.set_defaults(func=_batch_params)

    # show config
    config_descr = "Create template parameter file with defaults."
    config = subparsers.add_parser(
        "config",
        description=config_descr,
        help="create template parameter file."
    )
    config.add_argument(
        "-o",
        "--output",
        help="path to output parameters star-file.",
        required=True,
    )
    config.set_defaults(func=_config)

    args = parser.parse_args()
    args.func(args)
