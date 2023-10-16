"""Stopgap tm command line interface.

Command line interface to run template matching. See `sg_tm --help`.
"""

import argparse
from .template_match import template_match

def sg_tm():
    """Shell entrypoint to run template matching."""

    descr = """Stopgap template matching.

    This application can be used to run stopgap template matching.
    """

    parser = argparse.ArgumentParser(description=descr)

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

    template_match(
        args.params,
        args.ntiles,
        args.random_seed,
    )
