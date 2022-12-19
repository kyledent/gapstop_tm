"""Stopgap tm command line interface.

Command line interface to run template matching. See `sg_tm --help`.
"""

import argparse
from .template_match import template_match
from .matlab_preprocess import tmp_preprocess


def sg_tm():
    """Shell entrypoint to run template matching."""

    descr = """Stopgap template matching.

    This application can be used to run stopgap template matching.
    """

    parser = argparse.ArgumentParser(description=descr)

    parser.add_argument(
        "-r",
        "--rootdir",
        help="directory containing input and output for template matching.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "-p",
        "--params",
        help="input parameters relative to ROOTDIR.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "-n",
        "--ntiles",
        help="number of tiles to decompose tomogram.",
        type=int,
        required=True,
    )
    parser.add_argument(
        "--random-seed",
        help="optional filename with a random seed used for testing.",
        type=str,
    )
    parser.add_argument(
        "--preprocess",
        help="run matlab-preprocessing prior to template matching.",
        action="store_true",
    )

    args = parser.parse_args()

    if args.preprocess:
        tmp_preprocess(
            args.rootdir,
            args.params,
            args.ntiles,
            args.random_seed,
        )

    template_match(
        args.rootdir,
        args.params,
        args.ntiles,
        args.random_seed,
    )
