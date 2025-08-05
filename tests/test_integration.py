import subprocess
import os
import json

import numpy as np
import emfile

import pytest

def test_gapstop(test_data):

    wdir  = test_data.path
    specs = test_data.specs
    params = wdir / "tm_param.star"
    
    cmd = ["gapstop", "run_tm", "--no-multi-process", str(params)]

    r = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False
    )

    # skip check returncode due to some messages from OpenMPI and jax in stderr
    assert r.returncode == 0

    scores = emfile.read(wdir / "outputs" / "scores_0_10.em")[1]
    angles = emfile.read(wdir / "outputs" / "angles_0_10.em")[1]

    ref_coords  = np.array(specs["part_coords"])
    ref_angles  = np.array(specs["part_angles"])

    # get len(ref_coords) maxima, i.e., coordinates thereof
    max_coords = []
    for i in range(len(ref_coords)):
        mx = np.array(np.unravel_index(np.argmax(scores), scores.shape))
        scores[mx[0]-1:mx[0]+2, mx[1]-1:mx[1]+2, mx[2]-1:mx[2]+2] = 0.0
        max_coords.append(np.array(mx))
    max_coords = np.array(max_coords)

    # sort by first column
    ref_coords = ref_coords[np.argsort(ref_coords[:,0])]
    ref_angles = ref_angles[np.argsort(ref_coords[:,0])]
    max_coords = max_coords[np.argsort(max_coords[:,0])]
    max_angles = angles[max_coords[:,0], max_coords[:,1], max_coords[:,2]]

    for mx in max_coords:
        ang = angles[mx[0]-1:mx[0]+2, mx[1]-1:mx[1]+2, mx[2]-1:mx[2]+2]
        print(mx)
        print(ang)


    assert np.all(np.abs(ref_coords - max_coords) <= 1)
    assert np.all(np.abs(ref_angles - max_angles) == 0)

def test_restart(request, test_data_mini):
    """test restart."""
    # test data
    td = test_data_mini
    wdir  = test_data_mini.path
    params = wdir / "tm_param.star"
    
    cmd = [
        "gapstop",
        "run_tm",
        "-n",
        "5",
        "--no-cleanup",
        "--no-multi-process",
        "--random-seed",
        "42",
        str(params)
    ]

    r = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False
    )
    assert r.returncode == 0

    # remember results
    scores = emfile.read(wdir / "outputs" / "scores_0_10.em")[1]
    angles = emfile.read(wdir / "outputs" / "angles_0_10.em")[1]

    # mock missing tiles
    queuename = wdir / "outputs" / "queue_0"
    with open(queuename, "r") as fp:
        queue = json.load(fp)
    queue["finished"] = 0b11000
    with open(queuename, "w") as fp:
        json.dump(queue, fp)
    os.remove(wdir / "outputs/maps_0/scores/0.npz")
    os.remove(wdir / "outputs/maps_0/scores/1.npz")
    os.remove(wdir / "outputs/maps_0/scores/2.npz")

    # restart
    cmd = [
        "gapstop",
        "run_tm",
        "-n",
        "5",
        "--restart",
        "--no-multi-process",
        "--random-seed",
        "42",
        str(params)
    ]

    r = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False
    )
    assert r.returncode == 0

    scores_re = emfile.read(wdir / "outputs" / "scores_0_10.em")[1]
    angles_re = emfile.read(wdir / "outputs" / "angles_0_10.em")[1]

    assert np.all(scores == scores_re)
    assert np.all(angles == angles_re)
