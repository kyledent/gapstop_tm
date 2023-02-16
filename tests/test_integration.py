import subprocess
import os

import numpy as np
import emfile

from pygsg.matlab_preprocess import connect_matlab

import pytest

if os.getenv('CI_SKIP_MATLAB'):
    pytest.skip("Skipping test that need matlab.", allow_module_level=True)

def test_pygsg(test_data, matlab_src):

    wdir  = test_data.path
    specs = test_data.specs
    
    # due to a bug in gsg_read_tm_param rootdir must end with a "/"
    cmd = ["sg_tm", "-r", str(wdir) + "/", "-p", "tm_param.star"]

    r = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False
    )

    # skip check returncode due to some messages from OpenMPI and jax in stderr
#    assert r.returncode == 0

    scores = emfile.read(wdir / "outputs" / "scores_10.em")[1]
    angles = emfile.read(wdir / "outputs" / "angles_10.em")[1]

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

def test_matlab(test_data, matlab_src):
    """Test original matlab impl."""

    wdir  = test_data.path
    specs = test_data.specs

    eng = connect_matlab()
    rootdir = str(wdir) + "/"
    eng.gsg_template_match(rootdir, "tm_param.star", 1, nargout=0)
    
    # skip check returncode due to some messages from OpenMPI and jax in stderr
#    assert r.returncode == 0

    scores = emfile.read(wdir / "outputs" / "scores_10.em")[1]
    angles = emfile.read(wdir / "outputs" / "angles_10.em")[1]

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
    assert np.all(np.abs(ref_angles - max_angles) == 1)
