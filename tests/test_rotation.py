import numpy as np

from pygsg.rotation import rot3, rotate_volume

from conftest import _rotate

def test_rot3():
    """Test 3d rotations by euler angles."""

    # dummy image
    a = np.ones((100,100,100))
    a[30:60,30:60,30:60] = 2.0

    # rotation
    angles = np.array([10.,10.,20.])
    center = np.array([0,0,0])

    ra = rot3(a.astype(np.float32), angles, center.astype(np.float32))

    #print("{:.10f}".format(np.linalg.norm(ra)))
    assert np.abs(np.linalg.norm(ra) - 851.1533203125) < 1.0e-8

def test_center():
    """Test with center."""

    a = np.zeros((5,5,5))
    a[1:4,1:4,1:4] = 1.0
    angles = np.array([0,90,0])

    ra = rotate_volume(a, angles)

    assert np.allclose(np.sum(ra), 27.0)

def test_check_against_scipy():

    a = np.zeros((40,40,40), dtype=np.float32)
    a[10:-10,10:-10,10:-10] = 1.0

    euler = np.array([45,20,36])

    b = _rotate(a, euler[np.array([0,2,1])], 1).astype(np.float32)
    c = rotate_volume(a, euler)

    assert np.linalg.norm(b-c) < 1.0e-4
