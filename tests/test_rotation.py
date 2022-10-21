import numpy as np

from pygsg.rotation import rot3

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
