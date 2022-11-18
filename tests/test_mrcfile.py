import numpy as np
import mrcfile
import pytest

from pygsg.read_tm_tiles import read_tm_tiles

@pytest.fixture(scope="module")
def mrc_file(tmp_path_factory):
    fname = tmp_path_factory.mktemp("data") / "data.mrc"   
    data = np.arange(125, dtype=np.float32).reshape((5,5,5))
    mrcfile.write(fname, data)
    return fname

@pytest.fixture(scope="function")
def posf(mrc_file):
    p = {}
    p["tomo_name"] = mrc_file
    p["tomo_mask_name"] = mrc_file

    o = {}
    o["procnum"] = 0
    o["tilesize"] = [np.array([3,3,2])]
    o["c"] = {}
    o["c"]["es"] = np.array([[2,2,2]])
    o["c"]["ee"] = np.array([[4,4,3]])
    o["c"]["ts"] = np.array([[1,1,1]])
    o["c"]["te"] = np.array([[3,3,2]])

    return p,o,None,None

def test_read_tile(posf):

    p, o, s, f = posf

    tile = read_tm_tiles(p, o, "tomo")
    result = np.arange(125, dtype=np.float32).reshape((5,5,5)).T[1:4,1:4,1:3]
    assert tile.shape == result.shape 
    assert np.all(tile == result)
