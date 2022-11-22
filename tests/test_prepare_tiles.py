import numpy as np
import pytest

from pygsg.prepare_tiles_tm import prepare_tiles_tm

T = 2
N = 100

def _sin(x):
    return np.sin(x*2*np.pi)

def _filter(cutoff_freq):
    """Sinc filter in frequency domain."""
    filt  = np.zeros((N,N,N))
    freqs = np.fft.fftfreq(N, d=T/N)
    idx = np.abs(freqs) < cutoff_freq      #1d
    idx = idx[:,None,None]*idx[:,None]*idx #3d
    filt[idx] = 1.0
    return filt

def _signal(r, freqs=[2,10]):
    """Signal on a 3d cartesian domain with grid 'r' in each dim."""
    x,y,z = np.meshgrid(r,r,r, indexing="ij")
    v = np.zeros_like(x)
    for f in freqs:
        v += _sin(f*x) + _sin(f*y) + _sin(f*z)
    return v
  
@pytest.fixture(scope="function")
def tile():
    r = np.linspace(0,T,N)
    return _signal(r)

@pytest.fixture(scope="function")
def posf():
    p = {}
    f = {"tile_filt": _filter(5.0)}
    return p,None,None,f

def test_prepare_tile(tile, posf):

    p, _, _, f = posf
    v = prepare_tiles_tm(p, f, tile)

    # check all data is computed
    assert all(k in v for k in ["tile", "ft_tile", "conjTile2", "conjTile2"])

    # exemplarily check fft of 'tile'
    r = np.linspace(0,T,N)
    ref = np.fft.fftn(_signal(r)) * _filter(5.0)
    ref[0,0,0] = 0.0

    ref = np.abs(ref)**2
    sol = np.abs(v["ft_tile"])**2
    assert np.linalg.norm(sol - ref)/np.linalg.norm(ref) < 1.0e-6
