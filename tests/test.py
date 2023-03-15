import starfile as star
import emfile as em
import numpy as np
import sys

# Modify the path here
sys.path.append('<<!!!Path!!!>>/sg_tm_gpu/src')

from pygsg import generate_tm_wedgemask_slices

tile_bin_wedge = em.read('tests/tile_wedge.em')
bin_wedge = em.read('tests/tmpl_wedge.em')

tilt_angle = np.array([-60.01, -57.01, -54.01, -51.01, -48.01, -45.01, -42.01, -39.01, -36.01, -33.01, -30.01, -27.01, -24.01, -21.01, -18.01, -15.01, -12.01, -9.01, -6.01, -3.01, 0, 2.99, 5.99, 8.99, 11.99, 14.98, 17.98, 20.98, 23.98, 26.98, 29.98, 32.98, 35.98, 38.98, 41.98, 44.99, 47.98, 50.98, 53.98, 56.97, 59.98])

class Dummy:
    pass

f = Dummy()
o = Dummy()

o.tmpl_size = 72
o.tilesize = np.array([160, 160, 116])
o.tmpl_bpf = em.read('tests/tmpl_bpf.em')[1].transpose(2,1,0)

#FIXME: em reads this file strangely

f.wedge_idx = 111

o.wedgelist = {f.wedge_idx: Dummy()}
o.wedgelist[f.wedge_idx].tilt_angle = tilt_angle

generate_tm_wedgemask_slices(o, f)