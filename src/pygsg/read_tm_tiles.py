import sys
def read_tm_tiles(p, o, file):

    endian = sys.byteorder
    if endian == 'little':
        sysfor = 'ieee-le'
    else:
        sysfor = 'ieee-be'

    if file == 'tomo':
        fid = open(p.tomo_name, 'r', )


    # TODO: implement read_tm_tiles
    raise NotImplementedError