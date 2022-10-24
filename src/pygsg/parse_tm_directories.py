from .check_param import check_param


def parse_tm_directories(p, o, s):
    d_fields = ['tempdir', 'inputdir', 'outputdir']

    n_dir = len(d_fields)

    for i in range(n_dir):
        if check_param(p, d_fields[i]):
            setattr(o, d_fields[i], getattr(p, d_fields[i]))
        else:
            setattr(o, d_fields[i], getattr(s, d_fields[i]))