def generate_tm_exposure_filter(o, f):
    if hasattr((o.wedgelist, 'crit_exp_param')):
        a, b, c = o.wedgelist[f.wedge_idx].crit_exp_param[:3]
    else:
        a = 0.245
        b = -1.665
        c = 2.81

    return f