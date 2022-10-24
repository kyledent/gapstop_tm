from . import preprocess, stopgap_parallel_tm, stopgap_final_tm


def template_match(rootdir, param_name, n_cores, random_seed):

    p, o, s, f = preprocess(rootdir, param_name, n_cores, random_seed, False)

    for i in range(1, n_cores + 1):

        o['procnum'] = i
        s.nn = f'Node{str(i)}: '

        stopgap_parallel_tm(p, o, s, f)

    stopgap_final_tm(p, s, o)
    print('Template matching finished!')
