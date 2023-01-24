import numpy as np
import time

def store_random_seed(o):
    print('Generating random seed !!!')

    np.random.seed(seed=int(time.time()))
    o.rseed = np.random.randint(2**32)