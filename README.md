# Stopgap python

Port of the stopgap-matlab to python.

## Installation

```bash
git clone https://gitlab.mpcdf.mpg.de/bturo/sg_tm_gpu.git
pip install sg_tm_gpu/
```

Consider installation with `--user` or using a virtual environment.

### Usage

Run preprocessing:

```bash
sg_tm -r <rootdir> -p <param_name> -n <num_tiles> \
      --preprocess --random-seed <random_seed_file>
```

This step will eventually not be necessary anylonger once the preprocessing
is fully available from python. For the moment it is necessary to have 
a running matlab session shared with the name 'foo' and the path to the matlab
source files exposed via the environment variable 'SGROOT'.

Run template matching:

```bash
sg_tm -r <rootdir> -p <param_name> -n <num_tiles> \
      --random-seed <random_seed_file>
```
