# Stopgap python

Port of the stopgap-matlab to python.

## Installation

```bash
git clone https://gitlab.mpcdf.mpg.de/bturo/sg_tm_gpu.git
pip install sg_tm_gpu/
```

Consider installation with `--user` or using a virtual environment.

### Usage

Since currently the setup of the 'posf' data structure is done with
matlab, it is necessary to expose the path to the matlab source files
via the environment variable 'SGROOT'. Furthermore matlab's python
engine must be installed.

Run template matching:

```bash
sg_tm -r <rootdir> -p <param_name> -n <num_tiles> \
      --random-seed <random_seed_file>
```
