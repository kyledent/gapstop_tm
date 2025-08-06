# Changelog

## [unreleased]

### Added

- enable parallelization over angles. This works automatically when more
  GPU devices are allocated than there are tiles that need to be processed. In
  that case the angles are split into `least_common_multiplier(ngpu,ntiles)`
  sections. Alternatively, the '-e' option can be given to `run_tm` to
  enforce a specific tiling of angles.
- tiles with empty (or almost empty) mask in the tile-core region are
  skipped now. This can be controlled by the input parameter
  `skip\_tile\_frac` indicating the threshold of empty vs non-empty
  pixels below which a tile is skipped. Default is 5%.
- do tile IO asynchronously in the background hiding latency. This reduces
  idle time for GPUs when waiting for results being stored in file.
- opt-in to do profiling using jax.profiler by setting GAPSTOP\_CAPTURE\_PROFILE
  as an environment variable.
- add 'cuda12' dependency label to pull in jax with cuda support.

### Changed

- use jax multi-host support instead of mpi. This fits well with the almost
  embarrassingly parallel setup of gapstop that requires little communication
  and simplifies installation by removing dependencies. By default gapstop now
  expects one process per accelerator device. Multiple devices per process
  are still supported but must be declared by setting the environment variable
  JAX\_LOCAL\_DEVICE\_IDS.

### Fixed

- remove legacy handling of starfiles according to how stopgap does it and
  adjust it to the (standard?) python starfile, that is, don't put an empty
  line in between specification and data.

## [0.3]

### Added

- possibility to restart unfinished runs.

### Changed

- move from precomputed distribution of tiles onto mpi-ranks to a file based
  tile queue. It simplifies restart functionality and will allow a more flexible
  choice of the number of ranks and will simplify running gapstop on non-
  homogeneous systems.
- log files for the individual tasks given in the input parameters are now written
  line-buffered, thus flushed more frequently giving a little more feedback
  than the (potentially buffered) stdio.

### Fixed

- reintroduced the mpi4py.util.pkl5.Intracomm wrapper that has been accidentally
  removed by b3d2fb2a243c6f6adadb73d57717ca93f0b90832>
- corrected package name and version metadata.

## [0.2]

### Added

- CHANGELOG.md.
- test case for the batch\_params functionality.

### Fixed

- use of deprecated pandas api in batch_params.

### Changed

- move temporary storage from parallel hdf5 to simplified tile storage
  removing the dependency on h5py (and the parallel-io feature).
- interpret `noise-corr` parameter as boolean. This removes the capability
  to have more than 1 noise-corr iteration but can result in significant
  speedup.

## [0.1]

initial release.
