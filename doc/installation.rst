.. _installation:

============
Installation
============

GAPSTOP™ can be installled with pip:

.. code-block:: Bash

   pip install "gapstop @ git+https://gitlab.mpcdf.mpg.de/bturo/gapstop_tm.git"

Dependencies
^^^^^^^^^^^^

Beside some python-only dependencies that can be handled automatically by pip,
gapstop explicitly depends on:

* GAPSTOP depends on ``jax`` and ``jaxlib``. Please refer to the
  `jax documentation <https://jax.readthedocs.io/en/latest>`_ for general
  information on the installation of jaxlib with GPU support on your system.
  A CPU-only version of gapstop can be readily installed by specifying the optional ``[cpu]`` dependency, e.g.:

  .. code-block:: Bash

     pip install "gapstop[cpu] @ git+https://gitlab.mpcdf.mpg.de/bturo/gapstop_tm.git"

  For gapstop with cuda-support, please use the ``[cuda12]`` label instead.

