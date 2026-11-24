"""Where MRX writes its runs and finds input files that are not in the repository.

The environment variable ``MRX_DATA`` names one directory outside the repository, shared by the MRX
projects:

- ``$MRX_DATA/data``: input files that are not tracked in git (large wout files, mgrids, GVEC states),
- ``$MRX_DATA/runs/mrx/<experiment>``: the run directories and job logs of this repository,
- ``$MRX_DATA/cache``: compilation caches of the test suite.

:func:`compile_cache` turns on JAX's persistent compilation cache for the scripts, in ``$MRX_COMPILE_CACHE`` or
``~/.cache/mrx/jax``.

Without ``MRX_DATA`` runs go to ``outputs`` in the working directory and input files are read from the
path as given.
"""
import os


def runs_root():
    """The directory that run directories are created in: ``$MRX_DATA/runs/mrx`` if ``MRX_DATA`` is set,
    ``outputs`` in the working directory otherwise."""
    root = os.environ.get("MRX_DATA")
    return os.path.join(root, "runs", "mrx") if root else "outputs"


def data_file(path):
    """The input file ``path``. If it does not exist and ``MRX_DATA`` is set, the file of the same name
    in ``$MRX_DATA/data`` is returned when that one exists."""
    root = os.environ.get("MRX_DATA")
    if root and not os.path.exists(path):
        shared = os.path.join(root, "data", os.path.basename(path))
        if os.path.exists(shared):
            return shared
    return path


def compile_cache():
    """Turn on JAX's persistent compilation cache and return its directory, or ``None`` if it is off.

    Every compiled program is stored on disk, keyed by its HLO, the compiler and the device, so a later run of the same
    discretisation loads it instead of compiling. A stale entry costs only a compile. The directory is
    ``$MRX_COMPILE_CACHE``, unset ``~/.cache/mrx/jax``. An empty ``MRX_COMPILE_CACHE`` turns the cache off. Every
    program is cached, whatever its size or compile time. Call it before the first compile. On the paper's runs a warm
    cache cut the setup of fixed-boundary runs from 7-16 to 2-7 minutes (2026-11-24). A cached program computes what
    the compiled one computes: on li383 (24,32,16) two cold runs on an H200 differ by as much as a cold and a warm one,
    the run-to-run spread of the GPU's reductions."""
    path = os.environ.get("MRX_COMPILE_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "mrx", "jax"))
    if not path:
        return None
    import jax
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    return path
