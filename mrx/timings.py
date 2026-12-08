"""The wall times of a run's phases, for the ``timings`` block of the scripts' records (``relax.json``).

A phase is timed by :func:`timed`, which writes ``{"seconds": s, "compile": c}`` into a dict of the record: ``s`` the
wall seconds of the phase, ``c`` the seconds of it that JAX spent tracing, lowering and compiling programs, or loading
them from the persistent compilation cache. The compile seconds come from JAX's own events
(:mod:`jax.monitoring`), whose time spans this module collects from its import on. Nested spans (a program traced
inside another's tracing) count once. All times are seconds since the epoch (``time.time()``), the clock of the
``run.ts`` line stamps of the job scripts, so a phase can be placed on a run's wall time since launch.

The times are taken on the host. JAX dispatches asynchronously, so a phase whose last result is still on the device
when it ends hands that time on to the phase that first waits for it. The scripts end their phases on host values
(a merit, a count) wherever the work allows.
"""
import time
from contextlib import contextmanager

from jax import monitoring

#: The JAX events whose time spans are compilation: tracing to a jaxpr, lowering to MLIR, and the backend's compile or
#: the persistent cache's load (``jax._src.dispatch``).
COMPILE_EVENTS = ("/jax/core/compile/jaxpr_trace_duration", "/jax/core/compile/jaxpr_to_mlir_module_duration",
                  "/jax/core/compile/backend_compile_duration")
_spans = []


def _listen(event, start, end, **kwargs):
    if event in COMPILE_EVENTS:
        _spans.append((start, end))


monitoring.register_event_time_span_listener(_listen)


def compile_seconds(t0, t1):
    """The seconds between the epoch times ``t0`` and ``t1`` that JAX spent compiling: the length of the union of
    the compile events' spans within ``[t0, t1]``."""
    total, reach = 0.0, t0
    for a, b in sorted(_spans):
        a, b = max(a, reach), min(b, t1)
        if b > a:
            total += b - a
            reach = b
    return total


def since(t0):
    """``{"seconds": s, "compile": c}`` from the epoch time ``t0`` until now."""
    t1 = time.time()
    return dict(seconds=t1 - t0, compile=compile_seconds(t0, t1))


@contextmanager
def timed(record, key):
    """Time the block: ``record[key] = {"seconds": s, "compile": c}`` (:func:`since`). The entry is written also if
    the block raises."""
    t0 = time.time()
    try:
        yield
    finally:
        record[key] = since(t0)
