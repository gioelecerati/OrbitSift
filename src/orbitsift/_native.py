"""Optional compiled kernels (the ``orbitsift-native`` Rust extension, see native/README.md).

``lib`` is the extension module, or None when it is not installed (or ORBITSIFT_NATIVE=0): every caller
then runs its numpy code, which gives the same results. An extension older than 0.1.1 (it has the hyperbolic Kepler
bug fixed in 0.1.1, and no ``stack_scan``) is not used: a warning says to rebuild it.
"""
import os
import warnings

MIN_VERSION = (0, 1, 1)


def _usable(m):
    from importlib.metadata import PackageNotFoundError, version
    try:
        v = version("orbitsift-native")
    except PackageNotFoundError:
        v = getattr(m, "__version__", "0")
    try:
        old = tuple(int(x) for x in v.split(".")[:3]) < MIN_VERSION
    except ValueError:
        old = True
    if old or not hasattr(m, "stack_scan"):
        warnings.warn(f"orbitsift-native {v} is older than {'.'.join(map(str, MIN_VERSION))} and is not used (numpy "
                      "instead, same results, slower): rebuild it from this version's source, pip install ./native",
                      RuntimeWarning, stacklevel=3)
        return None
    return m


lib = None
if os.environ.get("ORBITSIFT_NATIVE", "1") != "0":
    try:
        import orbitsift_native as lib
    except ImportError:
        pass
    else:
        lib = _usable(lib)
