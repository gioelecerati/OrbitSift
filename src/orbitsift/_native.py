"""Optional compiled kernels (the ``orbitsift-native`` Rust extension, see native/README.md).

``lib`` is the extension module, or None when it is not installed (or ORBITSIFT_NATIVE=0): every caller
then runs its numpy code, which gives the same results.
"""
import os

lib = None
if os.environ.get("ORBITSIFT_NATIVE", "1") != "0":
    try:
        import orbitsift_native as lib
    except ImportError:
        pass
