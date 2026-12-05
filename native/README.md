# orbitsift-native

Optional compiled kernels for OrbitSift (Rust, PyO3). Without them OrbitSift runs its numpy code; with
them `orbit.kepler`, `orbit.radec`, `orbit.Arc.state` (and so `predict`, every orbit fit, `sample`,
`vet`'s Kepler test, precovery coverage and refits), the mid-night seed search of `link.link`, the
orphan-tile CSV parser of `catalog.orphan_arrays` and the anchor linker of `dense.link` (`link --mode dense`) run in
Rust: ~60x faster per small call, threaded for large clouds.

The kernels repeat the numpy operations in the same order with the same libm calls and no fused
multiply-add, so results are bit-identical where numpy's element-wise math is the platform libm (macOS
arm64, checked by `tests/test_fast_paths.py`); elsewhere (e.g. numpy built with SVML on x86) they agree
to a few ulp, and a fitted state, which iterates on them, to ~1e-8 relative (measured on Linux x86-64: same links, same
rows, states within 3.2e-8; 29 Nov 2026). The seed search uses the kd-tree rule dx^2 + dy^2 <= tol^2; scipy's tree can decide
otherwise within ~1e-15 of tol through its node bounds, so a night pair with any distance within 1e-9
(relative) of tol is redone with scipy (never happened on the benchmark tiles).

`dense_link` (`src/dense.rs`) is the survey's own linker core, `dlcore`, with its input and output changed and six exact
speed-ups (S1-S6 in the source); it returns the links of that binary bit for bit, in the same order (`tests/test_dense.py`), and `dense._link_py` is the same algorithm in
Python, equal to float rounding (`dense.RTOL`) and several hundred times slower on seed-rich tiles.

Build and install from source (needs a Rust toolchain):

    pip install ./native              # or: cd native && maturin develop --release

`stack_sample`, `stack_scan`, `night_lookup` and `track_nms` (`src/stack.rs`) are the pixel precovery kernels behind
`orbitsift.trackstack`, which needs the extension (no numpy fallback: the numpy reference lives in `tests/test_trackstack.py`).

`ORBITSIFT_NATIVE=0` disables the extension at run time; `RAYON_NUM_THREADS` caps its threads.
