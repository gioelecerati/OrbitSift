# orbitsift-native

Optional compiled kernels for OrbitSift (Rust, PyO3). Without them OrbitSift runs its numpy code; with
them `orbit.kepler`, `orbit.radec`, `orbit.Arc.state` (and so `predict`, every orbit fit, `sample`,
`vet`'s Kepler test, precovery coverage and refits) and the orphan-tile CSV parser of
`catalog.orphan_arrays` run in Rust: ~60x faster per small call, threaded for large clouds.

The kernels repeat the numpy operations in the same order with the same libm calls and no fused
multiply-add, so results are bit-identical where numpy's element-wise math is the platform libm (macOS
arm64, checked by `tests/test_fast_paths.py`); elsewhere (e.g. numpy built with SVML on x86) they agree
to a few ulp.

Build and install from source (needs a Rust toolchain):

    pip install ./native              # or: cd native && maturin develop --release

`ORBITSIFT_NATIVE=0` disables the extension at run time; `RAYON_NUM_THREADS` caps its threads.
