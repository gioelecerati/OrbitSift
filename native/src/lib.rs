//! Compiled kernels for OrbitSift. Each one repeats the numpy code of the function it replaces operation
//! by operation (same order, same libm calls, no fused multiply-add), so it gives the same bits wherever
//! numpy's element-wise math is the platform libm (checked by the OrbitSift tests).

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::hint::black_box; // keeps LLVM from fusing sin and cos into __sincos_stret (not bit-equal to libm sin, cos)

const C_AU_D: f64 = 173.1446326742403; // orbit.C_AU_D
const PAR_MIN: usize = 1 << 14; // elements below which threads cost more than they save

extern "C" {
    fn pow(x: f64, y: f64) -> f64; // numpy's x ** 3 is libm pow (x ** 2 is x * x)
}

#[inline]
fn cube(x: f64) -> f64 {
    unsafe { pow(x, 3.0) }
}

/// Per-state constants of orbit.kepler.
#[derive(Clone, Copy)]
struct St {
    x: [f64; 3],
    v: [f64; 3],
    r0: f64,
    al: f64,
    a1: f64,
    a2: f64,
}

fn states(x0: &[f64], v0: &[f64], gm: f64) -> Vec<St> {
    let sq = gm.sqrt();
    x0.chunks_exact(3)
        .zip(v0.chunks_exact(3))
        .map(|(x, v)| {
            let r0 = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]).sqrt();
            let vr0 = ((x[0] * v[0] + x[1] * v[1]) + x[2] * v[2]) / r0;
            let al = 2.0 / r0 - ((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]) / gm;
            St { x: [x[0], x[1], x[2]], v: [v[0], v[1], v[2]], r0, al, a1: r0 * vr0 / sq, a2: 1.0 - al * r0 }
        })
        .collect()
}

/// One Newton step of the universal-variable Kepler equation: chi -> (new chi, C, S, |step|).
#[inline]
fn newton(s: &St, c: f64, a3: f64) -> (f64, f64, f64, f64) {
    let z = s.al * (c * c);
    let zs = z.abs().sqrt() + 1e-30;
    let (cz, sz) = if z > 1e-8 {
        ((1.0 - zs.cos()) / (zs * zs), (zs - black_box(zs).sin()) / cube(zs))
    } else if z < -1e-8 {
        ((zs.cosh() - 1.0) / (zs * zs), (zs.sinh() - zs) / cube(zs))
    } else {
        (0.5, 1.0 / 6.0)
    };
    let f = ((s.a1 * (c * c) * cz + s.a2 * cube(c) * sz) + s.r0 * c) - a3;
    let df = (s.a1 * c * (1.0 - z * sz) + s.a2 * (c * c) * cz) + s.r0;
    let step = f / df;
    (c - step, cz, sz, step.abs())
}

/// orbit.kepler: positions (k*m*3) of k states at dt (k*m). rows: each state stops on its own.
fn kepler(st: &[St], dt: &[f64], m: usize, gm: f64, rows: bool) -> Vec<f64> {
    let sq = gm.sqrt();
    let n = dt.len();
    let a3: Vec<f64> = dt.iter().map(|&d| sq * d).collect();
    let mut chi: Vec<f64> = (0..n)
        .map(|i| {
            let s = &st[i / m];
            if s.al > 0.0 { sq * s.al.abs() * dt[i] } else { sq * dt[i] / s.r0 }
        })
        .collect();
    let mut cc = vec![0.0; n];
    let mut ss = vec![0.0; n];
    let par = n >= PAR_MIN;
    if rows {
        let row = |(r, ((ch, cz), sz)): (usize, ((&mut [f64], &mut [f64]), &mut [f64]))| {
            let a = &a3[r * m..(r + 1) * m];
            for _ in 0..50 {
                let mut mx = f64::NAN;
                for j in 0..m {
                    let (c, c1, s1, st_) = newton(&st[r], ch[j], a[j]);
                    ch[j] = c;
                    cz[j] = c1;
                    sz[j] = s1;
                    mx = mx.max(st_); // NaN-ignoring, as np.fmax.reduce
                }
                if mx < 1e-11 {
                    break;
                }
            }
        };
        if par {
            chi.par_chunks_mut(m).zip(cc.par_chunks_mut(m)).zip(ss.par_chunks_mut(m)).enumerate().for_each(row);
        } else {
            chi.chunks_mut(m).zip(cc.chunks_mut(m)).zip(ss.chunks_mut(m)).enumerate().for_each(row);
        }
    } else {
        for _ in 0..50 {
            let one = |(i, ((c, cz), sz)): (usize, ((&mut f64, &mut f64), &mut f64))| {
                let (c1, c2, s2, st_) = newton(&st[i / m], *c, a3[i]);
                *c = c1;
                *cz = c2;
                *sz = s2;
                st_
            };
            let mx = if par {
                chi.par_iter_mut().zip(cc.par_iter_mut()).zip(ss.par_iter_mut()).enumerate().map(one)
                    .reduce(|| f64::NAN, f64::max)
            } else {
                chi.iter_mut().zip(cc.iter_mut()).zip(ss.iter_mut()).enumerate().map(one).fold(f64::NAN, f64::max)
            };
            if mx < 1e-11 {
                break; // np.nanmax(|step|) < 1e-11 (all NaN: keep going)
            }
        }
    }
    let mut pos = vec![0.0; 3 * n];
    let fill = |(i, p): (usize, &mut [f64])| {
        let s = &st[i / m];
        let f = 1.0 - chi[i] * chi[i] / s.r0 * cc[i];
        let g = dt[i] - cube(chi[i]) / sq * ss[i];
        for d in 0..3 {
            p[d] = f * s.x[d] + g * s.v[d];
        }
    };
    if par {
        pos.par_chunks_mut(3).enumerate().for_each(fill);
    } else {
        pos.chunks_mut(3).enumerate().for_each(fill);
    }
    pos
}

/// numpy's x % 360 (floor remainder, +0 for exact multiples).
#[inline]
fn mod360(a: f64) -> f64 {
    let m = a % 360.0;
    if m != 0.0 {
        if m < 0.0 { m + 360.0 } else { m }
    } else {
        0.0
    }
}

/// orbit.radec: three light-time iterations of kepler, then RA, Dec [deg] (k*m each).
fn radec(st: &[St], t0: f64, jd: &[f64], obs: &[f64], gm: f64, rows: bool) -> (Vec<f64>, Vec<f64>) {
    let (k, m) = (st.len(), jd.len());
    let base: Vec<f64> = jd.iter().map(|&t| t - t0).collect();
    let mut lt = vec![0.0; k * m];
    let mut p = Vec::new();
    let mut d = vec![0.0; k * m];
    for _ in 0..3 {
        let dt: Vec<f64> = (0..k * m).map(|i| base[i % m] - lt[i]).collect();
        p = kepler(st, &dt, m, gm, rows);
        for i in 0..k * m {
            let o = &obs[3 * (i % m)..3 * (i % m) + 3];
            for c in 0..3 {
                p[3 * i + c] -= o[c];
            }
            let q = &p[3 * i..3 * i + 3];
            d[i] = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]).sqrt();
            lt[i] = d[i] / C_AU_D;
        }
    }
    let deg = 180.0 / std::f64::consts::PI;
    let ra = (0..k * m).map(|i| mod360(p[3 * i + 1].atan2(p[3 * i]) * deg)).collect();
    let de = (0..k * m).map(|i| (p[3 * i + 2] / d[i]).asin() * deg).collect();
    (ra, de)
}

#[pyfunction(name = "kepler")]
fn py_kepler<'py>(
    py: Python<'py>,
    x0: PyReadonlyArray2<'py, f64>,
    v0: PyReadonlyArray2<'py, f64>,
    dt: PyReadonlyArray2<'py, f64>,
    gm: f64,
    rows: bool,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (k, m) = (dt.shape()[0], dt.shape()[1]);
    let (x, v, t) = (x0.as_slice()?.to_vec(), v0.as_slice()?.to_vec(), dt.as_slice()?.to_vec());
    let pos = py.detach(|| kepler(&states(&x, &v, gm), &t, m, gm, rows));
    Ok(Array3::from_shape_vec((k, m, 3), pos).unwrap().into_pyarray(py))
}

#[pyfunction(name = "radec")]
fn py_radec<'py>(
    py: Python<'py>,
    x0: PyReadonlyArray2<'py, f64>,
    v0: PyReadonlyArray2<'py, f64>,
    t0: f64,
    jd: PyReadonlyArray1<'py, f64>,
    obs: PyReadonlyArray2<'py, f64>,
    gm: f64,
    rows: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let (k, m) = (x0.shape()[0], jd.shape()[0]);
    let (x, v, t, o) = (x0.as_slice()?.to_vec(), v0.as_slice()?.to_vec(), jd.as_slice()?.to_vec(), obs.as_slice()?.to_vec());
    let (ra, de) = py.detach(|| radec(&states(&x, &v, gm), t0, &t, &o, gm, rows));
    Ok((
        Array2::from_shape_vec((k, m), ra).unwrap().into_pyarray(py),
        Array2::from_shape_vec((k, m), de).unwrap().into_pyarray(py),
    ))
}

#[inline]
fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// orbit.Arc.state: sky offsets q, distance r, radial velocity vr -> (x0, v0).
#[pyfunction(name = "arc_state")]
#[allow(clippy::too_many_arguments)]
fn py_arc_state<'py>(
    py: Python<'py>,
    ra0: f64,
    dec0: f64,
    o0: [f64; 3],
    pole: [f64; 3],
    q: [f64; 4],
    r: f64,
    vr: f64,
) -> (Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray1<f64>>) {
    let rad = std::f64::consts::PI / 180.0;
    let ra = (ra0 + q[0] / 3600.0 / (dec0 * rad).cos()) * rad;
    let de = (dec0 + q[1] / 3600.0) * rad;
    let l = [de.cos() * ra.cos(), de.cos() * black_box(ra).sin(), black_box(de).sin()];
    let b = dot(&o0, &l);
    let s = -b + ((b * b - dot(&o0, &o0)) + r * r).sqrt();
    let x0 = [o0[0] + s * l[0], o0[1] + s * l[1], o0[2] + s * l[2]];
    let xh = [x0[0] / r, x0[1] / r, x0[2] / r];
    let mut e1 = cross(&pole, &xh);
    let n = dot(&e1, &e1).sqrt();
    e1 = [e1[0] / n, e1[1] / n, e1[2] / n];
    let e2 = cross(&xh, &e1);
    let v0: Vec<f64> = (0..3).map(|i| ((vr * xh[i] + q[2] * e1[i]) + q[3] * e2[i]) / 1e3).collect();
    (numpy::PyArray1::from_slice(py, &x0), numpy::PyArray1::from_vec(py, v0))
}

/// Body of a simple CSV (no quotes; header already removed) -> (strings of column sc, "any of flag_cols
/// non-empty" per row, float_cols as (rows, len) with nan for empty), as catalog.orphan_arrays parses it
/// with csv.reader + float(). None (fall back to Python) on quotes or a field Rust cannot parse.
#[pyfunction(name = "csv_columns")]
fn py_csv_columns<'py>(
    py: Python<'py>,
    data: &[u8],
    sc: usize,
    flag_cols: Vec<usize>,
    float_cols: Vec<usize>,
) -> PyResult<Option<(Vec<String>, Bound<'py, numpy::PyArray1<bool>>, Bound<'py, PyArray2<f64>>)>> {
    if data.contains(&b'"') {
        return Ok(None);
    }
    let txt = match std::str::from_utf8(data) {
        Ok(t) => t,
        Err(_) => return Ok(None),
    };
    let (mut ids, mut flags, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    let mut f: Vec<&str> = Vec::new();
    for line in txt.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            continue; // csv.reader gives [] for a blank line, which is skipped
        }
        f.clear();
        f.extend(line.split(','));
        let get = |k: usize| if k < f.len() { f[k] } else { "" }; // short rows: missing fields empty
        ids.push(get(sc).to_string());
        flags.push(flag_cols.iter().any(|&k| !get(k).is_empty()));
        for &k in &float_cols {
            let x = get(k);
            vals.push(if x.is_empty() {
                f64::NAN
            } else {
                match x.parse::<f64>() {
                    Ok(v) => v,
                    Err(_) => return Ok(None),
                }
            });
        }
    }
    let n = ids.len();
    Ok(Some((
        ids,
        numpy::PyArray1::from_vec(py, flags),
        Array2::from_shape_vec((n, float_cols.len()), vals).unwrap().into_pyarray(py),
    )))
}

#[pymodule]
fn orbitsift_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_kepler, m)?)?;
    m.add_function(wrap_pyfunction!(py_radec, m)?)?;
    m.add_function(wrap_pyfunction!(py_arc_state, m)?)?;
    m.add_function(wrap_pyfunction!(py_csv_columns, m)?)?;
    Ok(())
}
