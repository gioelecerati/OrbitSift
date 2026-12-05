//! Compiled kernels for OrbitSift. Each one repeats the numpy code of the function it replaces operation
//! by operation (same order, same libm calls, no fused multiply-add), so it gives the same bits wherever
//! numpy's element-wise math is the platform libm (checked by the OrbitSift tests).

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;
mod dense;
mod grow;
mod stack;

use std::hint::black_box; // keeps LLVM from fusing sin and cos into __sincos_stret (not bit-equal to libm sin, cos)

const C_AU_D: f64 = 173.1446326742403; // orbit.C_AU_D
const PAR_MIN: usize = 1 << 14; // elements below which threads cost more than they save

extern "C" {
    fn pow(x: f64, y: f64) -> f64; // numpy's x ** 3 is libm pow (x ** 2 is x * x)
    fn asinh(x: f64) -> f64; // np.arcsinh is libm asinh (Rust's f64::asinh is not)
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

/// orbit._hyp_chi: first guess of chi for al < 0 from the hyperbolic Kepler equation e sinh H - H = M.
fn hyp_chi(s: &St, dt: f64, sq: f64) -> f64 {
    let nal = -s.al;
    let w = nal.sqrt();
    let (a, b) = (s.a2, s.a1 * w); // e cosh H0, e sinh H0
    let e = ((a - b) * (a + b)).sqrt();
    let h0 = unsafe { asinh(b / e) };
    let m = (b - h0) + (sq * (nal * w)) * dt;
    let mut h = unsafe { asinh(m / e) };
    if h.is_finite() {
        for _ in 0..100 {
            let d = ((e * h.sinh() - h) - m) / (e * h.cosh() - 1.0);
            h -= d;
            if d.abs() < 1e-12 {
                break;
            }
        }
    }
    (h - h0) / w
}

/// orbit.kepler: positions (k*m*3) of k states at dt (k*m). rows: each state stops on its own.
fn kepler(st: &[St], dt: &[f64], m: usize, gm: f64, rows: bool) -> Vec<f64> {
    let sq = gm.sqrt();
    let n = dt.len();
    let a3: Vec<f64> = dt.iter().map(|&d| sq * d).collect();
    let mut chi: Vec<f64> = (0..n)
        .map(|i| {
            let s = &st[i / m];
            if s.al > 0.0 {
                sq * s.al.abs() * dt[i]
            } else {
                let h = if s.al < 0.0 { hyp_chi(s, dt[i], sq) } else { f64::NAN };
                if h.is_finite() { h } else { sq * dt[i] / s.r0 }
            }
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

#[inline]
fn np_maximum(x: f64, y: f64) -> f64 {
    if x.is_nan() || x >= y { x } else { y } // np.maximum: NaN propagates
}

/// The mid-night test of link.link for one night pair (A, B): pairs (i, j), for every night C between
/// them (its mean time and detection indices), the detections k of C within tol of the u-line point
/// (dx^2 + dy^2 <= tol^2), then the closed-form gamma and the residual test. Returns npass (per pair,
/// nights with a good hit), the good (pair, k) hits, as the numpy code computes them, and whether some
/// distance came within 1e-9 (relative) of tol: scipy's kd-tree can include or drop such a point through
/// its node bounds, so the caller then reruns the pair with the kd-tree.
#[pyfunction(name = "seed_hits")]
#[allow(clippy::too_many_arguments)]
fn py_seed_hits<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray2<'py, f64>,
    w: PyReadonlyArray2<'py, f64>,
    u: PyReadonlyArray2<'py, f64>,
    t: PyReadonlyArray1<'py, f64>,
    mag: Option<PyReadonlyArray1<'py, f64>>,
    i: PyReadonlyArray1<'py, i64>,
    j: PyReadonlyArray1<'py, i64>,
    mids: Vec<(f64, PyReadonlyArray1<'py, i64>)>,
    tol: f64,
    cell: f64,
    thr0: f64,
    glo: f64,
    ghi: f64,
    dmag: f64,
) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, numpy::PyArray1<i64>>, Bound<'py, numpy::PyArray1<i64>>, bool)> {
    let (th, w, u, t) = (theta.as_slice()?, w.as_slice()?, u.as_slice()?, t.as_slice()?);
    let mag = match &mag { Some(m) => Some(m.as_slice()?), None => None };
    let (i, j) = (i.as_slice()?, j.as_slice()?);
    let tol2 = tol * tol;
    let mut npass = vec![0i64; i.len()];
    let (mut hs, mut hk) = (Vec::new(), Vec::new());
    let mut seen = vec![false; i.len()];
    let mut ambiguous = false;
    for (tc, idx) in &mids {
        let idx = idx.as_slice()?;
        if idx.is_empty() {
            continue;
        }
        let (mut o0, mut o1) = (f64::INFINITY, f64::INFINITY);
        for &k in idx {
            o0 = o0.min(u[2 * k as usize]);
            o1 = o1.min(u[2 * k as usize + 1]);
        }
        // detections of C binned on a grid of cells >= tol (counting sort); a u-line point looks at the
        // 3 x 3 cells around its own, which hold every detection within tol
        let (mut m0, mut m1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &k in idx {
            m0 = m0.max(u[2 * k as usize]);
            m1 = m1.max(u[2 * k as usize + 1]);
        }
        let cl = cell.max((m0 - o0).max(m1 - o1) / 256.0);
        let (nx, ny) = (((m0 - o0) / cl).floor() as i64 + 1, ((m1 - o1) / cl).floor() as i64 + 1);
        let cid = |k: usize| (((u[2 * k] - o0) / cl).floor() as i64 * ny + ((u[2 * k + 1] - o1) / cl).floor() as i64) as usize;
        let mut start = vec![0usize; (nx * ny) as usize + 1];
        for &k in idx {
            start[cid(k as usize) + 1] += 1;
        }
        for c in 0..(nx * ny) as usize {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut pts = vec![0usize; idx.len()];
        for &k in idx {
            let c = cid(k as usize);
            pts[fill[c]] = k as usize;
            fill[c] += 1;
        }
        seen.iter_mut().for_each(|x| *x = false);
        for s in 0..i.len() {
            let (a, b) = (i[s] as usize, j[s] as usize);
            let f = (tc - t[a]) / (t[b] - t[a]);
            let q0 = u[2 * a] + f * (u[2 * b] - u[2 * a]);
            let q1 = u[2 * a + 1] + f * (u[2 * b + 1] - u[2 * a + 1]);
            let (c0, c1) = (((q0 - o0) / cl).floor(), ((q1 - o1) / cl).floor());
            if !(c0 >= -1.0 && c0 <= nx as f64 && c1 >= -1.0 && c1 <= ny as f64) {
                continue; // also NaN
            }
            let (c0, c1) = (c0 as i64, c1 as i64);
            for x in (c0 - 1).max(0)..=(c0 + 1).min(nx - 1) {
                let (y0, y1) = ((c1 - 1).max(0), (c1 + 1).min(ny - 1));
                if y0 > y1 {
                    continue;
                }
                for &k in &pts[start[(x * ny + y0) as usize]..start[(x * ny + y1) as usize + 1]] {
                    let (dx, dy) = (q0 - u[2 * k], q1 - u[2 * k + 1]);
                    let d2 = dx * dx + dy * dy;
                    if (d2 - tol2).abs() <= 1e-9 * tol2 {
                        ambiguous = true; // the kd-tree may decide either way this close to tol: caller redoes the pair
                    }
                    if !(d2 <= tol2) {
                        continue;
                    }
                    let r0 = [(th[2 * k] - th[2 * a]) - f * (th[2 * b] - th[2 * a]),
                              (th[2 * k + 1] - th[2 * a + 1]) - f * (th[2 * b + 1] - th[2 * a + 1])];
                    let r1 = [(w[2 * k] - w[2 * a]) - f * (w[2 * b] - w[2 * a]),
                              (w[2 * k + 1] - w[2 * a + 1]) - f * (w[2 * b + 1] - w[2 * a + 1])];
                    let mut gs = -(r0[0] * r1[0] + r0[1] * r1[1]) / np_maximum(r1[0] * r1[0] + r1[1] * r1[1], 1e-30);
                    if !gs.is_nan() {
                        gs = np_maximum(gs, glo);
                        gs = if gs <= ghi { gs } else { ghi };
                    }
                    let (e0, e1) = (r0[0] + gs * r1[0], r0[1] + gs * r1[1]);
                    let res = (e0 * e0 + e1 * e1).sqrt();
                    let mut good = res < thr0 * ((1.0 + f * f) + (1.0 - f) * (1.0 - f)).sqrt();
                    if let Some(m) = mag {
                        good &= (m[k] - m[a]).abs() < dmag;
                    }
                    if good {
                        hs.push(s as i64);
                        hk.push(k as i64);
                        if !seen[s] {
                            seen[s] = true;
                            npass[s] += 1;
                        }
                    }
                }
            }
        }
    }
    Ok((numpy::PyArray1::from_vec(py, npass), numpy::PyArray1::from_vec(py, hs), numpy::PyArray1::from_vec(py, hk), ambiguous))
}

/// One night's detections binned on a square grid (counting sort), cells >= the query radius.
struct Grid {
    o0: f64,
    o1: f64,
    cl: f64,
    nx: i64,
    ny: i64,
    start: Vec<usize>,
    pts: Vec<usize>,
}

/// The extension candidate search of link.link: for a predicted position q on night n, the detections of n
/// within r of q (dx^2 + dy^2 <= r^2), with |mag - med| < dmag, nearest first (np.linalg.norm distances), at most
/// kmax. A query whose answer could differ from the numpy code (a distance within 1e-9 relative of r, where
/// scipy's kd-tree may decide either way, or two equal distances among the first kmax + 1, where the unstable
/// np.argsort may order them differently) gets count -1: the caller then runs the numpy code for it.
#[pyclass(name = "NightGrid")]
struct NightGrid {
    th: Vec<f64>,
    mag: Option<Vec<f64>>,
    g: Vec<Grid>,
    r: f64,
}

#[pymethods]
impl NightGrid {
    #[new]
    #[pyo3(signature = (theta, mag, groups, r))]
    fn new(theta: PyReadonlyArray2<'_, f64>, mag: Option<PyReadonlyArray1<'_, f64>>, groups: Vec<PyReadonlyArray1<'_, i64>>, r: f64) -> PyResult<Self> {
        let th = theta.as_slice()?.to_vec();
        let mag = match &mag { Some(m) => Some(m.as_slice()?.to_vec()), None => None };
        let mut g = Vec::with_capacity(groups.len());
        for idx in &groups {
            let idx = idx.as_slice()?;
            let (mut o0, mut o1, mut m0, mut m1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &k in idx {
                let k = k as usize;
                o0 = o0.min(th[2 * k]); o1 = o1.min(th[2 * k + 1]);
                m0 = m0.max(th[2 * k]); m1 = m1.max(th[2 * k + 1]);
            }
            if idx.is_empty() {
                g.push(Grid { o0: 0.0, o1: 0.0, cl: 1.0, nx: 0, ny: 0, start: vec![0], pts: vec![] });
                continue;
            }
            let cl = r.max((m0 - o0).max(m1 - o1) / 512.0) * 1.001;
            let (nx, ny) = (((m0 - o0) / cl).floor() as i64 + 1, ((m1 - o1) / cl).floor() as i64 + 1);
            let cid = |k: usize| (((th[2 * k] - o0) / cl).floor() as i64 * ny + ((th[2 * k + 1] - o1) / cl).floor() as i64) as usize;
            let mut start = vec![0usize; (nx * ny) as usize + 1];
            for &k in idx { start[cid(k as usize) + 1] += 1; }
            for c in 0..(nx * ny) as usize { start[c + 1] += start[c]; }
            let mut fill = start.clone();
            let mut pts = vec![0usize; idx.len()];
            for &k in idx {
                let c = cid(k as usize);
                pts[fill[c]] = k as usize;
                fill[c] += 1;
            }
            g.push(Grid { o0, o1, cl, nx, ny, start, pts });
        }
        Ok(NightGrid { th, mag, g, r })
    }

    /// qs (m, 2) predicted positions, gid (m,) night positions in ``groups`` -> (flat indices, count per query).
    #[pyo3(signature = (qs, gid, med, dmag, kmax))]
    fn cands<'py>(&self, py: Python<'py>, qs: PyReadonlyArray2<'py, f64>, gid: PyReadonlyArray1<'py, i64>, med: Option<f64>, dmag: f64,
                  kmax: usize) -> PyResult<(Bound<'py, numpy::PyArray1<i64>>, Bound<'py, numpy::PyArray1<i64>>)> {
        let (q, gid) = (qs.as_slice()?, gid.as_slice()?);
        let r2 = self.r * self.r;
        let (mut flat, mut cnt) = (Vec::new(), Vec::with_capacity(gid.len()));
        let mut c: Vec<(f64, usize)> = Vec::new();
        for (s, &n) in gid.iter().enumerate() {
            let gr = &self.g[n as usize];
            let (q0, q1) = (q[2 * s], q[2 * s + 1]);
            c.clear();
            let mut amb = false;
            let (c0, c1) = (((q0 - gr.o0) / gr.cl).floor(), ((q1 - gr.o1) / gr.cl).floor());
            if gr.nx > 0 && c0 >= -1.0 && c0 <= gr.nx as f64 && c1 >= -1.0 && c1 <= gr.ny as f64 {
                let (c0, c1) = (c0 as i64, c1 as i64);
                for x in (c0 - 1).max(0)..=(c0 + 1).min(gr.nx - 1) {
                    let (y0, y1) = ((c1 - 1).max(0), (c1 + 1).min(gr.ny - 1));
                    if y0 > y1 { continue; }
                    for &k in &gr.pts[gr.start[(x * gr.ny + y0) as usize]..gr.start[(x * gr.ny + y1) as usize + 1]] {
                        let (dx, dy) = (self.th[2 * k] - q0, self.th[2 * k + 1] - q1);
                        let d2 = dx * dx + dy * dy;
                        if (d2 - r2).abs() <= 1e-9 * r2 { amb = true; }
                        if !(d2 <= r2) { continue; }
                        if let (Some(m), Some(md)) = (&self.mag, med) {
                            if !((m[k] - md).abs() < dmag) { continue; }
                        }
                        c.push((d2.sqrt(), k));
                    }
                }
            } else if !(c0 == c0 && c1 == c1) {
                amb = true; // NaN prediction: let numpy decide
            }
            c.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let m = c.len().min(kmax);
            if c.len() > 1 && (0..(m + 1).min(c.len()) - 1).any(|z| c[z].0 == c[z + 1].0) { amb = true; }
            if amb { cnt.push(-1); continue; }
            cnt.push(m as i64);
            flat.extend(c[..m].iter().map(|x| x.1 as i64));
        }
        Ok((numpy::PyArray1::from_vec(py, flat), numpy::PyArray1::from_vec(py, cnt)))
    }
}

/// dense.link: the anchor linker on prepared rows and exposures (see dense.rs).
#[pyfunction(name = "dense_link")]
fn py_dense_link(py: Python<'_>, rows: Vec<PyReadonlyArray1<'_, f64>>, irows: Vec<PyReadonlyArray1<'_, i32>>, exps: Vec<PyReadonlyArray1<'_, f64>>,
                 enight: PyReadonlyArray1<'_, i32>, nn: usize, par: Vec<f64>) -> PyResult<(Vec<dense::Out>, Vec<u64>)> {
    let f = |v: &[PyReadonlyArray1<'_, f64>]| -> PyResult<Vec<Vec<f64>>> { v.iter().map(|a| Ok(a.as_slice()?.to_vec())).collect() };
    let (r, e) = (f(&rows)?, f(&exps)?);
    let ri = irows.iter().map(|a| Ok(a.as_slice()?.to_vec())).collect::<PyResult<Vec<Vec<i32>>>>()?;
    let en = enight.as_slice()?.to_vec();
    if r.len() != 8 || ri.len() != 3 || e.len() != 7 || par.len() != 24 {
        return Err(pyo3::exceptions::PyValueError::new_err("dense_link: 8 + 3 row arrays, 7 exposure arrays, 24 parameters"));
    }
    let n = r[0].len();
    if r.iter().any(|a| a.len() != n) || ri.iter().any(|a| a.len() != n) || e.iter().any(|a| a.len() != en.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err("dense_link: arrays of different lengths"));
    }
    py.detach(|| dense::run(r, ri, e, en, nn, &par)).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// growth.run: the multi-year growth stage on catalogue rows and seeds (see grow.rs).
#[pyfunction(name = "grow")]
#[allow(clippy::too_many_arguments)]
fn py_grow(py: Python<'_>, rows: Vec<PyReadonlyArray1<'_, f64>>, irows: Vec<PyReadonlyArray1<'_, i32>>, nn: usize, soff: PyReadonlyArray1<'_, u64>,
           srow: PyReadonlyArray1<'_, i32>, sg: PyReadonlyArray1<'_, f64>, sgd: PyReadonlyArray1<'_, f64>, par: Vec<f64>, et0: f64, edt: f64,
           ep: PyReadonlyArray1<'_, f64>, ev: PyReadonlyArray1<'_, f64>, threads: usize) -> PyResult<(Vec<grow::Out>, Vec<u64>)> {
    if rows.len() != 5 || irows.len() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("grow: 5 float row arrays (ra, dec, t, sig, v), 3 int (night, exp, lvl)"));
    }
    let r = rows.iter().map(|a| a.as_slice()).collect::<Result<Vec<_>, _>>()?;
    let ri = irows.iter().map(|a| a.as_slice()).collect::<Result<Vec<_>, _>>()?;
    let (soff, srow, sg, sgd, ep, ev) = (soff.as_slice()?, srow.as_slice()?, sg.as_slice()?, sgd.as_slice()?, ep.as_slice()?, ev.as_slice()?);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    py.detach(|| pool.install(|| grow::run(r[0], r[1], r[2], r[3], r[4], ri[0], ri[1], ri[2], nn, soff, srow, sg, sgd, &par, et0, edt, ep, ev)))
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

fn stack_ccds<'a>(z: &'a [PyReadonlyArray2<'a, f32>], s: &'a [PyReadonlyArray2<'a, f32>], x: &'a [PyReadonlyArray1<'a, f64>],
                  y: &'a [PyReadonlyArray1<'a, f64>], exp_of_ccd: &[usize], nexp: usize, shifts: &PyReadonlyArray3<'_, f64>)
                  -> PyResult<(Vec<stack::Ccd<'a>>, Vec<Vec<f64>>)> {
    let bad = |m: &str| Err(pyo3::exceptions::PyValueError::new_err(format!("trackstack: {m}")));
    let nc = z.len();
    if nc == 0 || s.len() != nc || x.len() != nc || y.len() != nc || exp_of_ccd.len() != nc {
        return bad("z, s, x, y, exp_of_ccd: one entry per CCD");
    }
    let n = x[0].len();
    let mut ccds = Vec::with_capacity(nc);
    for c in 0..nc {
        let sh = z[c].shape();
        if s[c].shape() != sh || sh[0] < 4 || sh[1] < 4 || x[c].len() != n || y[c].len() != n || exp_of_ccd[c] >= nexp {
            return bad("map shapes, orbit counts or exposure index");
        }
        ccds.push(stack::Ccd { z: z[c].as_slice()?, s: s[c].as_slice()?, nx: sh[1], ny: sh[0], x: x[c].as_slice()?, y: y[c].as_slice()?, exp: exp_of_ccd[c] });
    }
    let sh = shifts.shape();
    if sh[1] != nc || sh[2] != 2 {
        return bad("shifts must be (K, n_ccd, 2) pixels");
    }
    let flat = shifts.as_slice()?;
    Ok((ccds, flat.chunks(2 * nc).map(|c| c.to_vec()).collect()))
}

/// trackstack: per-exposure (Z, s) of every orbit for K shifts -> (Z, s), each (K, n_exp, n_orbits) float32.
#[pyfunction(name = "stack_sample")]
#[allow(clippy::too_many_arguments)]
fn py_stack_sample<'py>(py: Python<'py>, z: Vec<PyReadonlyArray2<'py, f32>>, s: Vec<PyReadonlyArray2<'py, f32>>, x: Vec<PyReadonlyArray1<'py, f64>>,
                        y: Vec<PyReadonlyArray1<'py, f64>>, exp_of_ccd: Vec<usize>, nexp: usize, shifts: PyReadonlyArray3<'py, f64>)
                        -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>)> {
    let (ccds, d) = stack_ccds(&z, &s, &x, &y, &exp_of_ccd, nexp, &shifts)?;
    let n = ccds[0].x.len();
    let out = py.detach(|| stack::sample_all(&ccds, nexp, &d));
    let k = out.len();
    let (mut zz, mut ss) = (Vec::with_capacity(k * nexp * n), Vec::with_capacity(k * nexp * n));
    for (a, b) in out {
        zz.extend(a);
        ss.extend(b);
    }
    Ok((Array3::from_shape_vec((k, nexp, n), zz).unwrap().into_pyarray(py), Array3::from_shape_vec((k, nexp, n), ss).unwrap().into_pyarray(py)))
}

/// trackstack: best T per family for K shifts -> (T, index, den, n_valid), each (K, n_fam).
#[pyfunction(name = "stack_scan")]
#[allow(clippy::too_many_arguments)]
fn py_stack_scan<'py>(py: Python<'py>, z: Vec<PyReadonlyArray2<'py, f32>>, s: Vec<PyReadonlyArray2<'py, f32>>, x: Vec<PyReadonlyArray1<'py, f64>>,
                      y: Vec<PyReadonlyArray1<'py, f64>>, exp_of_ccd: Vec<usize>, season_of_exp: Vec<u32>, use_exp: Vec<bool>, min_seasons: u32,
                      fam: PyReadonlyArray1<'py, u32>, nfam: usize, shifts: PyReadonlyArray3<'py, f64>)
                      -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u32>>)> {
    let nexp = season_of_exp.len();
    let (ccds, d) = stack_ccds(&z, &s, &x, &y, &exp_of_ccd, nexp, &shifts)?;
    let fam = fam.as_slice()?;
    if use_exp.len() != nexp || fam.len() != ccds[0].x.len() || fam.iter().any(|&f| f as usize >= nfam) || season_of_exp.iter().any(|&e| e >= 64) {
        return Err(pyo3::exceptions::PyValueError::new_err("trackstack: use_exp per exposure, fam per orbit < n_fam, seasons < 64"));
    }
    let r = py.detach(|| stack::scan(&ccds, &season_of_exp, &use_exp, min_seasons, fam, nfam, &d));
    let k = r.len();
    let (mut t, mut j, mut den, mut cnt) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for b in r.iter().flatten() {
        t.push(b.0);
        j.push(b.1);
        den.push(b.2);
        cnt.push(b.3);
    }
    let sh = (k, nfam);
    Ok((Array2::from_shape_vec(sh, t).unwrap().into_pyarray(py), Array2::from_shape_vec(sh, j).unwrap().into_pyarray(py),
        Array2::from_shape_vec(sh, den).unwrap().into_pyarray(py), Array2::from_shape_vec(sh, cnt).unwrap().into_pyarray(py)))
}

/// Night stacks: per night (jd, obs[3], vobs[3], frame[5] = ra0, dec0, th, X0, Y0, offset[2]) as rows of
/// ``nights`` (m, 14); tiles (k, 6) int64, cls (n_cls, 2), nu and be (n_cls, 1024, 1024) float32 per night;
/// pool: optional max-pooled Z maps per night with their (median, sd). Returns nu-or-pooled Z, beta, each
/// (m, n) float32, and the positions (m, n, 4) = grid x, y, rate x, y when ``want_pos``.
#[pyfunction(name = "night_lookup")]
#[pyo3(signature = (x0, v0, t0, gm, nights, tiles, cls, nu, be, pool=None, pool_stats=None, want_pos=false))]
#[allow(clippy::too_many_arguments)]
fn py_night_lookup<'py>(py: Python<'py>, x0: PyReadonlyArray2<'py, f64>, v0: PyReadonlyArray2<'py, f64>, t0: f64, gm: f64, nights: PyReadonlyArray2<'py, f64>,
                        tiles: Vec<PyReadonlyArray2<'py, i64>>, cls: Vec<PyReadonlyArray2<'py, f32>>, nu: Vec<PyReadonlyArray3<'py, f32>>,
                        be: Vec<PyReadonlyArray3<'py, f32>>, pool: Option<Vec<PyReadonlyArray3<'py, f32>>>, pool_stats: Option<Vec<(f64, f64)>>, want_pos: bool)
                        -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>, Option<Bound<'py, PyArray3<f64>>>)> {
    let bad = |m: &str| Err(pyo3::exceptions::PyValueError::new_err(format!("night_lookup: {m}")));
    let m = nights.shape()[0];
    if nights.shape()[1] != 14 || tiles.len() != m || cls.len() != m || nu.len() != m || be.len() != m
        || pool.as_ref().is_some_and(|p| p.len() != m) || pool.is_some() != pool_stats.is_some() {
        return bad("one row of 14 per night and one tile table, class table, nu, be (and pool) per night");
    }
    if x0.shape()[1] != 3 || v0.shape() != x0.shape() {
        return bad("x0, v0 must be (n, 3)");
    }
    let nr = nights.as_slice()?;
    let mut ns = Vec::with_capacity(m);
    for k in 0..m {
        let r = &nr[14 * k..14 * k + 14];
        let sh = nu[k].shape();
        if sh[1] != stack::HALF || sh[2] != stack::HALF || be[k].shape() != sh || cls[k].shape()[0] != sh[0] || tiles[k].shape()[1] != 6 {
            return bad("maps (n_cls, 1024, 1024), classes (n_cls, 2), tiles (k, 6)");
        }
        let t = tiles[k].as_slice()?;
        if t.chunks(6).any(|t| t[2] < 0 || t[5] < 1 || (t[2] + t[5]) as usize > sh[0]) {
            return bad("tile class range outside the maps");
        }
        let pz = match &pool {
            Some(p) => {
                if p[k].shape() != sh { return bad("pool maps of the shape of nu"); }
                let st = pool_stats.as_ref().unwrap()[k];
                Some((p[k].as_slice()?, st.0, st.1))
            }
            None => None,
        };
        ns.push(stack::Night { jd: r[0], obs: [r[1], r[2], r[3]], vobs: [r[4], r[5], r[6]], frame: [r[7], r[8], r[9], r[10], r[11]], off: [r[12], r[13]],
                               tiles: t, cl: cls[k].as_slice()?, nu: nu[k].as_slice()?, be: be[k].as_slice()?, pool: pz });
    }
    let (x, v) = (x0.as_slice()?, v0.as_slice()?);
    let n = x0.shape()[0];
    let (pos, lk) = py.detach(|| stack::score_all(x, v, t0, gm, &ns, want_pos));
    let (mut a, mut b) = (vec![0f32; m * n], vec![0f32; m * n]);
    for j in 0..n {
        for k in 0..m {
            (a[k * n + j], b[k * n + j]) = lk[j * m + k];
        }
    }
    let p = if want_pos {
        let mut q = vec![0f64; m * n * 4];
        for j in 0..n {
            for k in 0..m {
                q[(k * n + j) * 4..(k * n + j) * 4 + 4].copy_from_slice(&pos[j * m + k]);
            }
        }
        Some(Array3::from_shape_vec((m, n, 4), q).unwrap().into_pyarray(py))
    } else {
        None
    };
    Ok((Array2::from_shape_vec((m, n), a).unwrap().into_pyarray(py), Array2::from_shape_vec((m, n), b).unwrap().into_pyarray(py), p))
}

/// Greedy distinct peaks (see stack::nms): x, y (n_night, n) of candidates sorted by score.
#[pyfunction(name = "track_nms")]
fn py_track_nms(py: Python<'_>, x: PyReadonlyArray2<'_, f64>, y: PyReadonlyArray2<'_, f64>, kp: usize, rad: f64) -> PyResult<Vec<usize>> {
    if x.shape() != y.shape() {
        return Err(pyo3::exceptions::PyValueError::new_err("track_nms: x and y of the same shape"));
    }
    let (m, n) = (x.shape()[0], x.shape()[1]);
    let (a, b) = (x.as_slice()?, y.as_slice()?);
    Ok(py.detach(|| stack::nms(a, b, m, n, kp, rad)))
}

#[pymodule]
fn orbitsift_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_kepler, m)?)?;
    m.add_function(wrap_pyfunction!(py_radec, m)?)?;
    m.add_function(wrap_pyfunction!(py_arc_state, m)?)?;
    m.add_function(wrap_pyfunction!(py_csv_columns, m)?)?;
    m.add_function(wrap_pyfunction!(py_seed_hits, m)?)?;
    m.add_function(wrap_pyfunction!(py_dense_link, m)?)?;
    m.add_function(wrap_pyfunction!(py_grow, m)?)?;
    m.add_function(wrap_pyfunction!(py_stack_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_stack_scan, m)?)?;
    m.add_function(wrap_pyfunction!(py_night_lookup, m)?)?;
    m.add_function(wrap_pyfunction!(py_track_nms, m)?)?;
    m.add_class::<NightGrid>()?;
    Ok(())
}
