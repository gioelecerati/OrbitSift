//! Joint track-stack in orbit space (orbitsift.trackstack): for every orbit and exposure, the matched-filter
//! map Z (bilinear) and the expected S/N map s (nearest pixel) of the first CCD of the exposure where
//! s > 0; T = sum(s Z) / sqrt(sum s^2) over the exposures, kept when >= min_seasons seasons are covered.
//! Sums in f32 in exposure order, as numpy's (s * Z).sum(0) on a (n_exp, n_orbits) float32 array.
//! A shift moves every lookup of a CCD by (dx, dy) pixels: 0 for the data, random for the nulls.
use rayon::prelude::*;

pub struct Ccd<'a> {
    pub z: &'a [f32],
    pub s: &'a [f32],
    pub nx: usize,
    pub ny: usize,
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub exp: usize,
}

/// (Z, s) at orbit j of CCD c shifted by (dx, dy) px; (0, 0) outside 1 < x < nx-2, 1 < y < ny-2 or masked.
#[inline(always)]
fn sample(c: &Ccd, j: usize, dx: f64, dy: f64) -> (f32, f32) {
    let (x, y) = (c.x[j] + dx, c.y[j] + dy);
    if !(x > 1.0 && x < (c.nx - 2) as f64 && y > 1.0 && y < (c.ny - 2) as f64) {
        return (0.0, 0.0);
    }
    let s = c.s[((y + 0.5).floor() as usize) * c.nx + (x + 0.5).floor() as usize]; // scipy order 0
    if s <= 0.0 {
        return (0.0, 0.0);
    }
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let i = (y0 as usize) * c.nx + x0 as usize;
    let z = (1.0 - fy) * ((1.0 - fx) * c.z[i] as f64 + fx * c.z[i + 1] as f64)
        + fy * ((1.0 - fx) * c.z[i + c.nx] as f64 + fx * c.z[i + c.nx + 1] as f64); // scipy order 1, in f64
    (z as f32, s)
}

/// Per-exposure (Z, s) of orbit j: the first CCD of each exposure with s > 0 wins.
#[inline(always)]
fn per_exp(ccds: &[Ccd], j: usize, d: &[f64], ez: &mut [f32], es: &mut [f32]) {
    ez.iter_mut().for_each(|v| *v = 0.0);
    es.iter_mut().for_each(|v| *v = 0.0);
    for (ci, c) in ccds.iter().enumerate() {
        if es[c.exp] > 0.0 {
            continue;
        }
        let (z, s) = sample(c, j, d[2 * ci], d[2 * ci + 1]);
        if s > 0.0 {
            ez[c.exp] = z;
            es[c.exp] = s;
        }
    }
}

/// T and sqrt(sum s^2) of one orbit (T = -inf when fewer than min_seasons seasons are covered).
#[inline(always)]
fn t_of(ez: &[f32], es: &[f32], season: &[u32], use_exp: &[bool], min_seasons: u32) -> (f32, f32) {
    let (mut num, mut den2, mut seas) = (0f32, 0f32, 0u64);
    for e in 0..ez.len() {
        if !use_exp[e] {
            continue;
        }
        num += es[e] * ez[e];
        den2 += es[e] * es[e];
        if es[e] > 0.0 {
            seas |= 1 << season[e];
        }
    }
    let den = den2.sqrt();
    let t = if seas.count_ones() >= min_seasons && den > 0.0 { num / den.max(1e-9) } else { f32::NEG_INFINITY };
    (t, den)
}

/// Sampled (Z, s): out[k][e * n + j] for every shift k (d[k] = 2 * n_ccd px offsets).
pub fn sample_all(ccds: &[Ccd], nexp: usize, d: &[Vec<f64>]) -> Vec<(Vec<f32>, Vec<f32>)> {
    let n = ccds[0].x.len();
    d.par_iter()
        .map(|dk| {
            let (mut z, mut s) = (vec![0f32; nexp * n], vec![0f32; nexp * n]);
            let (mut ez, mut es) = (vec![0f32; nexp], vec![0f32; nexp]);
            for j in 0..n {
                per_exp(ccds, j, dk, &mut ez, &mut es);
                for e in 0..nexp {
                    z[e * n + j] = ez[e];
                    s[e * n + j] = es[e];
                }
            }
            (z, s)
        })
        .collect()
}

/// Best orbit per family for one shift: (T, index, den, number of valid orbits) per family.
pub type Best = Vec<(f32, u32, f32, u32)>;

/// For every shift: the maximum of T per family (first index on ties, as np.argmax), its den, and the
/// count of orbits with finite T. Chunks of orbits run in parallel, merged in index order.
pub fn scan(ccds: &[Ccd], season: &[u32], use_exp: &[bool], min_seasons: u32, fam: &[u32], nfam: usize, d: &[Vec<f64>]) -> Vec<Best> {
    let n = ccds[0].x.len();
    let nexp = season.len();
    const CH: usize = 2048;
    let merge = |mut a: Best, b: Best| -> Best {
        for f in 0..nfam {
            if b[f].0 > a[f].0 {
                a[f] = (b[f].0, b[f].1, b[f].2, a[f].3 + b[f].3);
            } else {
                a[f].3 += b[f].3;
            }
        }
        a
    };
    let empty = || vec![(f32::NEG_INFINITY, 0u32, 0f32, 0u32); nfam];
    d.iter()
        .map(|dk| {
            let parts: Vec<Best> = (0..n.div_ceil(CH))
                .into_par_iter()
                .map(|c| {
                    let mut b = empty();
                    let (j0, j1) = (c * CH, ((c + 1) * CH).min(n));
                    let m = j1 - j0;
                    let (mut cz, mut cs) = (vec![0f32; nexp * m], vec![0f32; nexp * m]); // CCD-major: one map at a time stays in cache
                    for (ci, cc) in ccds.iter().enumerate() {
                        let (zz, ss) = (&mut cz[cc.exp * m..(cc.exp + 1) * m], &mut cs[cc.exp * m..(cc.exp + 1) * m]);
                        for j in j0..j1 {
                            if ss[j - j0] > 0.0 {
                                continue;
                            }
                            let (z, s) = sample(cc, j, dk[2 * ci], dk[2 * ci + 1]);
                            if s > 0.0 {
                                zz[j - j0] = z;
                                ss[j - j0] = s;
                            }
                        }
                    }
                    let (mut ez, mut es) = (vec![0f32; nexp], vec![0f32; nexp]);
                    for j in j0..j1 {
                        for e in 0..nexp {
                            ez[e] = cz[e * m + j - j0];
                            es[e] = cs[e * m + j - j0];
                        }
                        let (t, den) = t_of(&ez, &es, season, use_exp, min_seasons);
                        if t > f32::NEG_INFINITY {
                            let f = fam[j] as usize;
                            b[f].3 += 1;
                            if t > b[f].0 {
                                b[f] = (t, j as u32, den, b[f].3);
                            }
                        }
                    }
                    b
                })
                .collect();
            parts.into_iter().fold(empty(), merge) // in chunk order: the first index wins ties
        })
        .collect()
}

// ---- night stacks on a tangent-plane grid (shift-and-stack per night and velocity class) ----
// Orbits are propagated with fixed-step RK4 (two-body about the barycentre, step <= 40 d), light time to
// first order, projected on each night's tangent-plane frame, and read on that night's tile and nearest
// velocity class: nu, beta bilinear (or a max-pooled Z map, nearest) on maps at half the grid resolution.

pub const PIX: f64 = 0.30;
pub const STEP: f64 = 2048.0 - 2.0 * 96.0;
pub const HALF: usize = 1024;

pub struct Night<'a> {
    pub jd: f64,
    pub obs: [f64; 3],
    pub vobs: [f64; 3],
    pub frame: [f64; 5], // ra0, dec0, th, X0, Y0
    pub off: [f64; 2],
    pub tiles: &'a [i64], // rows of (i, j, base, x0, y0, k)
    pub cl: &'a [f32],    // (n_cls, 2) px/h
    pub nu: &'a [f32],    // (n_cls, HALF, HALF)
    pub be: &'a [f32],
    pub pool: Option<(&'a [f32], f64, f64)>, // max-pooled Z, its median and sd
}

#[inline(always)]
fn acc(x: &[f64; 3], gm: f64) -> [f64; 3] {
    let r = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]).sqrt();
    let r3 = unsafe { crate::pow(r, 3.0) };
    [-gm * x[0] / r3, -gm * x[1] / r3, -gm * x[2] / r3]
}

/// Propagation of one orbit (reference numpy RK4, same operation order): states at every time of ``times`` (sorted both ways from t0).
fn propagate(x0: [f64; 3], v0: [f64; 3], t0: f64, times: &[f64], gm: f64) -> Vec<([f64; 3], [f64; 3])> {
    let mut out = vec![([0.0; 3], [0.0; 3]); times.len()];
    for sgn in [1.0f64, -1.0] {
        let mut idx: Vec<usize> = (0..times.len()).filter(|&i| (times[i] - t0) * sgn >= 0.0).collect();
        idx.sort_by(|&a, &b| (times[a] - t0).abs().partial_cmp(&(times[b] - t0).abs()).unwrap());
        let (mut x, mut v, mut tc) = (x0, v0, t0);
        for i in idx {
            let t = times[i];
            while (t - tc).abs() > 1e-9 {
                let h = sgn * 40.0f64.min((t - tc).abs());
                let ad = |a: &[f64; 3], b: &[f64; 3], s: f64| [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
                let hh = 0.5 * h;
                let (k1v, k1x) = (acc(&x, gm), v);
                let (k2v, k2x) = (acc(&ad(&x, &k1x, hh), gm), ad(&v, &k1v, hh));
                let (k3v, k3x) = (acc(&ad(&x, &k2x, hh), gm), ad(&v, &k2v, hh));
                let (k4v, k4x) = (acc(&ad(&x, &k3x, h), gm), ad(&v, &k3v, h));
                let h6 = h / 6.0;
                for c in 0..3 {
                    x[c] += h6 * (((k1x[c] + 2.0 * k2x[c]) + 2.0 * k3x[c]) + k4x[c]);
                    v[c] += h6 * (((k1v[c] + 2.0 * k2v[c]) + 2.0 * k3v[c]) + k4v[c]);
                }
                tc += h;
            }
            out[i] = (x, v);
        }
    }
    out
}

#[inline(always)]
fn to_grid(q: [f64; 3], f: &[f64; 5]) -> (f64, f64) {
    let deg = 180.0 / std::f64::consts::PI;
    let rad = std::f64::consts::PI / 180.0;
    let dd = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]).sqrt();
    let ra = crate::mod360(q[1].atan2(q[0]) * deg);
    let de = (q[2] / dd).asin() * deg;
    let (ra, dec, a0, d0) = (ra * rad, de * rad, f[0] * rad, f[1] * rad);
    let cra = std::hint::black_box((ra - a0).cos());
    let c = d0.sin() * dec.sin() + d0.cos() * dec.cos() * cra;
    let xi = (dec.cos() * (ra - a0).sin() / c) * deg * 3600.0;
    let eta = ((d0.cos() * dec.sin() - d0.sin() * dec.cos() * cra) / c) * deg * 3600.0;
    let (ct, st) = (std::hint::black_box(f[2].cos()), std::hint::black_box(f[2].sin()));
    ((ct * xi + st * eta - f[3]) / PIX, (-st * xi + ct * eta - f[4]) / PIX)
}

/// Positions of one orbit at every night: grid (x, y) + offset, and rate (px per hour).
pub fn positions(x0: [f64; 3], v0: [f64; 3], t0: f64, gm: f64, nights: &[Night], times: &[f64], tix: &[usize]) -> Vec<[f64; 4]> {
    let st = propagate(x0, v0, t0, times, gm);
    nights
        .iter()
        .zip(tix)
        .map(|(n, &ti)| {
            let (x, v) = st[ti];
            let mut p = [x[0] - n.obs[0], x[1] - n.obs[1], x[2] - n.obs[2]];
            let d = ((p[0] * p[0] + p[1] * p[1]) + p[2] * p[2]).sqrt();
            let lt = d / crate::C_AU_D;
            for c in 0..3 {
                p[c] -= v[c] * lt;
            }
            let dp = [(v[0] - n.vobs[0]) / 24.0, (v[1] - n.vobs[1]) / 24.0, (v[2] - n.vobs[2]) / 24.0];
            let at = |s: f64| to_grid([p[0] + dp[0] * s, p[1] + dp[1] * s, p[2] + dp[2] * s], &n.frame);
            let (a, b, c) = (at(-0.5), at(0.0), at(0.5));
            [b.0 + n.off[0], b.1 + n.off[1], c.0 - a.0, c.1 - a.1]
        })
        .collect()
}

/// Lookup of one position: (nu or pooled Z, beta); (0, 0) where not covered.
#[inline(always)]
pub fn lookup(n: &Night, p: &[f64; 4]) -> (f32, f32) {
    let (gx, gy, vx, vy) = (p[0], p[1], p[2], p[3]);
    let (ti, tj) = ((gx / STEP).floor() as i64, (gy / STEP).floor() as i64);
    let Some(t) = n.tiles.chunks(6).find(|t| t[0] == ti && t[1] == tj) else { return (0.0, 0.0) };
    let (mut best, mut bd) = (0usize, f64::INFINITY);
    for c in 0..t[5] as usize {
        let cl = &n.cl[2 * (t[2] as usize + c)..];
        let (a, b) = (vx - cl[0] as f64, vy - cl[1] as f64);
        let dv = a * a + b * b;
        if dv < bd {
            (best, bd) = (c, dv);
        }
    }
    let b = t[2] as usize + best;
    let (mx, my) = ((gx - t[3] as f64) / 2.0, (gy - t[4] as f64) / 2.0);
    let h1 = (HALF - 1) as f64;
    if !(mx >= 0.0 && mx < h1 && my >= 0.0 && my < h1) {
        return (0.0, 0.0);
    }
    let (ix, iy) = (mx as usize, my as usize);
    let (fx, fy) = (mx - ix as f64, my - iy as f64);
    let i = b * HALF * HALF + iy * HALF + ix;
    let bil = |a: &[f32]| -> f32 {
        (a[i] as f64 * (1.0 - fx) * (1.0 - fy) + a[i + 1] as f64 * fx * (1.0 - fy) + a[i + HALF] as f64 * (1.0 - fx) * fy + a[i + HALF + 1] as f64 * fx * fy) as f32
    };
    let be = bil(n.be).max(0.0);
    match n.pool {
        None => (bil(n.nu), be),
        Some((pz, _, _)) => (pz[i], be),
    }
}

/// Distinct night times and, per night, the index of its time.
pub fn night_times(nights: &[Night]) -> (Vec<f64>, Vec<usize>) {
    let mut t: Vec<f64> = nights.iter().map(|n| n.jd).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t.dedup();
    let ix = nights.iter().map(|n| t.iter().position(|&x| x == n.jd).unwrap()).collect();
    (t, ix)
}

/// Per orbit: positions (n_night x 4) and the lookups (n_night x 2), in parallel over orbits.
pub fn score_all(x0: &[f64], v0: &[f64], t0: f64, gm: f64, nights: &[Night], want_pos: bool) -> (Vec<[f64; 4]>, Vec<(f32, f32)>) {
    let (times, tix) = night_times(nights);
    let m = nights.len();
    let per: Vec<(Vec<[f64; 4]>, Vec<(f32, f32)>)> = (0..x0.len() / 3)
        .into_par_iter()
        .with_min_len(256)
        .map(|j| {
            let p = positions([x0[3 * j], x0[3 * j + 1], x0[3 * j + 2]], [v0[3 * j], v0[3 * j + 1], v0[3 * j + 2]], t0, gm, nights, &times, &tix);
            let l = nights.iter().zip(&p).map(|(n, q)| lookup(n, q)).collect();
            (if want_pos { p } else { Vec::new() }, l)
        })
        .collect();
    let (mut pos, mut lk) = (Vec::with_capacity(if want_pos { per.len() * m } else { 0 }), Vec::with_capacity(per.len() * m));
    for (p, l) in per {
        pos.extend(p);
        lk.extend(l);
    }
    (pos, lk)
}

/// Greedy distinct peaks over candidates already sorted by score: keep the first alive one, then drop
/// every candidate within ``rad`` of it at EVERY night (x, y: (m, n) row-major). Indices of the kept.
pub fn nms(x: &[f64], y: &[f64], m: usize, n: usize, kp: usize, rad: f64) -> Vec<usize> {
    let mut alive = vec![true; n];
    let mut keep = Vec::new();
    let mut a = 0;
    while keep.len() < kp {
        while a < n && !alive[a] {
            a += 1;
        }
        if a == n {
            break;
        }
        keep.push(a);
        alive[a] = false;
        for (i, al) in alive.iter_mut().enumerate().skip(a + 1) {
            // alive stays iff max over nights of the distance >= rad: stop at the first far night
            if *al && !(0..m).any(|k| (x[k * n + i] - x[k * n + a]).hypot(y[k * n + i] - y[k * n + a]) >= rad) {
                *al = false;
            }
        }
    }
    keep
}
