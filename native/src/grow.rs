//! Growth stage of the multi-year (DES-style) linker: the survey's growth binary `grow` (deslink 2026, optimised copy
//! deslink_growopt_20261116/opt/src/main.rs, built with its `portable` feature) with its file input and output replaced by
//! `run` (arrays in, candidate sets out). Every number is computed by the same operations in the same order as that
//! source; the six inexact functions come from the pure-Rust `libm` crate, so the output is the same bits on every machine.
//! These are the PORTABLE numbers: they are not the bits of the frozen 2026 run, made with the platform libm of its Linux
//! machine (glibc 2.35); the two differ in the last digits and, about 4 times per million seed + row fits, in a gate row.
//! Removed from the source: main() and its file reader, the GROW_DIGEST identity hashes, the `jac` experiment, the
//! GROW_TSPLIT chance-rate split (fpra), the nthreads parameter (the caller's pool is used).
//! Model: barycentric two-body orbit, parameters q = (alpha, beta, alpha-dot, beta-dot, gamma, gamma-dot) at the seed epoch in
//! the frame of the seed's first row (r0 = (alpha x + beta y + z) / gamma, v0 = (adot x + bdot y + gdot z) / gamma), light time,
//! CTIO topocentre. Rows are sorted by (night, cell) inside; every row index in and out is the caller's.
// ponytail: sky grid is flat in (RA, Dec) with a 1/cos(dec) pad: fine for |dec| < 30 deg; use a tangent grid per zone beyond that.
// ponytail: one attached row per night (the best one); same-night second rows of other exposures are not used.
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};


mod lm {
    #[inline(always)] pub fn sin_cos(x: f64) -> (f64, f64) { libm::sincos(x) }
    #[inline(always)] pub fn sin(x: f64) -> f64 { libm::sin(x) }
    #[inline(always)] pub fn cos(x: f64) -> f64 { libm::cos(x) }
    #[inline(always)] pub fn atan2(y: f64, x: f64) -> f64 { libm::atan2(y, x) }
    #[inline(always)] pub fn asin(x: f64) -> f64 { libm::asin(x) }
    #[inline(always)] pub fn pow(x: f64, y: f64) -> f64 { libm::pow(x, y) }
    #[inline(always)] pub fn fmod(x: f64, y: f64) -> f64 { libm::fmod(x, y) }
}
const CL: f64 = 173.14463267424034;
const AS: f64 = std::f64::consts::PI / 180.0 / 3600.0;
const DEG: f64 = std::f64::consts::PI / 180.0;
const H: [f64; 6] = [1e-7, 1e-7, 1e-9, 1e-9, 1e-8, 1e-10];   // forward-difference steps (gamma: scaled by gamma / 0.025)
type V3 = [f64; 3];
fn dot(a: &V3, b: &V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: &V3, b: &V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn unit(a: V3) -> V3 { let n = dot(&a, &a).sqrt(); [a[0] / n, a[1] / n, a[2] / n] }
fn basis(u: &V3) -> (V3, V3) { let e1 = unit([-u[1], u[0], 0.0]); (e1, cross(u, &e1)) }   // east, north at u

thread_local! { static SC: RefCell<Scratch> = RefCell::new(Scratch::default()); }

struct Par { gmin: f64, gmax: f64, kgate: f64, rcap: f64, pad: f64, dmag: f64, nrms4: f64, kclu: f64, minfar: usize, fardt: f64, katt: f64, attfloor: f64, rcapatt: f64,
             npass: usize, krej: f64, nfinal: usize, chi2max: f64, arccut: f64, cell: f64, maxc: usize, fitonly: bool, mu: f64, bmargin: f64, sgmax: f64, minarc: f64, maxmem: usize, rcapmin: f64 }
// rows sorted by (night, cell).  ti = index of the row's exposure time in tt (distinct times), to = observatory position at tt
struct Data { u: Vec<V3>, ti: Vec<u32>, tt: Vec<f64>, to: Vec<V3>, sig: Vec<f64>, v: Vec<f64>, exp: Vec<i32>, night: Vec<i32>, lvl: Vec<u8>, orig: Vec<u32>, key: Vec<u32>,
              ns: Vec<usize>, rs: Vec<u32>, ntm: Vec<f64>, nobs: Vec<V3>, nobs1: Vec<V3>, bits: Vec<u64>, nx: usize, ny: usize, ra0: f64, dec0: f64, bx: usize, by: usize, bw: usize,
              et0: f64, edt: f64, ep: Vec<f64>, ev: Vec<f64> }
#[derive(Default)]
struct Stat { seeds: AtomicU64, fit3: AtomicU64, reach: AtomicU64, capskip: AtomicU64, tested: AtomicU64, fit4: AtomicU64, quads: AtomicU64, capc: AtomicU64, centres: AtomicU64,
              joint: AtomicU64, scans: AtomicU64, finals: AtomicU64, ns_gate: AtomicU64, ns_fit4: AtomicU64, ns_clu: AtomicU64, ns_joint: AtomicU64, shrunk: AtomicU64, memcut: AtomicU64 }
#[derive(Default)]
struct Ls { seeds: u64, fit3: u64, reach: u64, capskip: u64, tested: u64, fit4: u64, quads: u64, capc: u64, centres: u64, joint: u64, scans: u64, finals: u64, ns_gate: u64, ns_fit4: u64,
            ns_clu: u64, ns_joint: u64, shrunk: u64, memcut: u64 }
impl Stat {
    fn add(&self, l: &Ls) {
        for (a, v) in [(&self.seeds, l.seeds), (&self.fit3, l.fit3), (&self.reach, l.reach), (&self.capskip, l.capskip), (&self.tested, l.tested), (&self.fit4, l.fit4), (&self.quads, l.quads), (&self.capc, l.capc),
            (&self.centres, l.centres), (&self.joint, l.joint), (&self.scans, l.scans), (&self.finals, l.finals), (&self.ns_gate, l.ns_gate), (&self.ns_fit4, l.ns_fit4), (&self.ns_clu, l.ns_clu), (&self.ns_joint, l.ns_joint),
            (&self.shrunk, l.shrunk), (&self.memcut, l.memcut)] { if v != 0 { a.fetch_add(v, Relaxed); } }
    }
}

fn obs(et0: f64, edt: f64, ep: &[f64], ev: &[f64], t: f64) -> V3 {      // barycentric CTIO at TDB mjd t (Hermite on the geocentre table + GMST rotation)
    let s = (t - et0) / edt; let j = (s.floor() as usize).min(ep.len() / 3 - 2); let s = s - j as f64;
    let (h0, h1, h2, h3) = (2.0 * s * s * s - 3.0 * s * s + 1.0, s * s * s - 2.0 * s * s + s, -2.0 * s * s * s + 3.0 * s * s, s * s * s - s * s);
    let utc = t - 69.184 / 86400.0; let lst = (lm::fmod(280.46061837 + 360.98564736629 * (utc - 51544.5), 360.0) - 70.8150) * DEG;
    // black_box: the latitude terms are evaluated by the libm of the machine that runs, as in a build made on that machine (a cross-compiler would fold them with its own libm)
    let (lat, re) = (std::hint::black_box(-30.1652 * DEG), 6378.137 / 1.495978707e8 * 0.9984); let off = [re * lm::cos(lat) * lm::cos(lst), re * lm::cos(lat) * lm::sin(lst), re * lm::sin(lat)];
    let mut r = [0.0; 3];
    for c in 0..3 { r[c] = h0 * ep[3 * j + c] + h1 * ev[3 * j + c] * edt + h2 * ep[3 * j + 3 + c] + h3 * ev[3 * j + 3 + c] * edt + off[c]; }
    r
}
impl Data {
    #[inline(always)] fn t(&self, i: usize) -> f64 { self.tt[self.ti[i] as usize] }
    #[inline(always)] fn o(&self, i: usize) -> &V3 { &self.to[self.ti[i] as usize] }
    fn cellrange(&self, k: usize, iy: usize, ix0: usize, ix1: usize) -> (usize, usize) {
        // O8: rs = first row of every cell row of the night; the keys of cell row iy are the only ones in [iy nx, (iy + 1) nx), so the two bounds are the frozen ones
        let (a, b) = (self.rs[k * (self.ny + 1) + iy] as usize, self.rs[k * (self.ny + 1) + iy + 1] as usize); if a == b { return (a, a); }
        let s = &self.key[a..b]; let (lo, hi) = ((iy * self.nx + ix0) as u32, (iy * self.nx + ix1) as u32);
        (a + s.partition_point(|&x| x < lo), a + s.partition_point(|&x| x <= hi))
    }
    fn occupied(&self, k: usize, ra: f64, dec: f64, r: f64) -> bool {  // any row of night k in the 1-degree blocks touched by the box (ra, dec) +- r [deg]
        let f = |v: f64, n: usize| (v.floor().max(0.0) as usize).min(n - 1);
        let (x0, x1, y0, y1) = (f(ra - r * 1.01 - self.ra0, self.bx), f(ra + r * 1.01 - self.ra0, self.bx), f(dec - r - self.dec0, self.by), f(dec + r - self.dec0, self.by));
        for y in y0..=y1 { for x in x0..=x1 { let b = y * self.bx + x; if self.bits[k * self.bw + b / 64] >> (b % 64) & 1 == 1 { return true; } } }
        false
    }
}

struct Frame { x: V3, y: V3, z: V3, tref: f64 }
#[derive(Clone, Copy)]
struct Orb { r0: V3, v0: V3, r0n: f64, a: f64, n: f64, c1: f64, c2: f64, ar: f64 }
type Orbs = (Orb, [Orb; 6], [f64; 6]);
fn orb(q: &[f64; 6], fr: &Frame, mu: f64) -> Option<Orb> {
    if !(q[4] > 0.0) { return None; }
    let (mut r0, mut v0) = ([0.0; 3], [0.0; 3]);
    for c in 0..3 { r0[c] = (q[0] * fr.x[c] + q[1] * fr.y[c] + fr.z[c]) / q[4]; v0[c] = (q[2] * fr.x[c] + q[3] * fr.y[c] + q[5] * fr.z[c]) / q[4]; }
    let r0n = dot(&r0, &r0).sqrt(); let al = 2.0 / r0n - dot(&v0, &v0) / mu;
    if !(al > 1e-5) { return None; }                               // unbound or a > 1e5 au
    let a = 1.0 / al; Some(Orb { r0, v0, r0n, a, n: mu.sqrt() * lm::pow(al, 1.5), c1: 1.0 - r0n * al, c2: dot(&r0, &v0) / (mu * a).sqrt(), ar: a / r0n })
}
impl Orb {
    #[inline(always)]
    fn pos(&self, dt: f64) -> V3 {
        // O4: (s, c) = sin, cos of the current x at every point; they are evaluated again only when x changed (the frozen loop evaluates them at the same x again)
        let m = self.n * dt; let mut x = m * self.a / self.r0n; let (mut s, mut c) = lm::sin_cos(x);
        for _ in 0..12 {
            let dx = (x - self.c1 * s + self.c2 * (1.0 - c) - m) / (1.0 - self.c1 * c + self.c2 * s); let xn = x - dx;
            if xn.to_bits() != x.to_bits() { x = xn; let sc = lm::sin_cos(x); s = sc.0; c = sc.1; }
            if dx.abs() < 1e-13 { break; }
        }
        let (f, g) = (1.0 - self.ar * (1.0 - c), dt - (x - s) / self.n);
        [f * self.r0[0] + g * self.v0[0], f * self.r0[1] + g * self.v0[1], f * self.r0[2] + g * self.v0[2]]
    }
    #[inline(always)]
    fn dir(&self, dt: f64, o: &V3) -> V3 {                          // astrometric unit direction from o at tref + dt
        let mut lt = 0.0; let mut rho = [0.0; 3];
        for _ in 0..2 { let r = self.pos(dt - lt); rho = [r[0] - o[0], r[1] - o[1], r[2] - o[2]]; lt = dot(&rho, &rho).sqrt() / CL; }
        unit(rho)
    }
}
fn rho(g: f64, mu: f64) -> f64 { g * (2.0 * mu * g).sqrt() }
fn bound(q: &[f64; 6], k: f64, p: &Par) -> bool { q[4] >= 0.9 * p.gmin && q[4] <= 1.1 * p.gmax && q[2] * q[2] + q[3] * q[3] + q[5] * q[5] <= (k * p.bmargin * rho(q[4], p.mu)).powi(2) }
fn steps(q: &[f64; 6]) -> [f64; 6] { let mut h = H; h[4] *= q[4] / 0.025; h }
fn orbs(q: &[f64; 6], fr: &Frame, mu: f64) -> Option<Orbs> {
    let h = steps(q); let o0 = orb(q, fr, mu)?; let mut v = [o0; 6];
    for k in 0..6 { let mut qq = *q; qq[k] += h[k]; v[k] = orb(&qq, fr, mu)?; }
    Some((o0, v, h))
}
// predicted direction p0 and the differences p_k - p0 of the six stepped orbits at (dt, o): everything of the Jacobian that does not depend on the row
#[derive(Clone, Copy)]
struct DSet { p0: V3, dk: [V3; 6] }
// O9: the directions of N orbits, lane k at (dt[k], o[k]), advanced together: per lane exactly the operations of Orb::dir in the same order (so the same numbers);
// the processor works on the N independent chains at once instead of one after the other
#[inline(always)]
fn dirs<const N: usize>(ob: [&Orb; N], dt: [f64; N], o: [&V3; N]) -> [V3; N] {
    let mut lt = [0.0f64; N]; let mut rho = [[0.0f64; 3]; N];
    for _ in 0..2 {
        let (mut m, mut x, mut s, mut c) = ([0.0f64; N], [0.0f64; N], [0.0f64; N], [0.0f64; N]); let mut act = [true; N];
        for k in 0..N { m[k] = ob[k].n * (dt[k] - lt[k]); x[k] = m[k] * ob[k].a / ob[k].r0n; let sc = lm::sin_cos(x[k]); s[k] = sc.0; c[k] = sc.1; }
        for _ in 0..12 {
            let mut any = false;
            for k in 0..N { if act[k] {
                let dx = (x[k] - ob[k].c1 * s[k] + ob[k].c2 * (1.0 - c[k]) - m[k]) / (1.0 - ob[k].c1 * c[k] + ob[k].c2 * s[k]); let xn = x[k] - dx;
                if xn.to_bits() != x[k].to_bits() { x[k] = xn; let sc = lm::sin_cos(xn); s[k] = sc.0; c[k] = sc.1; }   // O4
                if dx.abs() < 1e-13 { act[k] = false; } else { any = true; }
            } }
            if !any { break; }
        }
        for k in 0..N {
            let (f, g) = (1.0 - ob[k].ar * (1.0 - c[k]), (dt[k] - lt[k]) - (x[k] - s[k]) / ob[k].n);
            let r = [f * ob[k].r0[0] + g * ob[k].v0[0], f * ob[k].r0[1] + g * ob[k].v0[1], f * ob[k].r0[2] + g * ob[k].v0[2]];
            rho[k] = [r[0] - o[k][0], r[1] - o[k][1], r[2] - o[k][2]]; lt[k] = dot(&rho[k], &rho[k]).sqrt() / CL;
        }
    }
    rho.map(unit)
}
// gate: the six stepped orbits at the night and the central orbit at night + 0.1 d (for the rate) in one batch (O9); p0 is not computed again (O5)
#[inline]
fn gate_dirs(ob: &Orbs, p0: V3, dt: f64, o: &V3, dt1: f64, o1: &V3) -> (DSet, V3) {
    let pk = dirs([&ob.1[0], &ob.1[1], &ob.1[2], &ob.1[3], &ob.1[4], &ob.1[5], &ob.0], [dt, dt, dt, dt, dt, dt, dt1], [o, o, o, o, o, o, o1]);
    let mut ds = DSet { p0, dk: [[0.0; 3]; 6] }; for a in 0..6 { ds.dk[a] = [pk[a][0] - p0[0], pk[a][1] - p0[1], pk[a][2] - p0[2]]; }
    (ds, pk[6])
}
#[inline]
fn dset(ob: &Orbs, dt: f64, o: &V3) -> DSet {
    let p = dirs([&ob.0, &ob.1[0], &ob.1[1], &ob.1[2], &ob.1[3], &ob.1[4], &ob.1[5]], [dt; 7], [o; 7]); let mut dk = [[0.0; 3]; 6];
    for k in 0..6 { dk[k] = [p[k + 1][0] - p[0][0], p[k + 1][1] - p[0][1], p[k + 1][2] - p[0][2]]; }
    DSet { p0: p[0], dk }
}
#[inline]
fn jac(ds: &DSet, h: &[f64; 6], e1: &V3, e2: &V3) -> [[f64; 6]; 2] {  // 2 x 6 Jacobian of the direction in the basis (e1, e2)
    let mut j = [[0.0; 6]; 2];
    for k in 0..6 { j[0][k] = dot(&ds.dk[k], e1) / h[k]; j[1][k] = dot(&ds.dk[k], e2) / h[k]; }
    j
}
fn chol6(a: &[[f64; 6]; 6]) -> Option<[[f64; 6]; 6]> {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 { for j in 0..=i { let mut s = a[i][j]; for k in 0..j { s -= l[i][k] * l[j][k]; }
        if i == j { if s <= 1e-13 { return None; } l[i][i] = s.sqrt(); } else { l[i][j] = s / l[j][j]; } } }
    Some(l)
}
fn cholsolve(l: &[[f64; 6]; 6], b: &[f64; 6]) -> [f64; 6] {
    let mut y = [0.0; 6]; for i in 0..6 { let mut s = b[i]; for k in 0..i { s -= l[i][k] * y[k]; } y[i] = s / l[i][i]; }
    let mut x = [0.0; 6]; for i in (0..6).rev() { let mut s = y[i]; for k in i + 1..6 { s -= l[k][i] * x[k]; } x[i] = s / l[i][i]; }
    x
}
// sums of one Gauss-Newton evaluation over the rows, in row order, before the priors: normal matrix (lower triangle), gradient, chi2
#[derive(Clone, Copy)]
struct Acc { nm: [[f64; 6]; 6], gv: [f64; 6], chi: f64 }
const ACC0: Acc = Acc { nm: [[0.0; 6]; 6], gv: [0.0; 6], chi: 0.0 };
#[inline]
fn addrow(acc: &mut Acc, ds: &DSet, h: &[f64; 6], u: &V3, sig: f64) {
    let (e1, e2) = basis(u); let j = jac(ds, h, &e1, &e2); let w = 1.0 / (sig * sig);
    let r = [-dot(&ds.p0, &e1), -dot(&ds.p0, &e2)]; acc.chi += w * (r[0] * r[0] + r[1] * r[1]);
    for a in 0..6 { acc.gv[a] += w * (j[0][a] * r[0] + j[1][a] * r[1]); for b in 0..=a { acc.nm[a][b] += w * (j[0][a] * j[0][b] + j[1][a] * j[1][b]); } }
}
struct Fit { q: [f64; 6], chi: f64, cov: [[f64; 6]; 6], acc: Acc }   // acc: the sums over the rows at q (O1)
// start = (sums over rows[..n] at q0, n, direction set of rows[n] at q0 if known); ob0 = orbit set of q0 if known.  Both only spare work.
fn fit(rows: &[u32], q0: &[f64; 6], fr: &Frame, d: &Data, p: &Par, iters: usize, start: Option<(&Acc, usize, Option<&DSet>)>, ob0: Option<&Orbs>) -> Option<Fit> {
    let mut q = *q0; let gmid = 0.5 * (p.gmin + p.gmax); let (pg, pgd) = (0.5 * (p.gmax - p.gmin), 0.5 * rho(gmid, p.mu));
    let mut ob: Orbs = match ob0 { Some(o) => *o, None => orbs(&q, fr, p.mu)? };
    for it in 0..=iters {
        let (mut acc, mut k0) = (ACC0, 0usize);
        if it == 0 { if let Some((a, n, ds)) = start {
            acc = *a; k0 = n;
            if let Some(ds) = ds { let i = rows[k0] as usize; addrow(&mut acc, ds, &ob.2, &d.u[i], d.sig[i]); k0 += 1; }
        } }
        for &i in &rows[k0..] { let i = i as usize; let ds = dset(&ob, d.t(i) - fr.tref, d.o(i)); addrow(&mut acc, &ds, &ob.2, &d.u[i], d.sig[i]); }
        let (mut nm, mut gv, chi) = (acc.nm, acc.gv, acc.chi);
        nm[4][4] += 1.0 / (pg * pg); gv[4] += (gmid - q[4]) / (pg * pg); nm[5][5] += 1.0 / (pgd * pgd); gv[5] -= q[5] / (pgd * pgd);
        let mut s = [0.0; 6]; for a in 0..6 { if nm[a][a] <= 0.0 { return None; } s[a] = 1.0 / nm[a][a].sqrt(); }
        let mut am = [[0.0; 6]; 6]; for a in 0..6 { for b in 0..=a { am[a][b] = nm[a][b] * s[a] * s[b]; am[b][a] = am[a][b]; } }
        let l = chol6(&am)?; let mut gs = [0.0; 6]; for a in 0..6 { gs[a] = gv[a] * s[a]; }
        let dl = cholsolve(&l, &gs); let gain: f64 = (0..6).map(|a| dl[a] * gs[a]).sum();
        if it == iters || (it > 0 && gain < 1e-3) {
            let mut cov = [[0.0; 6]; 6];
            for b in 0..6 { let mut e = [0.0; 6]; e[b] = 1.0; let c = cholsolve(&l, &e); for a in 0..6 { cov[a][b] = c[a] * s[a] * s[b]; } }
            return Some(Fit { q, chi, cov, acc });
        }
        let mut f = 1.0;                                             // step, halved while it leaves the bound region (at most 4 times)
        for _ in 0..5 {
            let mut qq = q; for a in 0..6 { qq[a] += f * dl[a] * s[a]; }
            if qq[4] > 0.2 * q[4] { if let Some(o) = orbs(&qq, fr, p.mu) { q = qq; ob = o; f = 0.0; break; } }   // O3: this orbit set is the one of the next evaluation
            f *= 0.5;
        }
        if f != 0.0 { return None; }
    }
    None
}
fn ell(j: &[[f64; 6]; 2], cov: &[[f64; 6]; 6]) -> (f64, f64, f64, f64) {   // C = J cov J^T -> c11, c12, c22, largest eigenvalue
    let mut c = [0.0; 3];
    for a in 0..6 { for b in 0..6 { let v = cov[a][b]; c[0] += j[0][a] * v * j[0][b]; c[1] += j[0][a] * v * j[1][b]; c[2] += j[1][a] * v * j[1][b]; } }
    let h = 0.5 * (c[0] - c[2]); (c[0], c[1], c[2], 0.5 * (c[0] + c[2]) + (h * h + c[1] * c[1]).sqrt())
}
struct Quad { row: u32, night: i32, g: f64, gd: f64, s: [f64; 3], q: [f64; 6], far: bool, acc: Acc }
struct Cand { seed: usize, rows: Vec<u32>, q: [f64; 6], fr: Frame, chi: f64, nights: usize, arccut: f64, rms: f64, fpr: f64 }
// per thread: gate rows and quads of the seed in hand; direction sets of the seed solution per exposure time (stamp = seed counter)
#[derive(Default)]
struct Scratch { cl: Vec<usize>, quads: Vec<Quad>, stamp: Vec<u32>, slot: Vec<u32>, cur: u32, ds: Vec<DSet>, p0: Vec<V3> }

// rows of night k inside the gate around the prediction of `ob` (covariance cov, k sigmas, extra per-row variance sig^2 + pad^2); f(row, d2)
fn gate<F: FnMut(usize, f64)>(d: &Data, p: &Par, k: usize, ob: &Orbs, cov: &[[f64; 6]; 6], fr: &Frame, ks: f64, pad: f64, rcap: f64, st: &mut Ls, p0: Option<&V3>, fp: Option<(&mut f64, f64, f64)>, mut f: F) -> bool {
    let tk = d.ntm[k]; let p0 = match p0 { Some(v) => *v, None => ob.0.dir(tk - fr.tref, &d.nobs[k]) }; let (ra, dec) = (lm::atan2(p0[1], p0[0]) / DEG, lm::asin(p0[2]) / DEG);
    if !d.occupied(k, ra, dec, rcap / AS / 3600.0 + 0.02) { return false; }
    let (ds, p2) = gate_dirs(ob, p0, tk - fr.tref, &d.nobs[k], tk + 0.1 - fr.tref, &d.nobs1[k]);
    let (e1, e2) = basis(&p0); let j = jac(&ds, &ob.2, &e1, &e2); let (c11, c12, c22, lmax) = ell(&j, cov);
    if ks * lmax.sqrt() > rcap { st.capskip += 1; return false; }
    st.reach += 1;
    let rate = [(dot(&p2, &e1)) / 0.1, (dot(&p2, &e2)) / 0.1];   // p0 . e = 0
    let m = 30.0 * AS; let (hx, hy) = ((ks * (c11 + pad * pad + 9e-12).sqrt() + m) / DEG / lm::cos(dec.to_radians()).max(0.2) * 1.01, (ks * (c22 + pad * pad + 9e-12).sqrt() + m) / DEG);
    let cl = |v: f64, n: usize| (v.floor().max(0.0) as usize).min(n - 1);
    let (ix0, ix1, iy0, iy1) = (cl((ra - hx - d.ra0) / p.cell, d.nx), cl((ra + hx - d.ra0) / p.cell, d.nx), cl((dec - hy - d.dec0) / p.cell, d.ny), cl((dec + hy - d.dec0) / p.cell, d.ny));
    let mut n = 0u64; let mut ne = 0u64; let (vm, dm) = fp.as_ref().map_or((0.0, -1.0), |x| (x.1, x.2));
    for iy in iy0..=iy1 {
        let (a, b) = d.cellrange(k, iy, ix0, ix1);
        for i in a..b {
            let dt = d.t(i) - tk; let du = [d.u[i][0] - p0[0], d.u[i][1] - p0[1], d.u[i][2] - p0[2]]; let (rx, ry) = (dot(&du, &e1) - rate[0] * dt, dot(&du, &e2) - rate[1] * dt);
            let v = d.sig[i] * d.sig[i] + pad * pad; let (a11, a22) = (c11 + v, c22 + v); let d2 = (a22 * rx * rx - 2.0 * c12 * rx * ry + a11 * ry * ry) / (a11 * a22 - c12 * c12);
            n += 1; if (d.v[i] - vm).abs() <= dm { ne += 1; } if d2 <= ks * ks { f(i, d2); }
        }
    }
    if let Some((acc, _, _)) = fp {
        let v = pad * pad + (0.15 * AS).powi(2); let ella = std::f64::consts::PI * ks * ks * ((c11 + v) * (c22 + v) - c12 * c12).max(0.0).sqrt() / (DEG * DEG);
        *acc += ne as f64 * ella / (((ix1 - ix0 + 1) * (iy1 - iy0 + 1)) as f64 * p.cell * p.cell * lm::cos(dec.to_radians()).max(0.2));
    }
    st.tested += n; true
}
fn nights_of(d: &Data, rows: &[u32]) -> Vec<i32> { let mut v: Vec<i32> = rows.iter().map(|&i| d.night[i as usize]).collect(); v.sort_unstable(); v.dedup(); v }
fn median(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

// accok: f.acc holds the sums over exactly the rows m (false when the last refit of a shortened set failed and the previous fit is kept, as the frozen code does)
fn finish(seed: usize, mut m: Vec<u32>, mut f: Fit, mut accok: bool, fr: &Frame, d: &Data, p: &Par, st: &mut Ls) -> Option<(Cand, Fit)> {
    // attach with the joint orbit, refit after each row, until a pass adds nothing; then reject outliers and apply the final rule
    st.scans += 1;
    for _ in 0..p.npass {
        let mut added = false; let mut ob = orbs(&f.q, fr, p.mu)?; let mut nts = nights_of(d, &m); let vmed = median(m.iter().map(|&i| d.v[i as usize]).collect());
        for k in 0..d.ntm.len() {
            if nts.binary_search(&(k as i32)).is_ok() { continue; }
            let mut best: Option<(usize, f64)> = None;
            gate(d, p, k, &ob, &f.cov, fr, p.katt, p.attfloor, p.rcapatt, st, None, None, |i, d2| {
                if (d.v[i] - vmed).abs() <= p.dmag && !m.iter().any(|&r| d.exp[r as usize] == d.exp[i]) && best.map_or(true, |b| d2 < b.1) { best = Some((i, d2)); } });
            if let Some((i, _)) = best {
                let mut tr = m.clone(); tr.push(i as u32);
                if let Some(g) = fit(&tr, &f.q, fr, d, p, 3, if accok { Some((&f.acc, m.len(), None)) } else { None }, Some(&ob)) {   // O1: f.acc = the sums over m at f.q; ob = orbit set of f.q
                    if g.chi / (2.0 * tr.len() as f64 - 6.0) <= p.chi2max && bound(&g.q, 1.25, p) { m = tr; f = g; accok = true; ob = orbs(&f.q, fr, p.mu)?; nts = nights_of(d, &m); added = true; }
                }
            }
        }
        if !added { break; }
    }
    loop {                                                          // outlier rejection: worst row beyond krej sigmas goes, refit
        if nights_of(d, &m).len() < p.nfinal { return None; }
        let ob = orb(&f.q, fr, p.mu)?; let mut worst = (0usize, 0.0f64);
        for (a, &i) in m.iter().enumerate() { let i = i as usize; let (e1, e2) = basis(&d.u[i]); let pr = ob.dir(d.t(i) - fr.tref, d.o(i));
            let z = (dot(&pr, &e1).powi(2) + dot(&pr, &e2).powi(2)).sqrt() / d.sig[i]; if z > worst.1 { worst = (a, z); } }
        if worst.1 <= p.krej { break; }
        m.remove(worst.0); f = fit(&m, &f.q, fr, d, p, 3, None, None)?;
    }
    let nts = nights_of(d, &m); let n = nts.len(); let tt: Vec<f64> = nts.iter().map(|&k| d.ntm[k as usize]).collect();
    let arccut = (tt[n - 1] - tt[1]).min(tt[n - 2] - tt[0]); let nu = 2.0 * m.len() as f64 - 6.0;
    if n < p.nfinal || arccut <= p.arccut || f.chi / nu > p.chi2max || !bound(&f.q, 1.0, p) { return None; }
    let ob = orb(&f.q, fr, p.mu)?; let mut ss = 0.0;
    for &i in &m { let i = i as usize; let (e1, e2) = basis(&d.u[i]); let pr = ob.dir(d.t(i) - fr.tref, d.o(i)); ss += dot(&pr, &e1).powi(2) + dot(&pr, &e2).powi(2); }
    // expected number of chance attachments: over the nights without a member, eligible rows per unit area times the area of the attachment gate
    let mut fpr = 0.0; let obf = orbs(&f.q, fr, p.mu)?; let vmed = median(m.iter().map(|&i| d.v[i as usize]).collect());     for k in 0..d.ntm.len() { if nts.binary_search(&(k as i32)).is_err() { gate(d, p, k, &obf, &f.cov, fr, p.katt, p.attfloor, p.rcapatt, st, None, Some((&mut fpr, vmed, p.dmag)), |_, _| {}); } }
    let nrow = m.len(); m.sort_unstable(); st.finals += 1;
    Some((Cand { seed, rows: m, q: f.q, fr: Frame { x: fr.x, y: fr.y, z: fr.z, tref: fr.tref }, chi: f.chi, nights: n, arccut, rms: (ss / (2.0 * nrow as f64)).sqrt() / AS, fpr }, f))
}

fn grow(si: usize, srow: &[u32], g0: f64, gd0: f64, d: &Data, p: &Par, st: &mut Ls, sc: &mut Scratch) -> Vec<Cand> {
    let mut out = Vec::new(); st.seeds += 1;
    let a = *srow.iter().min_by(|&&i, &&j| d.t(i as usize).partial_cmp(&d.t(j as usize)).unwrap()).unwrap() as usize;
    let b = *srow.iter().max_by(|&&i, &&j| d.t(i as usize).partial_cmp(&d.t(j as usize)).unwrap()).unwrap() as usize;
    let z = d.u[a]; let (x, y) = basis(&z); let fr = Frame { x, y, z, tref: d.t(a) }; let tb = d.t(b) - d.t(a);
    if !(tb > 0.0) { return out; }
    let zb = dot(&d.u[b], &z); let thb = [dot(&d.u[b], &x) / zb, dot(&d.u[b], &y) / zb];
    let (oa, ob_) = ([dot(d.o(a), &x), dot(d.o(a), &y), dot(d.o(a), &z)], [dot(d.o(b), &x), dot(d.o(b), &y), dot(d.o(b), &z)]);
    let (al, be) = (g0 * oa[0], g0 * oa[1]); let ub = [thb[0] * (1.0 - g0 * ob_[2]) + g0 * ob_[0], thb[1] * (1.0 - g0 * ob_[2]) + g0 * ob_[1]];
    let q0 = [al, be, (ub[0] * (1.0 + gd0 * tb) - al) / tb, (ub[1] * (1.0 + gd0 * tb) - be) / tb, g0, gd0];
    let f3 = match fit(srow, &q0, &fr, d, p, 8, None, None) { Some(f) => f, None => return out };
    if p.fitonly {
        let n = nights_of(d, srow).len(); let o0 = orb(&f3.q, &fr, p.mu).unwrap(); let mut ss = 0.0;
        for &i in srow { let i = i as usize; let (e1, e2) = basis(&d.u[i]); let pr = o0.dir(d.t(i) - fr.tref, d.o(i)); ss += dot(&pr, &e1).powi(2) + dot(&pr, &e2).powi(2); }
        out.push(Cand { seed: si, rows: srow.to_vec(), q: f3.q, fr, chi: f3.chi, nights: n, arccut: 0.0, rms: (ss / (2.0 * srow.len() as f64)).sqrt() / AS, fpr: 0.0 }); return out;
    }
    if (f3.chi / (2.0 * srow.len() as f64)).sqrt() > 2.0 || !bound(&f3.q, 1.25, p) || f3.cov[4][4].sqrt() > p.sgmax * f3.q[4] || tb < p.minarc { return out; }
    st.fit3 += 1;
    let t0 = std::time::Instant::now();
    let ob = match orbs(&f3.q, &fr, p.mu) { Some(o) => o, None => return out };
    let snights = nights_of(d, srow); let vmed = median(srow.iter().map(|&i| d.v[i as usize]).collect()); let tmid = 0.5 * (d.t(a) + d.t(b));
    let Scratch { cl, quads, stamp, slot, cur, ds, p0 } = sc; let mut rc = p.rcap;
    // O10: the central direction of the seed orbit on every night, eight nights at a time (O9), once for all the passes of the gate (it does not depend on rcap)
    let nn = d.ntm.len(); p0.clear(); p0.resize(nn, [0.0; 3]);
    for k in (0..nn).step_by(8) { let ix: [usize; 8] = std::array::from_fn(|j| (k + j).min(nn - 1)); let r = dirs([&ob.0; 8], ix.map(|i| d.ntm[i] - fr.tref), ix.map(|i| &d.nobs[i])); for j in 0..8 { p0[ix[j]] = r[j]; } }
    loop {
        cl.clear();
        for k in 0..d.ntm.len() {
            if snights.binary_search(&(k as i32)).is_ok() { continue; }
            gate(d, p, k, &ob, &f3.cov, &fr, p.kgate, p.pad, rc, st, Some(&p0[k]), None, |i, _| { if d.lvl[i] == 0 && (d.v[i] - vmed).abs() <= p.dmag && !srow.iter().any(|&r| d.exp[r as usize] == d.exp[i]) { cl.push(i); } });
            if cl.len() > p.maxc { break; }
        }
        if cl.len() <= p.maxc { break; }
        if !(p.rcapmin > 0.0) || rc <= p.rcapmin { st.capc += 1; break; }
        st.shrunk += 1; rc = (0.5 * rc).max(p.rcapmin);
    }
    let t1 = std::time::Instant::now(); st.ns_gate += (t1 - t0).as_nanos() as u64;
    quads.clear(); ds.clear(); let mut tr: Vec<u32> = srow.to_vec(); tr.push(0); let nt = tr.len();
    if stamp.len() != d.tt.len() { *stamp = vec![0; d.tt.len()]; *slot = vec![0; d.tt.len()]; *cur = 0; }
    if *cur == u32::MAX { stamp.fill(0); *cur = 0; }
    *cur += 1;
    for &i in cl.iter() {
        tr[nt - 1] = i as u32; st.fit4 += 1;
        // O2: the direction set of the seed solution at this row's exposure time, made once per exposure and seed
        let ti = d.ti[i] as usize; if stamp[ti] != *cur { stamp[ti] = *cur; slot[ti] = ds.len() as u32; ds.push(dset(&ob, d.tt[ti] - fr.tref, &d.to[ti])); }
        match fit(&tr, &f3.q, &fr, d, p, 6, Some((&f3.acc, nt - 1, Some(&ds[slot[ti] as usize]))), Some(&ob)) {   // O1: f3.acc = the sums over the seed rows at f3.q
            Some(f) => {
                if (f.chi / (2.0 * nt as f64)).sqrt() <= p.nrms4 && bound(&f.q, 1.25, p) {
                    quads.push(Quad { row: i as u32, night: d.night[i], g: f.q[4], gd: f.q[5], s: [f.cov[4][4], f.cov[4][5], f.cov[5][5]], q: f.q, far: (d.t(i) - tmid).abs() >= p.fardt, acc: f.acc });
                }
            }
            None => {}
        }
    }
    st.quads += quads.len() as u64;
    let t2 = std::time::Instant::now(); st.ns_fit4 += (t2 - t1).as_nanos() as u64;
    // groups of far quads (other seasons) on different nights that give the same (gamma, gamma-dot)
    let mut far: Vec<&Quad> = quads.iter().filter(|q| q.far).collect(); far.sort_by(|a, b| a.g.partial_cmp(&b.g).unwrap());
    let sfmax = far.iter().map(|q| q.s[0].sqrt()).fold(0.0, f64::max); let mut used = vec![false; far.len()];
    let mut order: Vec<usize> = (0..far.len()).collect(); order.sort_by(|&a, &b| far[a].s[0].partial_cmp(&far[b].s[0]).unwrap());
    let mut tj = 0u64;
    for &i in &order {
        if used[i] { continue; }
        let c = far[i]; let w = p.kclu * (c.s[0].sqrt() + sfmax); let mut mem: Vec<(usize, f64)> = Vec::new();   // (index in far, d2)
        let tryj = |j: usize, mem: &mut Vec<(usize, f64)>| {
            let o = far[j]; if o.night == c.night { return; }
            let (dg_, dd) = (o.g - c.g, o.gd - c.gd); let (a11, a12, a22) = (c.s[0] + o.s[0], c.s[1] + o.s[1], c.s[2] + o.s[2]);
            let d2 = (a22 * dg_ * dg_ - 2.0 * a12 * dg_ * dd + a11 * dd * dd) / (a11 * a22 - a12 * a12);
            if d2 <= p.kclu * p.kclu { match mem.iter_mut().find(|m| far[m.0].night == o.night) { Some(m) => if d2 < m.1 { *m = (j, d2); }, None => mem.push((j, d2)) } }
        };
        let mut j = i; while j > 0 && c.g - far[j - 1].g <= w { j -= 1; tryj(j, &mut mem); }
        let mut j = i + 1; while j < far.len() && far[j].g - c.g <= w { tryj(j, &mut mem); j += 1; }
        if mem.len() + 1 < p.minfar { continue; }
        if p.maxmem > 0 && mem.len() > p.maxmem { st.memcut += 1; mem.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap()); mem.truncate(p.maxmem); }
        st.centres += 1; let tj0 = std::time::Instant::now();
        let mut m: Vec<u32> = srow.to_vec(); m.push(c.row); for &(j, _) in &mem { m.push(far[j].row); }
        if let Some(mut f) = fit(&m, &c.q, &fr, d, p, 5, Some((&c.acc, nt, None)), None) {   // O1: c.acc = the sums over seed + centre at c.q
            st.joint += 1; let mut accok = true;
            // drop the worst member while the joint fit is bad (chance members), never below the seed + minfar rows
            while f.chi / (2.0 * m.len() as f64 - 6.0) > p.chi2max && m.len() > srow.len() + p.minfar {
                let o0 = match orb(&f.q, &fr, p.mu) { Some(o) => o, None => break }; let mut worst = (0usize, 0.0f64);
                for a in srow.len()..m.len() { let r = m[a] as usize; let (e1, e2) = basis(&d.u[r]); let pr = o0.dir(d.t(r) - fr.tref, d.o(r));
                    let z = (dot(&pr, &e1).powi(2) + dot(&pr, &e2).powi(2)).sqrt() / d.sig[r]; if z > worst.1 { worst = (a, z); } }
                m.remove(worst.0); match fit(&m, &f.q, &fr, d, p, 4, None, None) { Some(g) => f = g, None => { accok = false; break } }
            }
            if f.chi / (2.0 * m.len() as f64 - 6.0) <= p.chi2max {
                if let Some((cd, _)) = finish(si, m, f, accok, &fr, d, p, st) {
                    used[i] = true; for (j, q) in far.iter().enumerate() { if cd.rows.binary_search(&q.row).is_ok() { used[j] = true; } }
                    if !out.iter().any(|o: &Cand| o.rows == cd.rows) { out.push(cd); }
                }
            }
        }
        tj += tj0.elapsed().as_nanos() as u64;
    }
    st.ns_joint += tj; st.ns_clu += (t2.elapsed().as_nanos() as u64).saturating_sub(tj);
    out
}
/// One candidate set: (seed index, rows (caller's indices, in the internal (night, cell) order), q, tref [TDB mjd], frame axis z,
/// chi2, distinct nights, ARCCUT [d], rms [arcsec], expected chance attachments).
pub type Out = (usize, Vec<u32>, [f64; 6], f64, [f64; 3], f64, usize, f64, f64, f64);
pub const NPAR: usize = 28;
pub const STATS: [&str; 22] = ["rows", "nights", "seeds", "fit3", "reach", "capskip", "tested", "fit4", "quads", "capc", "centres", "joint", "scans",
                               "finals", "out", "ns_gate", "ns_fit4", "ns_clu", "ns_joint", "shrunk", "memcut", "ns_load"];

/// The growth of every seed. Rows: ra, dec [deg], t [mjd TDB], sig [rad], v [mag], night (labels 0..nn-1, every one used), exp, lvl
/// (0 = may enter the seed gate). Seeds: offsets soff (len ns + 1) into srow (row indices), start gamma sg and gamma-dot sgd.
/// q: the 28 parameters in the order of growth.PAR (rcap, pad, attfloor, rcapatt, rcapmin in arcsec). Earth: geocentre table
/// (barycentric equatorial AU, AU/d) on the uniform TDB grid et0 + k edt, positions ep and velocities ev flattened (k, 3).
/// -> (candidate sets in seed order, counters in STATS order; ns_* are nanoseconds summed over threads).
#[allow(clippy::too_many_arguments)]
pub fn run(ra: &[f64], dec: &[f64], t: &[f64], sig: &[f64], v: &[f64], night: &[i32], exp: &[i32], lvl: &[i32], nn: usize,
           soff: &[u64], srow: &[i32], sg: &[f64], sgd: &[f64], q: &[f64], et0: f64, edt: f64, ep: &[f64], ev: &[f64]) -> Result<(Vec<Out>, Vec<u64>), String> {
    let t00 = std::time::Instant::now(); let n = ra.len(); let ns = sg.len();
    if q.len() != NPAR { return Err(format!("{} parameters, expected {}", q.len(), NPAR)); }
    if [dec.len(), t.len(), sig.len(), v.len(), night.len(), exp.len(), lvl.len()].iter().any(|&k| k != n) { return Err("row arrays of different lengths".into()); }
    if soff.len() != ns + 1 || sgd.len() != ns || soff[ns] as usize != srow.len() || soff.windows(2).any(|w| w[0] > w[1]) { return Err("seed arrays inconsistent".into()); }
    if srow.iter().any(|&i| i < 0 || i as usize >= n) { return Err("seed row index out of range".into()); }
    if ep.len() != ev.len() || ep.len() % 3 != 0 || ep.len() < 6 || !(edt > 0.0) { return Err("earth table".into()); }
    if night.iter().any(|&k| k < 0 || k as usize >= nn) { return Err("night label out of range".into()); }
    if n == 0 || n >= u32::MAX as usize { return Ok((Vec::new(), vec![0; STATS.len()])); }
    let p = Par { gmin: q[0], gmax: q[1], kgate: q[2], rcap: q[3] * AS, pad: q[4] * AS, dmag: q[5], nrms4: q[6], kclu: q[7], minfar: q[8] as usize, fardt: q[9], katt: q[10], attfloor: q[11] * AS,
        rcapatt: q[12] * AS, npass: q[13] as usize, krej: q[14], nfinal: q[15] as usize, chi2max: q[16], arccut: q[17], cell: q[18], maxc: q[19] as usize,
        fitonly: q[21] != 0.0, mu: q[22], bmargin: q[23], sgmax: q[24], minarc: q[25], maxmem: q[26] as usize, rcapmin: q[27] * AS };
    // grid: flat (RA wrapped to -180..180, Dec), cells of p.cell deg; rows sorted by (night, cell)
    let wrap = |r: f64| { let m = lm::fmod(r + 180.0, 360.0); (if m < 0.0 { m + 360.0 } else { m }) - 180.0 };      // = (r + 180).rem_euclid(360) - 180
    let (ra0, ra1) = (ra.iter().map(|&r| wrap(r)).fold(f64::INFINITY, f64::min) - 0.01, ra.iter().map(|&r| wrap(r)).fold(f64::NEG_INFINITY, f64::max) + 0.01);
    let (dec0, dec1) = (dec.iter().cloned().fold(f64::INFINITY, f64::min) - 0.01, dec.iter().cloned().fold(f64::NEG_INFINITY, f64::max) + 0.01);
    let (nx, ny) = (((ra1 - ra0) / p.cell).ceil() as usize + 1, ((dec1 - dec0) / p.cell).ceil() as usize + 1);
    if nx * ny >= u32::MAX as usize { return Err("grid too large".into()); }
    let key: Vec<u32> = (0..n).into_par_iter().map(|i| ((((dec[i] - dec0) / p.cell) as usize) * nx + ((wrap(ra[i]) - ra0) / p.cell) as usize) as u32).collect();
    let mut ord: Vec<u32> = (0..n as u32).collect(); ord.par_sort_unstable_by_key(|&i| (night[i as usize], key[i as usize], i));    // keys are distinct: one order
    let (bx, by) = ((ra1 - ra0).ceil() as usize + 1, (dec1 - dec0).ceil() as usize + 1); let bw = (bx * by + 63) / 64;
    let perm = |f: &(dyn Fn(usize) -> f64 + Sync)| -> Vec<f64> { ord.par_iter().map(|&i| f(i as usize)).collect() };
    let mut d = Data { u: ord.par_iter().map(|&i| { let (r, dc) = (ra[i as usize] * DEG, dec[i as usize] * DEG); [lm::cos(dc) * lm::cos(r), lm::cos(dc) * lm::sin(r), lm::sin(dc)] }).collect(),
        ti: Vec::new(), tt: Vec::new(), to: Vec::new(), sig: Vec::new(), v: Vec::new(), exp: Vec::new(), night: ord.par_iter().map(|&i| night[i as usize]).collect(), lvl: Vec::new(), orig: Vec::new(),
        key: ord.par_iter().map(|&i| key[i as usize]).collect(), ns: vec![0; nn + 1], rs: Vec::new(), ntm: vec![0.0; nn], nobs: Vec::new(), nobs1: Vec::new(), bits: vec![0; nn * bw], nx, ny, ra0, dec0, bx, by, bw,
        et0, edt, ep: ep.to_vec(), ev: ev.to_vec() };
    for &i in &ord { let i = i as usize; let k = night[i] as usize; d.ns[k + 1] += 1; let b = ((dec[i] - dec0) as usize) * bx + (wrap(ra[i]) - ra0) as usize; d.bits[k * bw + b / 64] |= 1 << (b % 64); }
    drop(key);
    let ts = perm(&|i| t[i]);                                                              // times in sorted row order
    for (i, &t) in ts.iter().enumerate() { d.ntm[d.night[i] as usize] += t; }               // night means: summed in sorted row order, as the frozen loader
    for k in 0..nn { if d.ns[k + 1] == 0 { return Err(format!("night label {} has no row", k)); } d.ntm[k] /= d.ns[k + 1] as f64; d.ns[k + 1] += d.ns[k]; }
    d.rs = vec![0u32; nn * (ny + 1)];
    for k in 0..nn { let mut i = d.ns[k]; for iy in 0..=ny { while i < d.ns[k + 1] && (d.key[i] as usize) < iy * nx { i += 1; } d.rs[k * (ny + 1) + iy] = i as u32; } }
    let mut tb: Vec<u64> = ts.par_iter().map(|t| t.to_bits()).collect(); tb.par_sort_unstable(); tb.dedup();   // distinct exposure times (bit patterns)
    d.ti = ts.par_iter().map(|t| tb.binary_search(&t.to_bits()).unwrap() as u32).collect(); d.tt = tb.iter().map(|&b| f64::from_bits(b)).collect(); drop(ts);
    d.to = d.tt.par_iter().map(|&t| obs(d.et0, d.edt, &d.ep, &d.ev, t)).collect();
    d.nobs = d.ntm.iter().map(|&t| obs(d.et0, d.edt, &d.ep, &d.ev, t)).collect(); d.nobs1 = d.ntm.iter().map(|&t| obs(d.et0, d.edt, &d.ep, &d.ev, t + 0.1)).collect();
    d.sig = perm(&|i| sig[i]); d.v = perm(&|i| v[i]);
    d.exp = ord.par_iter().map(|&i| exp[i as usize]).collect(); d.lvl = ord.par_iter().map(|&i| lvl[i as usize] as u8).collect();
    let srow: Vec<u32> = { let mut inv = vec![0u32; n]; for (a, &i) in ord.iter().enumerate() { inv[i as usize] = a as u32; } srow.iter().map(|&i| inv[i as usize]).collect() };
    d.orig = ord;
    let st = Stat::default(); let tl = t00.elapsed().as_nanos() as u64;
    let res: Vec<Vec<Cand>> = (0..ns).into_par_iter().map(|s| {
        let mut ls = Ls::default();
        let out = SC.with(|sc| grow(s, &srow[soff[s] as usize..soff[s + 1] as usize], sg[s], sgd[s], &d, &p, &mut ls, &mut sc.borrow_mut()));
        st.add(&ls); out
    }).collect();
    let out: Vec<Out> = res.into_iter().flatten().map(|c| (c.seed, c.rows.iter().map(|&i| d.orig[i as usize]).collect(), c.q, c.fr.tref, c.fr.z, c.chi, c.nights, c.arccut, c.rms, c.fpr)).collect();
    let g = |a: &AtomicU64| a.load(Relaxed);
    let stat = vec![n as u64, nn as u64, g(&st.seeds), g(&st.fit3), g(&st.reach), g(&st.capskip), g(&st.tested), g(&st.fit4), g(&st.quads), g(&st.capc), g(&st.centres), g(&st.joint), g(&st.scans),
        g(&st.finals), out.len() as u64, g(&st.ns_gate), g(&st.ns_fit4), g(&st.ns_clu), g(&st.ns_joint), g(&st.shrunk), g(&st.memcut), tl];
    Ok((out, stat))
}

