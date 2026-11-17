//! Anchor linker for dense tiles (``orbitsift.dense``): the survey's ``dlcore`` core with its input and output
//! changed (numpy arrays in, Python lists out, threads from the global rayon pool) and six exact speed-ups, S1-S6
//! (S1 in ``run``, S2 in ``anchor``, S3 ``pairwin2``, S4 ``fit_l``/``cov_l``, S5 in ``grow``, S6 in ``run``): the same
//! links, in the same order, about 4-5 times faster on seed-rich tiles. The Python code ``dense._link_py`` is the
//! frozen algorithm step by step; ``tests/test_dense.py`` checks both against links made by the survey's own binary.
use rayon::prelude::*;

const K2: f64 = 2.9591220828559115e-4; // GM_sun, AU^3 / day^2
const AS: f64 = std::f64::consts::PI / 180.0 / 3600.0;
const F_SEED: i32 = 1; // may be part of a seed triple (a, b, c)
const F_MERGED: i32 = 2; // catalogue row made of >= 2 same-night detections (intra-night confirmed)
const F_U: i32 = 4; // no other deep exposure of the same night covers it
const VE: f64 = 0.0176; // max observer speed, AU / day (orbit + rotation)

struct Par { gmin: f64, gmax: f64, dtmax: f64, nmin: usize, dmag: f64, ktri: f64, kext: f64, nrms_max: f64, rcap: f64, k: usize, maxb: usize,
    maxc: usize, dtext: f64, rcov: f64, vcov: f64, dcov: f64, bmargin: f64, veto: bool, npass: usize, nminu: usize, sigcap: f64,
    dtint: f64, bcstrong: bool, rmiss: f64 }

struct Grid { x0: f64, y0: f64, cs: f64, nx: usize, ny: usize, start: Vec<u32>, idx: Vec<u32> }
impl Grid {
    fn build(x: &[f64], y: &[f64], lo: usize, hi: usize, bb: [f64; 4]) -> Grid {
        let n = (hi - lo).max(1) as f64;
        let cs = (2.0 * (bb[1] - bb[0]) * (bb[3] - bb[2]) / n).sqrt().clamp(3.0 * AS, 100.0 * AS); // ~2 rows per cell
        let (nx, ny) = (((bb[1] - bb[0]) / cs) as usize + 1, ((bb[3] - bb[2]) / cs) as usize + 1);
        let cell = |i: usize| (((y[i] - bb[2]) / cs) as usize).min(ny - 1) * nx + (((x[i] - bb[0]) / cs) as usize).min(nx - 1);
        let mut start = vec![0u32; nx * ny + 1];
        for i in lo..hi { start[cell(i) + 1] += 1; }
        for c in 0..nx * ny { start[c + 1] += start[c]; }
        let (mut pos, mut idx) = (start.clone(), vec![0u32; hi - lo]);
        for i in lo..hi { let c = cell(i); idx[pos[c] as usize] = i as u32; pos[c] += 1; }
        Grid { x0: bb[0], y0: bb[2], cs, nx, ny, start, idx }
    }
    #[inline]
    fn span(&self, b: &[f64; 4]) -> Option<(usize, usize, usize, usize)> {
        let f = |v: f64, o: f64| ((v - o) / self.cs).floor() as isize;
        let (ia, ib, ja, jb) = (f(b[0], self.x0), f(b[1], self.x0), f(b[2], self.y0), f(b[3], self.y0));
        if ib < 0 || jb < 0 || ia >= self.nx as isize || ja >= self.ny as isize { return None; }
        Some((ia.max(0) as usize, (ib as usize).min(self.nx - 1), ja.max(0) as usize, (jb as usize).min(self.ny - 1)))
    }
    #[inline]
    fn each(&self, b: &[f64; 4], mut f: impl FnMut(usize)) { // every row in the cells touching the box [x0, x1, y0, y1]
        if let Some((ia, ib, ja, jb)) = self.span(b) {
            for j in ja..=jb { for &k in &self.idx[self.start[j * self.nx + ia] as usize..self.start[j * self.nx + ib + 1] as usize] { f(k as usize); } }
        }
    }
    #[inline]
    fn count(&self, b: &[f64; 4]) -> usize {
        self.span(b).map_or(0, |(ia, ib, ja, jb)| (ja..=jb).map(|j| (self.start[j * self.nx + ib + 1] - self.start[j * self.nx + ia]) as usize).sum())
    }
}

struct D { n: usize, nn: usize, p: Par, x: Vec<f64>, y: Vec<f64>, t: Vec<f64>, ex: Vec<f64>, ey: Vec<f64>, ez: Vec<f64>, sig: Vec<f64>, v: Vec<f64>,
    night: Vec<i32>, exp: Vec<i32>, fl: Vec<i32>, ecx: Vec<f64>, ecy: Vec<f64>, et: Vec<f64>, edep: Vec<f64>, eex: Vec<f64>, eey: Vec<f64>, eez: Vec<f64>,
    enight: Vec<i32>, ntm: Vec<f64>, i0: Vec<usize>, i1: Vec<usize>, nexp: Vec<Vec<usize>>, grids: Vec<Grid>, part: Vec<Vec<u32>>,
    glo: f64, ghi: f64, gdm: f64 }
impl D {
    #[inline] fn e(&self, i: usize) -> [f64; 3] { [self.ex[i], self.ey[i], self.ez[i]] }
    #[inline] fn w(&self, i: usize) -> (f64, f64) { (self.ex[i] - self.x[i] * self.ez[i], self.ey[i] - self.y[i] * self.ez[i]) }
    #[inline] fn strong(&self, i: usize) -> bool { self.fl[i] & (F_MERGED | F_U) != 0 || !self.part[i].is_empty() }
}
#[inline] fn rho(g: f64) -> f64 { g * (2.0 * K2 * g).sqrt() } // bound limit on the angular rate, rad / day

/// same-night or cross-night pair inside the bound-orbit rate window for some gamma in [glo, ghi] (gdot ignored: < 1% of rho)
fn pairwin(d: &D, i: usize, j: usize) -> bool {
    let dt = (d.t[j] - d.t[i]).abs();
    let (ax, ay) = (d.x[j] - d.x[i], d.y[j] - d.y[i]);
    let (wi, wj) = (d.w(i), d.w(j));
    let (bx, by) = (wj.0 - wi.0, wj.1 - wi.1);
    let tol = d.p.ktri * (d.sig[i] * d.sig[i] + d.sig[j] * d.sig[j]).sqrt();
    let b2 = bx * bx + by * by;
    let gs = if b2 > 0.0 { (-(ax * bx + ay * by) / b2).clamp(d.glo, d.ghi) } else { d.glo };
    // ponytail: 8 gamma samples + the closest-approach gamma instead of the exact minimum; exact root finding if the window must be sharper
    for k in 0..9 {
        let g = if k < 8 { d.glo + (d.ghi - d.glo) * k as f64 / 7.0 } else { gs };
        let (rx, ry) = (ax + g * bx, ay + g * by);
        if (rx * rx + ry * ry).sqrt() <= d.p.bmargin * rho(g) * dt + tol { return true; }
    }
    false
}

/// S3: the same boolean as `pairwin`, cheaper.  `br[k]` = bmargin * rho(g_k) of the 8 fixed gamma samples
/// (same expressions), `brmax` = bmargin * rho(ghi).  The closest-approach sample (k = 8 in pairwin) is tried first: if it passes the
/// answer is true as there; if its distance exceeds the largest possible threshold (rho grows with gamma, the closest-approach gamma
/// minimises the distance over [glo, ghi]) by more than 1e-6 relative, no sample can pass.  Otherwise the 8 samples are tried as there.
#[inline]
fn pairwin2(d: &D, i: usize, j: usize, gk: &[f64; 8], br: &[f64; 8], brmax: f64) -> bool {
    let dt = (d.t[j] - d.t[i]).abs();
    let (ax, ay) = (d.x[j] - d.x[i], d.y[j] - d.y[i]);
    let (wi, wj) = (d.w(i), d.w(j));
    let (bx, by) = (wj.0 - wi.0, wj.1 - wi.1);
    let tol = d.p.ktri * (d.sig[i] * d.sig[i] + d.sig[j] * d.sig[j]).sqrt();
    let b2 = bx * bx + by * by;
    let gs = if b2 > 0.0 { (-(ax * bx + ay * by) / b2).clamp(d.glo, d.ghi) } else { d.glo };
    let (rx, ry) = (ax + gs * bx, ay + gs * by);
    let ds = (rx * rx + ry * ry).sqrt();
    if ds <= d.p.bmargin * rho(gs) * dt + tol { return true; }
    if ds > (brmax * dt + tol) * (1.0 + 1e-6) { return false; }
    for k in 0..8 {
        let (rx, ry) = (ax + gk[k] * bx, ay + gk[k] * by);
        if (rx * rx + ry * ry).sqrt() <= br[k] * dt + tol { return true; }
    }
    false
}

/// closed-form three-point test (gdot = 0): is detection m on the line through i and j for some gamma in [glo, ghi]?
fn three(d: &D, i: usize, m: usize, j: usize) -> bool {
    let f = (d.t[m] - d.t[i]) / (d.t[j] - d.t[i]);
    let (wi, wm, wj) = (d.w(i), d.w(m), d.w(j));
    let (r0x, r0y) = (d.x[m] - d.x[i] - f * (d.x[j] - d.x[i]), d.y[m] - d.y[i] - f * (d.y[j] - d.y[i]));
    let (r1x, r1y) = (wm.0 - wi.0 - f * (wj.0 - wi.0), wm.1 - wi.1 - f * (wj.1 - wi.1));
    let r2 = r1x * r1x + r1y * r1y;
    let g = if r2 > 0.0 { (-(r0x * r1x + r0y * r1y) / r2).clamp(d.glo, d.ghi) } else { d.glo };
    let (rx, ry) = (r0x + g * r1x, r0y + g * r1y);
    let tol = d.p.ktri * (d.sig[m] * d.sig[m] + (1.0 - f) * (1.0 - f) * d.sig[i] * d.sig[i] + f * f * d.sig[j] * d.sig[j]).sqrt();
    rx * rx + ry * ry <= tol * tol
}

/// three nights: least |R0 + g R1 + gd R2| over the box [glo, ghi] x [-gdm, gdm]; Some((g, gd)) if within the tolerance
fn triple(d: &D, a: usize, b: usize, c: usize) -> Option<(f64, f64)> {
    let (tb, tc) = (d.t[b] - d.t[a], d.t[c] - d.t[a]);
    let f = tc / tb;
    let (wa, wb, wc) = (d.w(a), d.w(b), d.w(c));
    let r0 = (d.x[c] - d.x[a] - f * (d.x[b] - d.x[a]), d.y[c] - d.y[a] - f * (d.y[b] - d.y[a]));
    let r1 = (wc.0 - wa.0 - f * (wb.0 - wa.0), wc.1 - wa.1 - f * (wb.1 - wa.1));
    let r2 = (tc * (d.x[c] - d.x[b]), tc * (d.y[c] - d.y[b]));
    let tol = d.p.ktri * (d.sig[c] * d.sig[c] + (1.0 - f) * (1.0 - f) * d.sig[a] * d.sig[a] + f * f * d.sig[b] * d.sig[b]).sqrt();
    let (n1, n2) = (r1.0 * r1.0 + r1.1 * r1.1, r2.0 * r2.0 + r2.1 * r2.1);
    let det = r1.0 * r2.1 - r1.1 * r2.0;
    if det.abs() > 1e-12 * (n1 * n2).sqrt() {
        let (g, gd) = ((-r0.0 * r2.1 + r0.1 * r2.0) / det, (-r1.0 * r0.1 + r1.1 * r0.0) / det);
        if g >= d.glo && g <= d.ghi && gd.abs() <= d.gdm { return Some((g, gd)); }
    }
    let mut best = (f64::INFINITY, 0.0, 0.0);
    for &g in &[d.glo, d.ghi] {
        let v = (r0.0 + g * r1.0, r0.1 + g * r1.1);
        let gd = if n2 > 0.0 { (-(v.0 * r2.0 + v.1 * r2.1) / n2).clamp(-d.gdm, d.gdm) } else { 0.0 };
        let q = (v.0 + gd * r2.0).powi(2) + (v.1 + gd * r2.1).powi(2);
        if q < best.0 { best = (q, g, gd); }
    }
    for &gd in &[-d.gdm, d.gdm] {
        let v = (r0.0 + gd * r2.0, r0.1 + gd * r2.1);
        let g = if n1 > 0.0 { (-(v.0 * r1.0 + v.1 * r1.1) / n1).clamp(d.glo, d.ghi) } else { d.glo };
        let q = (v.0 + g * r1.0).powi(2) + (v.1 + g * r1.1).powi(2);
        if q < best.0 { best = (q, g, gd); }
    }
    if best.0 <= tol * tol { Some((best.1, best.2)) } else { None }
}

/// Bernstein-Khushalani model: (x, y) and the Jacobian rows for p = (a, b, adot, bdot, g, gdot) at time offset tau, observer e
#[inline]
fn jac(p: &[f64; 6], tau: f64, e: [f64; 3]) -> ([f64; 6], [f64; 6], f64, f64) {
    let (g, t2) = (p[4], tau * tau);
    let c = 0.5 * K2 * g * g * g * t2;
    let cg = 1.5 * K2 * g * g * t2;
    let den = 1.0 + p[5] * tau - c - g * e[2];
    let x = (p[0] * (1.0 - c) + p[2] * tau - g * e[0]) / den;
    let y = (p[1] * (1.0 - c) + p[3] * tau - g * e[1]) / den;
    ([(1.0 - c) / den, 0.0, tau / den, 0.0, (-p[0] * cg - e[0] + x * (cg + e[2])) / den, -x * tau / den],
     [0.0, (1.0 - c) / den, 0.0, tau / den, (-p[1] * cg - e[1] + y * (cg + e[2])) / den, -y * tau / den], x, y)
}
#[inline]
fn solve_l(l: &[[f64; 6]; 6], s: &[f64; 6], rhs: [f64; 6]) -> [f64; 6] {
    let mut z = [0.0f64; 6];
    for a in 0..6 { let mut v = rhs[a] * s[a]; for k in 0..a { v -= l[a][k] * z[k]; } z[a] = v / l[a][a]; }
    for a in (0..6).rev() { let mut v = z[a]; for k in a + 1..6 { v -= l[k][a] * z[k]; } z[a] = v / l[a][a]; }
    for a in 0..6 { z[a] *= s[a]; }
    z
}

#[inline]
fn cov_l(l: &[[f64; 6]; 6], s: &[f64; 6]) -> [[f64; 6]; 6] {
    let mut cov = [[0.0f64; 6]; 6];
    for a in 0..6 { let mut u = [0.0f64; 6]; u[a] = 1.0; let z = solve_l(l, s, u); for b in 0..6 { cov[b][a] = z[b]; } }
    cov
}

/// Gauss-Newton with priors g ~ N(gs, gsig), gdot ~ N(0, gdsig), `iters` steps; returns (chi2 of the residuals at the final p,
/// Cholesky factor and scales of the normal matrix: `cov_l` gives the covariance). S4: the covariance (6 solves) is computed only
/// for the fits that are kept; every number that is used is the same.
fn fit_l(d: &D, m: &[u32], tref: f64, p: &mut [f64; 6], pri: (f64, f64, f64), iters: usize) -> Option<(f64, [[f64; 6]; 6], [f64; 6])> {
    for it in 0..=iters {
        let (mut nm, mut gv, mut chi) = ([[0.0f64; 6]; 6], [0.0f64; 6], 0.0);
        for &i in m {
            let i = i as usize;
            let (jx, jy, x, y) = jac(p, d.t[i] - tref, d.e(i));
            let w = 1.0 / (d.sig[i] * d.sig[i]);
            let (rx, ry) = (d.x[i] - x, d.y[i] - y);
            chi += w * (rx * rx + ry * ry);
            for a in 0..6 {
                gv[a] += w * (jx[a] * rx + jy[a] * ry);
                for b in a..6 { nm[a][b] += w * (jx[a] * jx[b] + jy[a] * jy[b]); }
            }
        }
        nm[4][4] += 1.0 / (pri.1 * pri.1); gv[4] += (pri.0 - p[4]) / (pri.1 * pri.1);
        nm[5][5] += 1.0 / (pri.2 * pri.2); gv[5] -= p[5] / (pri.2 * pri.2);
        let mut s = [0.0f64; 6];
        for a in 0..6 { if nm[a][a] <= 0.0 { return None; } s[a] = 1.0 / nm[a][a].sqrt(); }
        let mut l = [[0.0f64; 6]; 6]; // Cholesky of the scaled matrix
        for a in 0..6 {
            for b in 0..=a {
                let mut v = nm[b][a] * s[a] * s[b];
                for k in 0..b { v -= l[a][k] * l[b][k]; }
                if a == b { if v <= 1e-13 { return None; } l[a][a] = v.sqrt(); } else { l[a][b] = v / l[b][b]; }
            }
        }
        if it == iters { return Some((chi, l, s)); }
        let dp = solve_l(&l, &s, gv);
        for a in 0..6 { p[a] += dp[a]; }
    }
    None
}

#[inline]
fn pcov(jx: &[f64; 6], jy: &[f64; 6], cov: &[[f64; 6]; 6]) -> (f64, f64, f64, f64) { // J cov J^T and its largest eigenvalue
    let (mut c11, mut c12, mut c22) = (0.0, 0.0, 0.0);
    for a in 0..6 { for b in 0..6 { c11 += jx[a] * cov[a][b] * jx[b]; c12 += jx[a] * cov[a][b] * jy[b]; c22 += jy[a] * cov[a][b] * jy[b]; } }
    let h = 0.5 * (c11 - c22);
    (c11, c12, c22, 0.5 * (c11 + c22) + (h * h + c12 * c12).sqrt())
}

fn vmed(d: &D, m: &[u32]) -> f64 {
    let mut v: Vec<f64> = m.iter().map(|&i| d.v[i as usize]).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = v.len();
    if k % 2 == 1 { v[k / 2] } else { 0.5 * (v[k / 2 - 1] + v[k / 2]) }
}

struct Link { m: Vec<u32>, p: [f64; 6], tref: f64, nrms: f64, rms: f64, nights: usize, tn: usize, found: usize, expn: usize, intra_n: usize, intra_c: usize, vmed: f64 }

/// seed (a, b, c) with the closed-form (g, gd): fit, extension over the other nights, final checks, evidence
fn grow(d: &D, a: usize, b: usize, c: usize, g: f64, gd: f64, st: &mut [u64; 12]) -> Option<Link> {
    let par = &d.p;
    let tref = d.t[a];
    let (wa, wb) = (d.w(a), d.w(b));
    let tb = d.t[b] - tref;
    let ua = (d.x[a] + g * wa.0, d.y[a] + g * wa.1);
    let ub = (d.x[b] + g * wb.0 + gd * tb * d.x[b], d.y[b] + g * wb.1 + gd * tb * d.y[b]);
    let mut p = [ua.0, ua.1, (ub.0 - ua.0) / tb, (ub.1 - ua.1) / tb, g, gd];
    let gm = 0.5 * (par.gmin + par.gmax);
    let pri = (gm, 0.5 * (par.gmax - par.gmin), 0.5 * rho(gm)); // one prior for every fit: the result depends only on (members, tref)
    let mut m: Vec<u32> = vec![a as u32, b as u32, c as u32];
    st[4] += 1;
    let (chi, l0, s0) = fit_l(d, &m, tref, &mut p, pri, 6)?;
    let bound = |p: &[f64; 6], k: f64| p[4] >= d.glo && p[4] <= d.ghi && p[2] * p[2] + p[3] * p[3] + p[5] * p[5] <= (k * par.bmargin * rho(p[4])).powi(2);
    if (chi / 6.0).sqrt() > par.nrms_max || !bound(&p, 1.25) { return None; }
    let mut cov = cov_l(&l0, &s0);
    st[5] += 1;
    let mut cands: Vec<(f64, usize)> = Vec::new();
    let mut vm = vmed(d, &m); // S5: recomputed when a member is added, not for every night
    for _ in 0..par.npass {
        let (mut t0, mut t1) = (f64::INFINITY, f64::NEG_INFINITY);
        for &i in &m { t0 = t0.min(d.t[i as usize]); t1 = t1.max(d.t[i as usize]); }
        let mut nts: Vec<usize> = (0..d.nn).filter(|&k| d.ntm[k] >= t0 - par.dtext && d.ntm[k] <= t1 + par.dtext).collect();
        nts.sort_by(|&u, &v| ((d.ntm[u] - tref).abs(), u).partial_cmp(&((d.ntm[v] - tref).abs(), v)).unwrap());
        let mut added = false;
        for &k in &nts {
            let (r0, r1) = (d.i0[k], d.i1[k]);
            let (jx, jy, xa, ya) = jac(&p, d.t[r0] - tref, d.e(r0));
            let (c11, c12, c22, lmax) = pcov(&jx, &jy, &cov);
            if par.kext * lmax.sqrt() > par.rcap { continue; }
            let rad = par.rcap.min(par.kext * (lmax + par.sigcap * par.sigcap).sqrt()) + AS;
            let (_, _, xb, yb) = jac(&p, d.t[r1] - tref, d.e(r1));
            cands.clear();
            d.grids[k].each(&[xa.min(xb) - rad, xa.max(xb) + rad, ya.min(yb) - rad, ya.max(yb) + rad], |i| {
                if (d.v[i] - vm).abs() > par.dmag || m.iter().any(|&q| q as usize == i || d.exp[q as usize] == d.exp[i]) { return; }
                let (_, _, x, y) = jac(&p, d.t[i] - tref, d.e(i));
                let (rx, ry) = (d.x[i] - x, d.y[i] - y);
                let s2 = d.sig[i] * d.sig[i];
                let (a11, a22) = (c11 + s2, c22 + s2);
                let q = (a22 * rx * rx - 2.0 * c12 * rx * ry + a11 * ry * ry) / (a11 * a22 - c12 * c12);
                if q <= par.kext * par.kext && rx * rx + ry * ry <= par.rcap * par.rcap { cands.push((q, i)); }
            });
            cands.sort_by(|u, v| u.partial_cmp(v).unwrap());
            let mut fails = 0;
            for &(_, i) in &cands {
                if m.iter().any(|&q| d.exp[q as usize] == d.exp[i]) { continue; }
                let mut p2 = p;
                m.push(i as u32);
                st[6] += 1;
                match fit_l(d, &m, tref, &mut p2, pri, 3) {
                    Some((chi, l, s)) if (chi / (2 * m.len()) as f64).sqrt() <= par.nrms_max && p2[4] >= d.glo && p2[4] <= d.ghi => { p = p2; cov = cov_l(&l, &s); added = true; vm = vmed(d, &m); }
                    _ => { m.pop(); fails += 1; if fails >= 4 { break; } }
                }
            }
        }
        if !added { break; }
    }
    if m.len() < par.nmin { return None; }
    let (chi, l1, s1) = fit_l(d, &m, tref, &mut p, pri, 6)?;
    let nrms = (chi / (2 * m.len()) as f64).sqrt();
    if nrms > par.nrms_max || !bound(&p, 1.0) { return None; }
    let cov = cov_l(&l1, &s1);
    m.sort_unstable();
    // nights, intra-night evidence
    let vm = vmed(d, &m);
    let (mut nights, mut tn, mut intra_n, mut intra_c, mut r2) = (0, 0, 0, 0, 0.0);
    let (mut t0, mut t1) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut k = 0;
    while k < m.len() { // members are sorted by row = by night
        let n = d.night[m[k] as usize];
        let mut e = k;
        while e < m.len() && d.night[m[e] as usize] == n { e += 1; }
        nights += 1;
        let multi = e - k >= 2;
        if multi || m[k..e].iter().any(|&i| d.fl[i as usize] & F_MERGED != 0) { tn += 1; }
        for &i in &m[k..e] {
            let i = i as usize;
            let (_, _, x, y) = jac(&p, d.t[i] - tref, d.e(i));
            r2 += (d.x[i] - x).powi(2) + (d.y[i] - y).powi(2);
            t0 = t0.min(d.t[i]); t1 = t1.max(d.t[i]);
            if d.fl[i] & F_MERGED != 0 { intra_n += 1; intra_c += 1; continue; }
            let cov_other = d.nexp[n as usize].iter().any(|&x| x as i32 != d.exp[i] && (d.et[x] - d.t[i]).abs() > par.dtint && d.edep[x] > vm + 0.3
                && (d.ecx[x] - d.x[i]).hypot(d.ecy[x] - d.y[i]) <= par.rmiss);
            if cov_other { intra_n += 1; if multi { intra_c += 1; } }
        }
        k = e;
    }
    let rms = (r2 / (2 * m.len()) as f64).sqrt() / AS;
    if nights < par.nmin || (tn == 0 && nights < par.nminu) { return None; }
    // completeness: nights with a deep exposure on the predicted position (prediction good to 5") vs nights with a member
    let mut expd: Vec<i32> = Vec::new();
    for e in 0..d.et.len() {
        if d.et[e] < t0 - 5.0 || d.et[e] > t1 + 5.0 || !(d.edep[e] > vm + 0.3) { continue; }
        let (jx, jy, x, y) = jac(&p, d.et[e] - tref, [d.eex[e], d.eey[e], d.eez[e]]);
        if (x - d.ecx[e]).hypot(y - d.ecy[e]) > par.rmiss || pcov(&jx, &jy, &cov).3.sqrt() > 5.0 * AS { continue; }
        if !expd.contains(&d.enight[e]) { expd.push(d.enight[e]); }
    }
    let found = expd.iter().filter(|&&n| m.iter().any(|&i| d.night[i as usize] == n)).count();
    let expn = expd.len();
    if par.veto && ((expn > 0 && (found as f64) < 0.7 * expn as f64 && found + 1 < expn)
        || (intra_c == 0 && (intra_n >= 2 || (intra_n == 1 && rms >= 0.15)))) { st[8] += 1; return None; }
    Some(Link { m, p, tref, nrms, rms, nights, tn, found, expn, intra_n, intra_c, vmed: vm })
}

/// all seeds of anchor a: K nearest covering nights, base b in the bound-orbit capsule, third night c in the (g, gd) strip
fn anchor(d: &D, a: usize, out: &mut Vec<Link>, st: &mut [u64; 12], bs: &mut Vec<usize>, cs: &mut Vec<usize>) {
    let par = &d.p;
    let is_t = d.fl[a] & F_MERGED != 0 || !d.part[a].is_empty();
    if d.fl[a] & F_SEED == 0 || !(is_t || d.fl[a] & F_U != 0) { return; }
    st[0] += 1;
    let strong = !is_t || par.bcstrong;
    let na = d.night[a] as usize;
    let mut nl: Vec<usize> = Vec::new();
    let (mut lo, mut hi) = (na as isize - 1, na + 1);
    while nl.len() < par.k {
        let dl = if lo >= 0 { (d.ntm[lo as usize] - d.t[a]).abs() } else { f64::INFINITY };
        let dh = if hi < d.nn { (d.ntm[hi] - d.t[a]).abs() } else { f64::INFINITY };
        if dl.min(dh) > par.dtmax { break; }
        let k = if dl <= dh { lo -= 1; (lo + 1) as usize } else { hi += 1; hi - 1 };
        if d.nexp[k].iter().any(|&e| d.edep[e] >= d.v[a] - par.dcov && (d.ecx[e] - d.x[a]).hypot(d.ecy[e] - d.y[a]) <= par.rcov + par.vcov * (d.et[e] - d.t[a]).abs()) { nl.push(k); }
    }
    let tolm = par.ktri * 3f64.sqrt() * par.sigcap + 2.0 * AS;
    let ok = |i: usize| d.fl[i] & F_SEED != 0 && (d.v[i] - d.v[a]).abs() <= par.dmag && (!strong || d.strong(i));
    let (mut gk, mut br) = ([0.0f64; 8], [0.0f64; 8]);
    for k in 0..8 { gk[k] = d.glo + (d.ghi - d.glo) * k as f64 / 7.0; br[k] = par.bmargin * rho(gk[k]); }
    let brmax = par.bmargin * rho(d.ghi);
    let (xa, ya, wa) = (d.x[a], d.y[a], d.w(a));
    for bi in 0..nl.len() {
        let nb = nl[bi];
        // capsule: union over gamma of the discs of radius rho |dt| around the parallax-shifted position of a
        let mut bb = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        for &r in &[d.i0[nb], d.i1[nb]] {
            let (dt, e) = ((d.t[r] - d.t[a]).abs(), d.e(r));
            let rad = 1.05 * par.bmargin * rho(d.ghi) * dt / (1.0 - d.ghi * e[2].abs()) + tolm + 3.0 * AS;
            for &g in &[d.glo, 0.5 * (d.glo + d.ghi), d.ghi] {
                let den = 1.0 - g * e[2];
                let (cx, cy) = ((d.x[a] * (1.0 - g * d.ez[a]) + g * (d.ex[a] - e[0])) / den, (d.y[a] * (1.0 - g * d.ez[a]) + g * (d.ey[a] - e[1])) / den);
                bb = [bb[0].min(cx - rad), bb[1].max(cx + rad), bb[2].min(cy - rad), bb[3].max(cy + rad)];
            }
        }
        if d.grids[nb].count(&bb) > par.maxb { st[9] += 1; continue; }
        bs.clear();
        d.grids[nb].each(&bb, |b| {
            st[1] += 1;
            if ok(b) && pairwin2(d, a, b, &gk, &br, brmax) && (d.fl[a] & F_MERGED != 0 || d.part[a].is_empty() || d.part[a].iter().any(|&q| three(d, a, q as usize, b))) { bs.push(b); }
        });
        st[2] += bs.len() as u64;
        for ci in bi + 1..nl.len() {
            let nc = nl[ci];
            if (d.ntm[nc] - d.ntm[nb]).abs() > par.dtmax { continue; }
            let (g, r0, r1) = (&d.grids[nc], d.i0[nc], d.i1[nc]);
            let ends = [(d.t[r0] - d.t[a], d.e(r0)), (d.t[r1] - d.t[a], d.e(r1))];
            // S2: the strip of the third night, same boxes and cells as the frozen core (8 x `predc` per segment
            // there, as in dense._link_py).  Here: what depends only on (a, b) or on the gamma node is computed once, and the node shared by two consecutive
            // segments is evaluated once.  Every prediction is the same expression tree as `predc`; min(q - tolm) = min(q) - tolm
            // (rounding is monotonic), so the boxes are the same numbers.
            let (tc0, ec0, tc1, ec1) = (ends[0].0, ends[0].1, ends[1].0, ends[1].1);
            for &b in bs.iter() {
                let tb = d.t[b] - d.t[a];
                let (f0, f1) = (tc0 / tb, tc1 / tb);
                let (xb, yb, wb) = (d.x[b], d.y[b], d.w(b));
                // predc(a, b, gg, gd, tc, ec) for both ends -> box of the 2 points (gd fixed)
                let pred2 = |gg: f64, gd: f64| -> [(f64, f64); 2] {
                    let ua = (xa + gg * wa.0, ya + gg * wa.1);
                    let ub = (xb + gg * wb.0 + gd * tb * xb, yb + gg * wb.1 + gd * tb * yb);
                    let (dx, dy) = (ub.0 - ua.0, ub.1 - ua.1);
                    let (den0, den1) = (1.0 + gd * tc0 - gg * ec0[2], 1.0 + gd * tc1 - gg * ec1[2]);
                    [((ua.0 + f0 * dx - gg * ec0[0]) / den0, (ua.1 + f0 * dy - gg * ec0[1]) / den0),
                     ((ua.0 + f1 * dx - gg * ec1[0]) / den1, (ua.1 + f1 * dy - gg * ec1[1]) / den1)]
                };
                let node = |gg: f64| -> [f64; 4] {
                    let (q, r) = (pred2(gg, -d.gdm), pred2(gg, d.gdm));
                    [q[0].0.min(q[1].0).min(r[0].0).min(r[1].0), q[0].0.max(q[1].0).max(r[0].0).max(r[1].0),
                     q[0].1.min(q[1].1).min(r[0].1).min(r[1].1), q[0].1.max(q[1].1).max(r[0].1).max(r[1].1)]
                };
                let (pa, pb) = (pred2(d.glo, 0.0)[0], pred2(d.ghi, 0.0)[0]);
                let ns = (((pa.0 - pb.0).hypot(pa.1 - pb.1) / (4.0 * g.cs)).ceil() as usize).clamp(1, 64);
                cs.clear();
                let mut cnt = 0;
                let mut n0 = node(d.glo + (d.ghi - d.glo) * 0 as f64 / ns as f64);
                for s in 0..ns {
                    let n1 = node(d.glo + (d.ghi - d.glo) * (s + 1) as f64 / ns as f64);
                    let bb = [n0[0].min(n1[0]) - tolm, n0[1].max(n1[1]) + tolm, n0[2].min(n1[2]) - tolm, n0[3].max(n1[3]) + tolm];
                    n0 = n1;
                    if let Some((ia, ib, ja, jb)) = g.span(&bb) {
                        for j in ja..=jb { cnt += (g.start[j * g.nx + ib + 1] - g.start[j * g.nx + ia]) as usize; }
                        if cnt > par.maxc { break; }
                        for j in ja..=jb { for &k in &g.idx[g.start[j * g.nx + ia] as usize..g.start[j * g.nx + ib + 1] as usize] { cs.push(k as usize); } }
                    }
                }
                if cnt > par.maxc { st[10] += 1; continue; }
                if cs.is_empty() { continue; }
                cs.sort_unstable(); cs.dedup();
                for &c in cs.iter() {
                    st[3] += 1;
                    if !ok(c) { continue; }
                    if let Some((gg, gd)) = triple(d, a, b, c) { if let Some(l) = grow(d, a, b, c, gg, gd, st) { st[7] += 1; out.push(l); } }
                }
            }
        }
    }
}


pub type Out = (Vec<u32>, [f64; 6], f64, f64, f64, usize, usize, usize, usize, usize, usize, f64);

/// rows: x, y, t, ex, ey, ez, sig, v (f64) and night, exp, fl (i32), sorted by night with no empty night;
/// exposures: ecx, ecy, et, edep, eex, eey, eez (f64) and enight (i32); q: the 24 parameters (dense.PAR order).
/// -> (kept links, counters [anchors, pairs, base, ctest, seeds, seedok, trial, raw, vetoed, skipb, skipc, unique]).
pub fn run(r: Vec<Vec<f64>>, ri: Vec<Vec<i32>>, e: Vec<Vec<f64>>, enight: Vec<i32>, nn: usize, q: &[f64]) -> Result<(Vec<Out>, Vec<u64>), String> {
    let p = Par { gmin: q[0], gmax: q[1], dtmax: q[2], nmin: q[3] as usize, dmag: q[4], ktri: q[5], kext: q[6], nrms_max: q[7], rcap: q[8], k: q[9] as usize,
        maxb: q[10] as usize, maxc: q[11] as usize, dtext: q[12], rcov: q[13], vcov: q[14], dcov: q[15], bmargin: q[16], veto: q[17] != 0.0, npass: q[18] as usize,
        nminu: q[19] as usize, sigcap: q[20], dtint: q[21], bcstrong: q[22] != 0.0, rmiss: q[23] };
    let mut r = r.into_iter();
    let mut nx = || r.next().unwrap();
    let (x, y, t, ex, ey, ez, sig, v) = (nx(), nx(), nx(), nx(), nx(), nx(), nx(), nx());
    let mut ri = ri.into_iter();
    let (night, exp, fl) = (ri.next().unwrap(), ri.next().unwrap(), ri.next().unwrap());
    let mut e = e.into_iter();
    let mut ne_ = || e.next().unwrap();
    let (ecx, ecy, et, edep, eex, eey, eez) = (ne_(), ne_(), ne_(), ne_(), ne_(), ne_(), ne_());
    let n = x.len();
    if !night.windows(2).all(|w| w[0] <= w[1]) { return Err("rows must be sorted by night".into()); }
    if night.iter().any(|&k| k < 0 || k as usize >= nn) || enight.iter().any(|&k| k >= nn as i32) { return Err("night index out of range".into()); }
    // nights: row ranges, mean time, earliest / latest row, exposures, grid
    let mut ns = vec![0usize; nn + 1];
    for &k in &night { ns[k as usize + 1] += 1; }
    for k in 0..nn { ns[k + 1] += ns[k]; }
    let mut bb = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
    for i in 0..n { bb = [bb[0].min(x[i]), bb[1].max(x[i]), bb[2].min(y[i]), bb[3].max(y[i])]; }
    let (mut ntm, mut i0, mut i1) = (vec![0.0; nn], vec![0usize; nn], vec![0usize; nn]);
    for k in 0..nn {
        if ns[k + 1] == ns[k] { return Err("empty night".into()); }
        ntm[k] = t[ns[k]..ns[k + 1]].iter().sum::<f64>() / (ns[k + 1] - ns[k]) as f64;
        i0[k] = (ns[k]..ns[k + 1]).fold(ns[k], |b, i| if t[i] < t[b] { i } else { b });
        i1[k] = (ns[k]..ns[k + 1]).fold(ns[k], |b, i| if t[i] > t[b] { i } else { b });
    }
    let mut nexp = vec![Vec::new(); nn];
    for k in 0..et.len() { if enight[k] >= 0 { nexp[enight[k] as usize].push(k); } }
    let grids: Vec<Grid> = (0..nn).into_par_iter().map(|k| Grid::build(&x, &y, ns[k], ns[k + 1], bb)).collect();
    let glo = 0.9 * p.gmin;
    let ghi = 1.1 * p.gmax;
    let gdm = p.bmargin * rho(ghi);
    let mut d = D { n, nn, p, x, y, t, ex, ey, ez, sig, v, night, exp, fl, ecx, ecy, et, edep, eex, eey, eez, enight, ntm, i0, i1, nexp, grids, part: Vec::new(), glo, ghi, gdm };
    // intra-night partners (tracklet pairs): other exposure of the same night, rate window, magnitude
    let vmax = 1.02 * (d.ghi * VE + d.p.bmargin * rho(d.ghi));
    let part: Vec<Vec<u32>> = (0..n).into_par_iter().map(|i| {
        let mut o = Vec::new();
        if d.fl[i] & F_SEED == 0 { return o; }
        let k = d.night[i] as usize;
        let r = vmax * (d.t[d.i1[k]] - d.t[i]).max(d.t[i] - d.t[d.i0[k]]) + d.p.ktri * 2f64.sqrt() * d.p.sigcap + AS;
        d.grids[k].each(&[d.x[i] - r, d.x[i] + r, d.y[i] - r, d.y[i] + r], |j| {
            if j != i && d.exp[j] != d.exp[i] && d.fl[j] & F_SEED != 0 && (d.t[j] - d.t[i]).abs() >= d.p.dtint && (d.v[j] - d.v[i]).abs() <= d.p.dmag && pairwin(&d, i, j) { o.push(j as u32); }
        });
        o.sort_unstable();
        o
    }).collect();
    d.part = part;
    // seeds
    let (mut links, st) = (0..n).into_par_iter().with_min_len(16)
        // S1: the survey's frozen core re-sorted the whole list after EVERY anchor once it held > 200,000 links (cost = anchors x
        // links). Here the pass comes when the list has grown by a quarter (at least 200,000), and the links of one anchor (same tref)
        // with the same members are reduced to the first generated at once. Same output: every pass keeps, for a member set, the
        // smallest tref and among equal trefs the first generated (stable sorts), whenever it runs.
        .fold(|| (Vec::new(), [0u64; 12], Vec::new(), Vec::new(), 200_000usize), |mut acc, a| {
            let n0 = acc.0.len();
            anchor(&d, a, &mut acc.0, &mut acc.1, &mut acc.2, &mut acc.3);
            if acc.0.len() > n0 + 1 {
                let mut tail = acc.0.split_off(n0);
                tail.sort_by(|u: &Link, v: &Link| u.m.cmp(&v.m)); tail.dedup_by(|u, v| u.m == v.m);
                acc.0.append(&mut tail);
            }
            if acc.0.len() > acc.4 {
                acc.0.sort_by(|u: &Link, v: &Link| u.m.cmp(&v.m).then(u.tref.partial_cmp(&v.tref).unwrap())); acc.0.dedup_by(|u, v| u.m == v.m);
                acc.4 = acc.0.len() + (acc.0.len() / 4).max(200_000);
            }
            acc })
        .map(|acc| (acc.0, acc.1))
        .reduce(|| (Vec::new(), [0u64; 12]), |mut u, mut v| { u.0.append(&mut v.0); for k in 0..12 { u.1[k] += v.1[k]; } u });
    // duplicates: identical member sets, then links sharing >= 2 detections with a better one (more nights, more detections, lower nrms)
    links.sort_by(|u, v| u.m.cmp(&v.m).then(u.tref.partial_cmp(&v.tref).unwrap()));
    links.dedup_by(|u, v| u.m == v.m);
    let nuniq = links.len() as u64;
    links.sort_by(|u, v| (v.nights, v.m.len()).cmp(&(u.nights, u.m.len())).then(u.nrms.partial_cmp(&v.nrms).unwrap()).then(u.m.cmp(&v.m)));
    // S6: arrays instead of hash maps. A kept link is listed once per member row, so "shares >= 2 detections" = the kept link is
    // met a second time while walking the member rows of the candidate (stamp = serial of that candidate).
    let mut owner: Vec<Vec<u32>> = vec![Vec::new(); d.n];
    let mut keep: Vec<Out> = Vec::new();
    let mut stamp: Vec<u32> = Vec::new();
    let mut serial = 0u32;
    for l in links {
        serial += 1;
        let mut dup = false;
        'm: for &i in &l.m { for &k in &owner[i as usize] { if stamp[k as usize] == serial { dup = true; break 'm; } stamp[k as usize] = serial; } }
        if dup { continue; }
        for &i in &l.m { owner[i as usize].push(keep.len() as u32); }
        stamp.push(0);
        keep.push((l.m, l.p, l.tref, l.nrms, l.rms, l.nights, l.tn, l.found, l.expn, l.intra_n, l.intra_c, l.vmed));
    }
    let mut stat = st.to_vec();
    stat[11] = nuniq;
    Ok((keep, stat))
}
