// SPDX-License-Identifier: LGPL-2.1-or-later
// Copyright © 2026 Gyroflow contributors

//! Per-point residual evaluation and closed-form gain profile
//! (gyroflow change `sync-likelihood-nuisance`, Phase 0 — tasks 1.1 / 1.2).
//!
//! Everything in this module is NEW API, fully independent of the
//! `pre_sync` / `sync` / `full_sync` hot paths: nothing here is called by the
//! existing code paths and no existing function body or compile attribute is
//! modified. The robust-likelihood math itself lives on the gyroflow side
//! (`gyroflow_core::synchronization::posterior`); this module only exposes
//! the per-point residuals (instead of the aggregated cost scalar) plus a
//! closed-form amplitude-gain profile used as a nuisance parameter.

use nalgebra::*;

use crate::{ OptData, SyncProblem, opt_compute_problem, opt_guess_translational_motion };
use crate::support::quat::*;
use crate::support::inline_utils::*;

/// Gain clamp range. Values outside this range mean an out-of-model failure;
/// the likelihood is evaluated at the clamped gain (flattened, never NaN).
pub const GAIN_MIN: f64 = 0.3;
pub const GAIN_MAX: f64 = 3.0;

/// Residuals of one frame pair at a given gyro delay.
///
/// `residuals[i] = (p_i · m) * k / |m|` — exactly the per-point quantity whose
/// robust aggregation (see [`cost_from_residuals`]) is the existing
/// `pre_sync` grid cost.
pub struct PairResiduals {
    pub timestamp_us: i64,
    /// Translational motion direction estimated for this pair (same LMedS
    /// RANSAC estimator as `pre_sync`, 20 iterations). Empty when degenerate.
    pub motion: Vec<f64>,
    /// The `k` normalization actually used (same `clamp_k` as `pre_sync`).
    /// NaN when the pair was degenerate.
    pub var_k: f64,
    pub residuals: Vec<f64>,
}

/// Robust aggregation of one pair's residuals — identical formula to the
/// per-frame-pair contribution inside `pre_sync` / `full_sync_with_curve`:
/// `sqrt( Σ_i sqrt( ln(1 + r_i²) ) )`.
#[inline]
pub fn robust_pair_cost(residuals: &[f64]) -> f64 {
    residuals.iter().map(|r| (r * r).ln_1p().sqrt()).sum::<f64>().sqrt()
}

/// Aggregate residual groups back into the existing grid-cost scalar.
/// With gain ≡ 1 and the same motion vectors this reproduces the existing
/// cost-curve value at the same delay (unit-tested below).
pub fn cost_from_residuals(groups: &[PairResiduals]) -> f64 {
    groups.iter().map(|g| robust_pair_cost(&g.residuals)).sum()
}

/// Row matrix of the per-point cross-product constraint at `gyro_delay`,
/// with the per-point *relative* gyro rotation scaled by `gain` on the
/// rotation-vector (log) scale: `R_rel(g) = exp(g · log(R_a · R_b⁻¹))`.
///
/// The row is computed in the a-ray frame and rotated back into the original
/// frame, so `gain == 1.0` reproduces `ar × br` (it short-circuits to
/// `opt_compute_problem` for bit-identical math on the g≡1 path).
fn compute_problem_with_gain(timestamp_us: i64, gyro_delay: f64, gain: f64, data: &OptData) -> MatrixXx3<f64> {
    if gain == 1.0 {
        return opt_compute_problem(timestamp_us, gyro_delay, data);
    }
    if let Some(flow) = data.frame_data.get(&timestamp_us) {
        let ap = &flow.rays_a;
        let bp = &flow.rays_b;
        let at = flow.ts_a.map(|v| (v - data.quats_start + gyro_delay) * data.sample_rate);
        let bt = flow.ts_b.map(|v| (v - data.quats_start + gyro_delay) * data.sample_rate);

        let mut problem = MatrixXx3::from_element(at.nrows(), 0.0);
        for i in 0..at.nrows() {
            let a = data.quats.eval(at[i]).normalize();
            let b = data.quats.eval(bt[i]).normalize();
            // R(q1)·R(q2) = R(q1 ⊗ q2)  →  R_rel = R_a · R_b⁻¹ = R(qa ⊗ conj(qb)).
            let mut q_rel = quat_prod(&a, &quat_conj(b));
            let n = q_rel.norm();
            if n > 1e-12 {
                q_rel /= n;
            }
            let aa = quat_to_aa(&q_rel) * gain;
            let q_rel_g = quat_from_aa(&aa);
            // Row in a-frame: a × (R_rel(g) · b); rotate back with R_a⁻¹ so the
            // g = 1 case equals (R_a⁻¹ a) × (R_b⁻¹ b) = ar × br.
            let row_a = ap[i].cross(&quat_rotate_point(&q_rel_g, &bp[i]));
            let row = quat_rotate_point(&quat_conj(a), &row_a);
            problem.set_row(i, &row.transpose());
        }
        problem
    } else {
        MatrixXx3::from_element(0, 0.0)
    }
}

/// Rows of [`compute_problem_with_gain`] restricted to `indices` (original
/// per-pair point indices; out-of-range entries are skipped). No g = 1
/// short-circuit: the strided gain solve never needs bit-identical g ≡ 1
/// math, and the general path differs from `opt_compute_problem` only by an
/// axis-angle round-trip (ulp-level).
fn compute_problem_rows_with_gain(timestamp_us: i64, gyro_delay: f64, gain: f64, data: &OptData, indices: &[usize]) -> MatrixXx3<f64> {
    if let Some(flow) = data.frame_data.get(&timestamp_us) {
        let ap = &flow.rays_a;
        let bp = &flow.rays_b;
        let at = flow.ts_a.map(|v| (v - data.quats_start + gyro_delay) * data.sample_rate);
        let bt = flow.ts_b.map(|v| (v - data.quats_start + gyro_delay) * data.sample_rate);

        let sel: Vec<usize> = indices.iter().copied().filter(|&i| i < at.nrows()).collect();
        let mut problem = MatrixXx3::from_element(sel.len(), 0.0);
        for (row, &i) in sel.iter().enumerate() {
            let a = data.quats.eval(at[i]).normalize();
            let b = data.quats.eval(bt[i]).normalize();
            let mut q_rel = quat_prod(&a, &quat_conj(b));
            let n = q_rel.norm();
            if n > 1e-12 {
                q_rel /= n;
            }
            let aa = quat_to_aa(&q_rel) * gain;
            let q_rel_g = quat_from_aa(&aa);
            let row_a = ap[i].cross(&quat_rotate_point(&q_rel_g, &bp[i]));
            let r = quat_rotate_point(&quat_conj(a), &row_a);
            problem.set_row(row, &r.transpose());
        }
        problem
    } else {
        MatrixXx3::from_element(0, 0.0)
    }
}

/// Residuals from a precomputed row matrix + motion vector. Mirrors the
/// `pre_sync` arithmetic exactly (`k` recomputed from `|p·m|` unless fixed).
fn residuals_from_problem(timestamp_us: i64, p: &MatrixXx3<f64>, m: &DVector<f64>, fixed_k: Option<f64>) -> PairResiduals {
    let m_norm = if m.nrows() == 3 { m.norm() } else { 0.0 };
    if p.nrows() == 0 || m_norm < 1e-12 {
        return PairResiduals {
            timestamp_us,
            motion: m.iter().copied().collect(),
            var_k: f64::NAN,
            residuals: Vec::new(),
        };
    }
    let pm = p * m;
    let k = fixed_k.unwrap_or_else(|| clamp_k(1.0 / pm.norm() * 1e2));
    let r = pm * (k / m_norm);
    PairResiduals {
        timestamp_us,
        motion: m.as_slice().to_vec(),
        var_k: k,
        residuals: r.as_slice().to_vec(),
    }
}

impl SyncProblem<'_> {
    /// Per-point residuals at `gyro_delay` (seconds, same internal convention
    /// as `pre_sync` delays), grouped by frame pair, for all frame pairs in
    /// `[ts_from, ts_to)` (µs). Gain ≡ 1 — aggregating the result with
    /// [`cost_from_residuals`] reproduces the existing grid-cost value at the
    /// same delay (given the same per-pair motion vectors).
    pub fn eval_residuals(&self, gyro_delay: f64, ts_from: i64, ts_to: i64) -> Vec<PairResiduals> {
        self.eval_residuals_with_gain(gyro_delay, ts_from, ts_to, 1.0)
    }

    /// Same as [`Self::eval_residuals`] with the relative gyro rotation of
    /// every point scaled by `gain` on the log (rotation-vector) scale.
    /// Degenerate pairs (no points / zero motion estimate) yield an empty
    /// residual vector — never a panic.
    pub fn eval_residuals_with_gain(&self, gyro_delay: f64, ts_from: i64, ts_to: i64, gain: f64) -> Vec<PairResiduals> {
        if self.problem.quats.is_empty() {
            return Vec::new();
        }
        self.problem.frame_data.range(ts_from..ts_to).map(|(ts, _)| {
            let p = compute_problem_with_gain(*ts, gyro_delay, gain, &self.problem);
            if p.nrows() == 0 {
                return PairResiduals { timestamp_us: *ts, motion: Vec::new(), var_k: f64::NAN, residuals: Vec::new() };
            }
            let m = opt_guess_translational_motion(&p, 20);
            residuals_from_problem(*ts, &p, &m, None)
        }).collect()
    }

    /// Residuals of a single frame pair with a caller-fixed motion vector and
    /// (optionally) a fixed `k`. Deterministic — used by unit tests and by
    /// [`Self::solve_gain`], which must keep `(m, k)` fixed while varying `g`
    /// (the `k ∝ 1/|p·m|` renormalization would otherwise cancel the very
    /// amplitude signal the gain has to explain).
    pub fn eval_pair_residuals_fixed(&self, timestamp_us: i64, gyro_delay: f64, gain: f64, motion: &[f64], fixed_k: Option<f64>) -> Vec<f64> {
        if self.problem.quats.is_empty() || motion.len() != 3 {
            return Vec::new();
        }
        let p = compute_problem_with_gain(timestamp_us, gyro_delay, gain, &self.problem);
        let m = DVector::from_row_slice(motion);
        residuals_from_problem(timestamp_us, &p, &m, fixed_k).residuals
    }

    /// Residuals of a single frame pair restricted to `point_indices`
    /// (original per-pair indices; out-of-range entries are skipped), with a
    /// caller-fixed motion vector and (optionally) a fixed `k` — the strided
    /// counterpart of [`Self::eval_pair_residuals_fixed`]. Each returned value
    /// is bit-identical to the corresponding full-set entry at the same gain
    /// (rows are independent given fixed `(m, k)`).
    pub fn eval_pair_residuals_fixed_subset(&self, timestamp_us: i64, gyro_delay: f64, gain: f64, motion: &[f64], fixed_k: Option<f64>, point_indices: &[usize]) -> Vec<f64> {
        if self.problem.quats.is_empty() || motion.len() != 3 {
            return Vec::new();
        }
        let p = compute_problem_rows_with_gain(timestamp_us, gyro_delay, gain, &self.problem, point_indices);
        let m = DVector::from_row_slice(motion);
        residuals_from_problem(timestamp_us, &p, &m, fixed_k).residuals
    }

    /// Closed-form amplitude-gain profile at a fixed delay (design D1 of
    /// `sync-likelihood-nuisance`): the residual is linearized in `g` by
    /// central finite differences and solved by least squares; a handful of
    /// such closed-form Gauss-Newton steps replaces any iterative line-search
    /// machinery. `(m, k)` are estimated once at g = 1 and kept fixed.
    ///
    /// Returns `g ∈ [GAIN_MIN, GAIN_MAX]`; neutral `1.0` on degenerate input
    /// (no quats, no frame pairs in range, all-degenerate pairs). Never
    /// panics.
    pub fn solve_gain(&self, gyro_delay: f64, ts_from: i64, ts_to: i64) -> f64 {
        const FD_STEP: f64 = 1e-3;
        const MAX_STEPS: usize = 6;

        if self.problem.quats.is_empty() {
            return 1.0;
        }
        // Fix (m, k) per pair from the g = 1 evaluation.
        let base = self.eval_residuals_with_gain(gyro_delay, ts_from, ts_to, 1.0);
        let pairs: Vec<(i64, [f64; 3], f64)> = base.iter()
            .filter(|p| !p.residuals.is_empty() && p.motion.len() == 3 && p.var_k.is_finite())
            .map(|p| (p.timestamp_us, [p.motion[0], p.motion[1], p.motion[2]], p.var_k))
            .collect();
        if pairs.is_empty() {
            return 1.0;
        }

        let eval_all = |g: f64| -> Vec<f64> {
            let mut out = Vec::new();
            for (ts, m, k) in &pairs {
                out.extend(self.eval_pair_residuals_fixed(*ts, gyro_delay, g, m, Some(*k)));
            }
            out
        };

        let mut g = 1.0f64;
        for _ in 0..MAX_STEPS {
            let r0 = eval_all(g);
            let rl = eval_all(g - FD_STEP);
            let rr = eval_all(g + FD_STEP);
            if r0.is_empty() || r0.len() != rl.len() || r0.len() != rr.len() {
                return 1.0;
            }
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for i in 0..r0.len() {
                let d = (rr[i] - rl[i]) / (2.0 * FD_STEP);
                if !d.is_finite() || !r0[i].is_finite() {
                    continue;
                }
                num += d * r0[i];
                den += d * d;
            }
            if den < 1e-18 {
                break; // Flat in g — keep the current estimate.
            }
            let step = -num / den;
            if !step.is_finite() {
                break;
            }
            let new_g = (g + step).clamp(GAIN_MIN, GAIN_MAX);
            let moved = (new_g - g).abs();
            g = new_g;
            if moved < 1e-4 {
                break;
            }
        }
        g
    }

    /// Same closed-form amplitude-gain profile as [`Self::solve_gain`], but
    /// the finite-difference Gauss-Newton passes run on a deterministic
    /// equidistant subset of points: a single flattened counter over `base`
    /// (pairs in the given order × point index) keeps every `stride`-th
    /// point. `base` MUST be the g = 1 residual groups of the same
    /// `(gyro_delay, range)` — callers that already evaluated them (e.g. the
    /// GYROFLOW_SYNC_DIAG=2 residual dump) save one full residual pass, and
    /// the subset cuts the remaining ~18 finite-difference passes by
    /// ~`stride`×. The gain is a single scalar, so a ~2000-point equidistant
    /// sample is statistically equivalent to the full set. `stride <= 1`
    /// uses every point of `base`.
    ///
    /// Returns `g ∈ [GAIN_MIN, GAIN_MAX]`; neutral `1.0` on degenerate
    /// input. Never panics. NEW API — `solve_gain` and the
    /// `pre_sync`/`sync`/`full_sync` hot paths are untouched.
    pub fn solve_gain_strided(&self, gyro_delay: f64, base: &[PairResiduals], stride: usize) -> f64 {
        const FD_STEP: f64 = 1e-3;
        const MAX_STEPS: usize = 6;

        if self.problem.quats.is_empty() {
            return 1.0;
        }
        let stride = stride.max(1);
        // Fix (m, k) per pair from the supplied g = 1 evaluation and select
        // the strided per-pair point indices on the flattened sequence
        // (degenerate pairs have no residuals and advance nothing — the
        // selection therefore matches a flattened stride over dumped rows).
        let mut flat = 0usize;
        let mut pairs: Vec<(i64, [f64; 3], f64, Vec<usize>)> = Vec::new();
        for p in base {
            if p.residuals.is_empty() {
                continue;
            }
            let mut sel = Vec::new();
            for i in 0..p.residuals.len() {
                if flat % stride == 0 {
                    sel.push(i);
                }
                flat += 1;
            }
            if !sel.is_empty() && p.motion.len() == 3 && p.var_k.is_finite() {
                pairs.push((p.timestamp_us, [p.motion[0], p.motion[1], p.motion[2]], p.var_k, sel));
            }
        }
        if pairs.is_empty() {
            return 1.0;
        }

        let eval_all = |g: f64| -> Vec<f64> {
            let mut out = Vec::new();
            for (ts, m, k, sel) in &pairs {
                out.extend(self.eval_pair_residuals_fixed_subset(*ts, gyro_delay, g, m, Some(*k), sel));
            }
            out
        };

        let mut g = 1.0f64;
        for _ in 0..MAX_STEPS {
            let r0 = eval_all(g);
            let rl = eval_all(g - FD_STEP);
            let rr = eval_all(g + FD_STEP);
            if r0.is_empty() || r0.len() != rl.len() || r0.len() != rr.len() {
                return 1.0;
            }
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for i in 0..r0.len() {
                let d = (rr[i] - rl[i]) / (2.0 * FD_STEP);
                if !d.is_finite() || !r0[i].is_finite() {
                    continue;
                }
                num += d * r0[i];
                den += d * d;
            }
            if den < 1e-18 {
                break; // Flat in g — keep the current estimate.
            }
            let step = -num / den;
            if !step.is_finite() {
                break;
            }
            let new_g = (g + step).clamp(GAIN_MIN, GAIN_MAX);
            let moved = (new_g - g).abs();
            g = new_g;
            if moved < 1e-4 {
                break;
            }
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic LCG so test data does not depend on the `rand` crate's
    // nondeterministic thread RNG (the internal RANSAC stays random, but the
    // tests are constructed to be insensitive to it).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    const SR: f64 = 200.0;

    /// Gyro: fixed-axis rotation with smoothly varying angle, sampled at
    /// 200 Hz over [0, 10] s.
    fn make_gyro(sp: &mut SyncProblem, axis: Vector3<f64>) {
        let u = axis.normalize();
        let n = (10.0 * SR) as usize;
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / SR;
            let phi = 0.5 * (1.2 * t).sin() + 0.8 * t;
            let q = quat_from_aa(&(u * phi));
            data.push((q[0], q[1], q[2], q[3]));
        }
        sp.set_gyro_quaternions_fixed(&data, SR, 0.0);
    }

    /// Frame pairs whose flow corresponds to the gyro relative rotation
    /// scaled by `scale` (pure rotation, no translation, no noise) — the
    /// canonical focal-misset (`f_true/f_assumed`) synthetic case.
    fn make_scaled_pairs(sp: &mut SyncProblem, scale: f64, n_pairs: usize, n_pts: usize) -> (i64, i64) {
        let mut seed = 7u64;
        let dt = 1.0 / 30.0;
        let mut from = i64::MAX;
        let mut to = i64::MIN;
        for j in 0..n_pairs {
            let t_a = 2.0 + j as f64 * 0.7;
            let t_b = t_a + dt;
            let ts_us = (t_a * 1e6) as i64;
            from = from.min(ts_us);
            to = to.max(ts_us + 1);

            // Spline-evaluated quats at delay 0 — the same values
            // `compute_problem_with_gain` will see.
            let qa = sp.problem.quats.eval(t_a * SR).normalize();
            let qb = sp.problem.quats.eval(t_b * SR).normalize();
            let mut q_rel = quat_prod(&qa, &quat_conj(qb));
            q_rel /= q_rel.norm();
            let q_scaled = quat_from_aa(&(quat_to_aa(&q_rel) * scale));

            let mut tss_a = Vec::new();
            let mut tss_b = Vec::new();
            let mut rays_a = Vec::new();
            let mut rays_b = Vec::new();
            for _ in 0..n_pts {
                let x = lcg(&mut seed) * 1.2 - 0.6;
                let y = lcg(&mut seed) * 1.2 - 0.6;
                let a = Vector3::new(x, y, 1.0).normalize();
                // a × (R_rel(g)·b) = 0 at g = scale  ⟺  b = R_rel(scale)⁻¹ · a
                let b = quat_rotate_point(&quat_conj(q_scaled), &a);
                rays_a.push((a[0], a[1], a[2]));
                rays_b.push((b[0], b[1], b[2]));
                tss_a.push(t_a);
                tss_b.push(t_b);
            }
            sp.set_track_result(ts_us, &tss_a, &tss_b, &rays_a, &rays_b);
        }
        (from, to)
    }

    /// Task 1.1 — algebra contract: with g ≡ 1 and the same motion vector,
    /// the residuals aggregated by the robust kernel reproduce the existing
    /// per-pair cost formula (the one `pre_sync` / `full_sync_with_curve`
    /// evaluate on the grid) at spot-check delays, within 1e-9 (≪ 1e-6).
    #[test]
    fn g1_aggregation_matches_pre_sync_cost_formula() {
        let mut sp = SyncProblem::new();
        make_gyro(&mut sp, Vector3::new(0.3, -0.5, 0.8));
        // Generic correspondences: gyro rotation + translation + noise so
        // residuals are non-trivial at every delay.
        let mut seed = 99u64;
        let dt = 1.0 / 30.0;
        let mut from = i64::MAX;
        let mut to = i64::MIN;
        for j in 0..5usize {
            let t_a = 2.0 + j as f64 * 0.5;
            let t_b = t_a + dt;
            let ts_us = (t_a * 1e6) as i64;
            from = from.min(ts_us);
            to = to.max(ts_us + 1);
            let qa = sp.problem.quats.eval(t_a * SR).normalize();
            let qb = sp.problem.quats.eval(t_b * SR).normalize();
            let mut q_rel = quat_prod(&qa, &quat_conj(qb));
            q_rel /= q_rel.norm();
            let (mut tss_a, mut tss_b, mut rays_a, mut rays_b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..80usize {
                let x = lcg(&mut seed) * 1.2 - 0.6;
                let y = lcg(&mut seed) * 1.2 - 0.6;
                let a = Vector3::new(x, y, 1.0).normalize();
                let rot = quat_rotate_point(&quat_conj(q_rel), &a);
                let trans = Vector3::new(0.01, -0.02, 0.015);
                let noise = Vector3::new(lcg(&mut seed) - 0.5, lcg(&mut seed) - 0.5, lcg(&mut seed) - 0.5) * 0.004;
                let b = (rot + trans + noise).normalize();
                rays_a.push((a[0], a[1], a[2]));
                rays_b.push((b[0], b[1], b[2]));
                tss_a.push(t_a);
                tss_b.push(t_b);
            }
            sp.set_track_result(ts_us, &tss_a, &tss_b, &rays_a, &rays_b);
        }

        for delay in [-0.2f64, -0.05, 0.0, 0.08, 0.25] {
            let mut reference = 0.0f64;
            let mut ours = 0.0f64;
            for (ts, _) in sp.problem.frame_data.range(from..to) {
                let p = opt_compute_problem(*ts, delay, &sp.problem);
                let m = opt_guess_translational_motion(&p, 20);
                // Verbatim existing per-pair cost formula:
                let k = clamp_k(1.0 / (&p * &m).norm() * 1e2);
                let r = (&p * &m) * (k / m.norm());
                let rho = r.map(|v| (v * v).ln_1p().sqrt());
                reference += rho.sum().sqrt();
                // New API path with the same (fixed) motion vector:
                let res = sp.eval_pair_residuals_fixed(*ts, delay, 1.0, m.as_slice(), None);
                assert_eq!(res.len(), p.nrows());
                ours += robust_pair_cost(&res);
            }
            assert!(reference.is_finite() && ours.is_finite());
            assert!((reference - ours).abs() < 1e-9,
                "delay={delay}: reference={reference} ours={ours}");
        }
    }

    /// Task 1.1 — end-to-end spot check against the LIVE `pre_sync` grid
    /// path. Data is constructed so the per-pair LMedS motion estimate is
    /// exact and pick-independent (all constraint rows exactly orthogonal to
    /// the z axis), making the otherwise-random pre_sync cost deterministic.
    #[test]
    fn g1_aggregation_matches_live_pre_sync_grid_point() {
        let mut sp = SyncProblem::new();
        // Constant identity quats → rays pass through rotation untouched.
        let data = vec![(1.0f64, 0.0f64, 0.0f64, 0.0f64); 2001];
        sp.set_gyro_quaternions_fixed(&data, SR, 0.0);

        let mut seed = 1234u64;
        let mut from = i64::MAX;
        let mut to = i64::MIN;
        for j in 0..3usize {
            let t_a = 2.0 + j as f64 * 0.5;
            let t_b = t_a + 1.0 / 30.0;
            let ts_us = (t_a * 1e6) as i64;
            from = from.min(ts_us);
            to = to.max(ts_us + 1);
            let (mut tss_a, mut tss_b, mut rays_a, mut rays_b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..40usize {
                let x = lcg(&mut seed) * 1.0 - 0.5;
                let y = lcg(&mut seed) * 1.0 - 0.5;
                // b.xy = 0.5 · a.xy (power-of-two scale): (a × b).z is exactly
                // 0.0 in IEEE f64 → every RANSAC pair yields m = (0,0,±1)
                // exactly → cost is deterministic on both paths.
                rays_a.push((x, y, 1.0));
                rays_b.push((0.5 * x, 0.5 * y, 1.0));
                tss_a.push(t_a);
                tss_b.push(t_b);
            }
            sp.set_track_result(ts_us, &tss_a, &tss_b, &rays_a, &rays_b);
        }

        // Single-point grid: radius = step/2 evaluates exactly delay = -0.01.
        let delay = -0.01f64;
        let live = sp.pre_sync(delay + 0.01, from, to, 0.02, 0.01)
            .expect("pre_sync should return a cost");
        assert!((live.1 - delay).abs() < 1e-12);
        let ours = cost_from_residuals(&sp.eval_residuals(delay, from, to));
        assert!(live.0.is_finite() && ours.is_finite());
        assert!((live.0 - ours).abs() < 1e-6, "live={} ours={}", live.0, ours);
    }

    /// Task 1.2 — synthetic 1.6× amplitude-scaled data recovers g ≈ 1.6.
    #[test]
    fn solve_gain_recovers_synthetic_amplitude_scale() {
        let mut sp = SyncProblem::new();
        make_gyro(&mut sp, Vector3::new(0.2, 0.9, -0.4));
        let (from, to) = make_scaled_pairs(&mut sp, 1.6, 5, 60);
        let g = sp.solve_gain(0.0, from, to);
        assert!((g - 1.6).abs() < 0.05, "recovered g = {g}");
    }

    /// Task 1.2 — clamp boundaries: true scales far outside [0.3, 3.0] land
    /// exactly on the clamp values.
    #[test]
    fn solve_gain_clamps_at_bounds() {
        let mut sp = SyncProblem::new();
        make_gyro(&mut sp, Vector3::new(0.2, 0.9, -0.4));
        let (from, to) = make_scaled_pairs(&mut sp, 5.0, 5, 60);
        let g_hi = sp.solve_gain(0.0, from, to);
        assert!(g_hi >= GAIN_MAX - 1e-9, "g_hi = {g_hi}");

        let mut sp2 = SyncProblem::new();
        make_gyro(&mut sp2, Vector3::new(0.2, 0.9, -0.4));
        let (from2, to2) = make_scaled_pairs(&mut sp2, 0.05, 5, 60);
        let g_lo = sp2.solve_gain(0.0, from2, to2);
        assert!(g_lo <= GAIN_MIN + 1e-9, "g_lo = {g_lo}");
    }

    /// Task 1.2 — degenerate inputs return neutral values, never panic.
    #[test]
    fn degenerate_inputs_do_not_panic() {
        // No quats, no frame data.
        let sp = SyncProblem::new();
        assert!(sp.eval_residuals(0.0, 0, 1_000_000_000).is_empty());
        assert_eq!(sp.solve_gain(0.0, 0, 1_000_000_000), 1.0);

        // Quats but empty range.
        let mut sp2 = SyncProblem::new();
        make_gyro(&mut sp2, Vector3::new(1.0, 0.0, 0.0));
        assert!(sp2.eval_residuals(0.0, 0, 1).is_empty());
        assert_eq!(sp2.solve_gain(0.0, 0, 1), 1.0);

        // Single-point pair: RANSAC motion guess degenerates to a zero
        // vector → empty residuals, neutral gain.
        let mut sp3 = SyncProblem::new();
        make_gyro(&mut sp3, Vector3::new(1.0, 0.0, 0.0));
        let ts_us = 2_000_000i64;
        sp3.set_track_result(ts_us, &[2.0], &[2.033], &[(0.1, 0.2, 1.0)], &[(0.11, 0.19, 1.0)]);
        let groups = sp3.eval_residuals(0.0, 0, 1_000_000_000);
        assert_eq!(groups.len(), 1);
        assert!(groups[0].residuals.is_empty());
        assert_eq!(sp3.solve_gain(0.0, 0, 1_000_000_000), 1.0);
    }

    /// Strided gain solve: the subset solve recovers the same synthetic 1.6×
    /// amplitude scale as the full solve, subset residuals are bit-identical
    /// to the corresponding full-set entries under fixed (m, k), and
    /// stride <= 1 degenerates to the full point set of `base`.
    #[test]
    fn solve_gain_strided_matches_full_on_synthetic() {
        let mut sp = SyncProblem::new();
        make_gyro(&mut sp, Vector3::new(0.2, 0.9, -0.4));
        let (from, to) = make_scaled_pairs(&mut sp, 1.6, 5, 60);
        let base = sp.eval_residuals(0.0, from, to);

        let g = sp.solve_gain_strided(0.0, &base, 7);
        assert!((g - 1.6).abs() < 0.05, "strided g = {g}");
        let g_full = sp.solve_gain_strided(0.0, &base, 0);
        assert!((g_full - 1.6).abs() < 0.05, "stride<=1 g = {g_full}");

        // Subset residuals == corresponding full-set entries (fixed m, k).
        // gain = 1.3 keeps both paths on the general (non-short-circuit) code.
        let p0 = base.iter().find(|p| !p.residuals.is_empty()).unwrap();
        let full = sp.eval_pair_residuals_fixed(p0.timestamp_us, 0.0, 1.3, &p0.motion, Some(p0.var_k));
        let idx: Vec<usize> = (0..full.len()).step_by(7).collect();
        let sub = sp.eval_pair_residuals_fixed_subset(p0.timestamp_us, 0.0, 1.3, &p0.motion, Some(p0.var_k), &idx);
        assert_eq!(sub.len(), idx.len());
        for (s, &i) in sub.iter().zip(idx.iter()) {
            assert!((s - full[i]).abs() < 1e-12, "i={i}: {s} vs {}", full[i]);
        }
        // Out-of-range indices are skipped, empty base is neutral.
        assert!(sp.eval_pair_residuals_fixed_subset(p0.timestamp_us, 0.0, 1.3, &p0.motion, Some(p0.var_k), &[full.len() + 5]).is_empty());
        assert_eq!(sp.solve_gain_strided(0.0, &[], 7), 1.0);
    }

    /// Grouping contract: one `PairResiduals` per frame pair in range, in
    /// timestamp order, with one residual per tracked point.
    #[test]
    fn residuals_are_grouped_by_frame_pair() {
        let mut sp = SyncProblem::new();
        make_gyro(&mut sp, Vector3::new(0.3, -0.5, 0.8));
        let (from, to) = make_scaled_pairs(&mut sp, 1.0, 4, 25);
        let groups = sp.eval_residuals(0.05, from, to);
        assert_eq!(groups.len(), 4);
        let mut last_ts = i64::MIN;
        for g in &groups {
            assert!(g.timestamp_us > last_ts);
            last_ts = g.timestamp_us;
            assert_eq!(g.residuals.len(), 25);
            assert_eq!(g.motion.len(), 3);
            assert!(g.var_k.is_finite());
        }
    }
}
