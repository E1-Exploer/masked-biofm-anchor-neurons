"""Finite-sample identities, donor geometry and archived empirical checks (CPU).
Run in the supplied analysis folder with Python 3.10+, NumPy, SciPy, pandas,
threadpoolctl, scikit-learn and PyTorch. All algebra uses float64. Archived model
simulators are exercised in their implementation dtype. No training or download.
"""
import base64
import csv
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
import platform
import re
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import hadamard
from scipy.special import logsumexp, softmax
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits
import torch

HERE = Path(__file__).resolve().parent
INPUT_DIR = HERE / "v3_empirical_inputs"
COHORT_HASH = "5fd328b506c2e83cb6f262cef5d2db74040b073fb4a1b77f6a70ac542eb68f76"
SEED = 20261209
CHECKS = {}
ERRORS = {}
INPUTS = {}


def require(name, condition):
    if name in CHECKS or name in ERRORS:
        raise RuntimeError(f"Duplicate check: {name}")
    if not condition:
        raise AssertionError(name)
    CHECKS[name] = True


def source(path):
    INPUTS[os.path.relpath(path, HERE).replace(os.sep, "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_json(path):
    return json.loads(source(path).read_bytes())


def exact(name, x, y, tolerance=1e-13):
    if name in CHECKS or name in ERRORS:
        raise RuntimeError(f"Duplicate check: {name}")
    error = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
    if not error < tolerance:
        raise AssertionError(f"{name}: {error:.17g} >= {tolerance:.1e}")
    ERRORS[name] = {"max_abs_error": error, "strict_tolerance": tolerance}
    return error


def test_loss(rng, legacy):
    def loss_input(name):
        path = HERE / name
        return read_json(path) if path.exists() else legacy["loss_inputs"][name]

    z, shift = rng.normal(size=(2, 17, 23))
    logp = z - logsumexp(z, axis=1, keepdims=True)
    logq = z + shift - logsumexp(z + shift, axis=1, keepdims=True)
    p = np.exp(logp)
    kl = (p * (logp - logq)).sum(1)
    exact("T1.all_contexts_all_labels", logq - logp,
          shift - (p * shift).sum(1)[:, None] - kl[:, None])
    f = np.linspace(-1, 1, z.shape[1])
    b = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    family = torch.log_softmax(torch.tensor(z) + b*torch.tensor(f),dim=1)
    risk = -(torch.tensor(np.exp(logq))*family).sum(1).mean()
    grad = torch.autograd.grad(risk, b, create_graph=True)[0]
    curvature = torch.autograd.grad(grad, b)[0].item()
    probs = softmax(z + .2*f, axis=1)
    exact("T2.score", grad.item(), ((probs - np.exp(logq)) @ f).mean())
    exact("T2.curvature", curvature, (probs @ f**2 - (probs @ f)**2).mean())
    fc = f - (p @ f)[:, None]
    dc = shift - (p*shift).sum(1,keepdims=True)
    energy = lambda u: (p*(dc-u*fc)**2).sum(1).mean()
    denom = (p*fc**2).sum(1).mean()
    best = (p*dc*fc).sum(1).mean()/denom
    exact("T3.projection_excess", energy(.31)-energy(best), (.31-best)**2*denom)
    u = dc[:,:9] - dc[:,:9].mean(0)
    exact("T4.prefix_covariance", (u.mean(1)**2).mean(), (u.T @ u/len(u)).mean())
    original = loss_input("theory_results.json")
    shared = loss_input("fisher_profile_results.json")
    out = {}
    for key, name, fit in zip(("bf16", "fp32"),
                              ("masked_audit_donors.json", "masked_audit_fp32_donors.json"),
                              shared, strict=True):
        data = loss_input(name)
        df = pd.DataFrame(data["donor_bin_means"])
        exact(f"T1.{key}.donor_bins", df.delta_ce, df.target_centered - df.kl_zero_native)
        require(f"T1.{key}.targets_and_precision", data["masked_targets"] == 38001 and data["max_identity_error"] < 1e-12)
        hi, lo = [df[df.bin == v].set_index("donor_index") for v in ("high", "low")]
        pairs = (lo.delta_ce - hi.delta_ce).dropna()
        base = df[df.bin == "all"]
        require(f"T1.{key}.paired_donors", len(pairs) == 206 and len(base) == 207)
        freq = (lo.frequency_pred_ce - hi.frequency_pred_ce).dropna().mean()
        fq = 1 - base.frequency_residual_energy.mean() / base.var_d.mean()
        gq = sum(f["heldout_reduction_total"] for f in fit["fold_results"]) / sum(
            f["heldout_energy_total"] for f in fit["fold_results"])
        exact(f"T3.{key}.archive_energy", [fq, gq], [original["precision"][key]["frequency_Q"],
                                                      original["precision"][key]["optimal_profile_Q"]])
        exact(f"T1.{key}.archives_T", pairs.mean(), original["precision"][key]["delta_ce"])
        out[key] = dict(T=pairs.mean(), frequency_T=freq, frequency_T_over_T=freq / pairs.mean(),
                        frequency_Q=fq, gene_Q=gq, gene_T=fit["T_profile"],
                        saved_token_max_error=data["max_identity_error"])
    return out


def calibration(rng):
    # Three contexts leave one interaction invisible to the (1, psi) moments.
    f = np.array([[1., -1.], [1., 0.], [1., 1.]])
    theta = np.array([[.12, -.12], [-.17, .17]])
    hidden = np.array([[.08, -.08], [-.12, .12], [.18, -.18]])
    p = softmax(hidden + f @ theta, axis=1)
    interaction = .014 * np.outer([1., -2., 1.], [1., -1.])
    wd, eps, clip = .01, 1e-8, .8
    results = {}
    for mode in ("unpenalized", "coupled_L2", "AdamW"):
        # Construct actual positive target distributions with prescribed softmax score.
        goal = np.zeros_like(theta)
        if mode == "coupled_L2":
            goal = -wd * theta
        if mode == "AdamW":
            goal = -wd * eps * theta / (clip * (1 - wd * np.abs(theta)))
        q = p - interaction - f @ np.linalg.solve(f.T @ f, len(f) * goal)
        require(f"T5.{mode}.positive_targets", q.min() > 0)
        exact("T5.probabilities." + mode, q.sum(1), 1.)
        par = torch.tensor(theta, requires_grad=True)
        lp = torch.log_softmax(torch.tensor(hidden) + torch.tensor(f) @ par, 1)
        loss = -(torch.tensor(q) * lp).sum(1).mean()
        grad = torch.autograd.grad(loss, par)[0].numpy()
        exact("T5.autograd." + mode, grad, f.T @ (p - q) / len(f))
        exact("T5.moments." + mode, grad, goal)
        if mode == "AdamW":
            # Exact real-arithmetic fixed point; use the closed-form gradient to avoid
            # amplifying float64 CE cancellation by 1/eps in the independent step test.
            exact("T5.AdamW.unscaled_stationarity", clip * grad +
                  wd * (np.abs(clip * grad) + eps) * theta, 0.)
            param = torch.nn.Parameter(torch.tensor(theta))
            opt = torch.optim.AdamW([param], lr=.001, eps=eps, weight_decay=wd, foreach=False)
            param.grad = torch.tensor(clip * goal)
            opt.step()  # constant gradient => bias-corrected first two moments g and g^2.
            exact("T5.AdamW.actual_CPU_update", param.detach().numpy(), theta)
            require("T5.AdamW.distinct_from_L2", np.max(np.abs(grad + wd * theta)) > .001)
        results[mode] = dict(score_norm=float(np.linalg.norm(grad)),
                             max_conditional_mismatch=float(np.max(np.abs(p - q))))
    # V0 null moments even for nonconstant conditional target with uniform baseline.
    p0 = np.full((3, 2), .5)
    exact("T5.V0.unmatched_zero_scores", f.T @ (p0 - (p0 - interaction)), 0.)
    # The V1 intercept can be at a stationary point with a nonzero depth score.
    p1 = softmax(hidden + theta[0], axis=1)
    q1 = p1 - .04*np.outer(f[:, 1], [1., -1.])
    exact("T5.V1.independent_intercept", (p1-q1).mean(0), 0.)
    require("T5.intercept_with_nonzero_depth_gradient", np.linalg.norm(f[:, 1] @ (p1-q1)) > .05)
    # Local Hessian for a branch with logit t0*t1 and target distribution (0.7,0.3).
    def branch(t):
        logits = torch.stack([t.prod(), t.new_zeros(())])
        return -(torch.tensor([.7, .3], dtype=t.dtype)*logits.log_softmax(0)).sum()
    hes = torch.autograd.functional.hessian(branch, torch.zeros(2,dtype=torch.float64)).numpy()
    exact("T5.bilinear_curvatures", np.linalg.eigvalsh(hes), [-.2,.2])
    # Independent autograd Jacobian for affine LN with nonzero epsilon.
    d, e = 8, .03
    x, gain = rng.normal(size=(2, d))
    centered = x - x.mean()
    sig = np.sqrt(centered @ centered / d + e)
    a = centered / sig
    jac = np.diag(gain) @ (np.eye(d) - np.ones((d, d)) / d - np.outer(a, a) / d) / sig
    op = lambda t: torch.nn.functional.layer_norm(t, (d,), torch.tensor(gain), None, e)
    j = torch.autograd.functional.jacobian(op, torch.tensor(x)).numpy()
    exact("T5.LayerNorm.J", j, jac)
    exact("T5.LayerNorm.radial", jac @ centered, gain * centered * e / sig**3)
    return results


def accurate_matvec(matrix, vector):
    # Dekker two-product + faithfully summed binary64 terms. The nearly affine
    # LayerNorm column dependency otherwise loses digits through cancellation.
    def split(x):
        large = 134217729.0 * x
        high = large - (large - x)
        return high, x - high
    ah, al = split(matrix)
    bh, bl = split(vector)
    products = matrix * vector
    tails = ((ah * bh - products) + ah * bl + al * bh) + al * bl
    return np.array([math.fsum(itertools.chain(row, tail)) for row, tail in zip(products, tails)])


def geometry(tag, Z, h, d):
    """All inputs already residualized. h keeps its disease-indicator units."""
    n = len(h)
    scale = Z.std(0) + 1e-5
    X = (Z - Z.mean(0)) / scale
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    active = sv > max(X.shape) * np.finfo(float).eps * sv[0]
    U, sv, Vt = U[:, active], sv[active], Vt[active]
    require(f"{tag}.nonempty_space", len(sv) and np.linalg.norm(h) and np.linalg.norm(d))
    H, D = h / np.linalg.norm(h), d / np.linalg.norm(d)
    corr = H @ D
    r = D - corr * H
    require(f"{tag}.independent_disease_depth", r @ r > 1e-12)
    design = X
    # Isolate the small singular direction by an invertible column operation.
    # X@v is evaluated accurately before rescaling. The fitted column space is
    # unchanged in real arithmetic, while QR now resolves the 256th direction.
    ill_conditioned = len(sv) == X.shape[1] and sv[0]/sv[-1] > 1e5
    if ill_conditioned:
        weak = Vt[-1]
        pivot = np.argmax(np.abs(weak))
        design = X.copy()
        design[:, pivot] = accurate_matvec(X, weak) / sv[-1]
        ols_basis = np.linalg.qr(design, mode="reduced")[0]
    else:
        ols_basis = U
    projected = ols_basis @ (ols_basis.T @ r)
    factor = np.sqrt(n) * abs(corr) / (np.linalg.norm(h) * (r @ r))
    bound = factor * np.linalg.norm(projected)
    attaining_weights = None
    # Independent reduced/full least-squares coefficient difference for each ON basis
    # response. Its dual Euclidean norm is the optimum on the response sphere.
    responses = np.sqrt(n) * ols_basis
    full_design = np.column_stack([h, D])
    beta0 = np.linalg.lstsq(h[:, None], responses, rcond=None)[0][0]
    beta1 = np.linalg.lstsq(full_design, responses, rcond=None)[0][0]
    exact(tag + ".dual_OLS_sup", np.linalg.norm(beta0 - beta1), bound, 1e-13)
    if np.linalg.norm(projected) > 1e-14:
        target = np.sqrt(n) * projected / np.linalg.norm(projected)
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        if ill_conditioned:
            multiplier = coef[pivot] / sv[-1]
            coef[pivot] = 0.
            coef += weak * multiplier
        if len(coef) <= 8:
            attaining_weights = (coef / scale).tolist()
        outcome = accurate_matvec(X, coef) if ill_conditioned else X @ coef
        outcome = np.sqrt(n) * outcome / np.linalg.norm(outcome)
        got = h @ outcome / (h @ h) - np.linalg.lstsq(full_design, outcome, rcond=None)[0][0]
        exact(tag + ".attained_OLS_sup", abs(got), bound, 1e-12 if X.shape[1] >= 256 else 1e-13)
    unit_columns = X / np.where(np.linalg.norm(X, axis=0) > 0, np.linalg.norm(X, axis=0), 1.)
    column_y = np.sqrt(n) * unit_columns
    column_bias = h @ column_y / (h @ h) - np.linalg.lstsq(full_design, column_y, rcond=None)[0][0]
    exact(tag + ".all_coordinate_FWL", column_bias,
          (corr / np.linalg.norm(h)) * (r @ column_y) / (r @ r), 1e-13)
    alpha = .1
    # The dual kernel vanishes outside col(X). Solve on its range to avoid
    # cancellation of large null-space components in K @ solve(K + alpha I, u).
    Q = np.linalg.qr(X, mode="reduced")[0] if len(sv) == X.shape[1] else U
    compressed = Q.T @ X
    K = compressed @ compressed.T / X.shape[1]
    eig = sv**2 / X.shape[1]
    out = {}
    for label, u in [("depth", D), ("depth_perp_H", r / np.linalg.norm(r))]:
        weights = (U.T @ u)**2
        y = Q.T @ u
        dual = y @ K @ np.linalg.solve(K + alpha * np.eye(len(y)), y)
        spec = weights @ (eig / (eig + alpha))
        exact(tag + ".ridge_" + label, dual, spec, 1e-13)
        ols = np.sum((ols_basis.T @ u)**2)
        require(f"{tag}.ridge_encloses_OLS.{label}", -1e-13 <= dual <= ols + 1e-13 and ols <= (1 + alpha / min(eig)) * dual + 1e-13)
        out[label] = dict(OLS_R2=ols, ridge_score=spec)
    # A = X.T @ X + p*alpha*I. A^-1 X.T u has squared A-norm J.
    # Verify both primal and dual actions, then fit the two clinical regressions.
    p = X.shape[1]
    unit_r = r / np.linalg.norm(r)
    projection = U.T @ unit_r
    J = out["depth_perp_H"]["ridge_score"]
    ceiling = np.sqrt(n) * abs(corr) / (np.linalg.norm(h) * np.linalg.norm(r))
    ridge_sup = ceiling * np.sqrt(J)
    if J > 0:
        # Evaluate the primal direction by augmented least squares, avoiding
        # normal equations. Compare with the dual action from the thin SVD.
        regularized_design = np.vstack([X, np.sqrt(p*alpha) * np.eye(p)])
        augmented_target = np.r_[unit_r, np.zeros(p)]
        direction = np.linalg.lstsq(regularized_design, augmented_target, rcond=None)[0]
        gradient_residual = X.T @ (unit_r - X @ direction) - p*alpha*direction
        # One residual correction recovers digits in the ellipsoid budget.
        direction += np.linalg.solve(X.T @ X + p*alpha*np.eye(p), gradient_residual)
        dual_direction = Vt.T @ ((sv / (sv**2 + p*alpha)) * projection)
        exact(tag + ".ridge_primal_dual_direction", direction, dual_direction)
        w = np.sqrt(n / J) * direction
        y = X @ w
        # Normalize the quadratic budget by n; these dimensionless sides equal 1.
        exact(tag + ".attained_Ridge_budget", (y @ y + p*alpha*(w @ w)) / n, 1.)
        reduced = h @ y / (h @ h)
        full = np.linalg.lstsq(full_design, y, rcond=None)[0][0]
        exact(tag + ".attained_Ridge_sup", abs(reduced - full), ridge_sup)
    U = ols_basis
    rank2_sq = (U.T @ D) @ (U.T @ D) - 2*corr*((U.T @ D) @ (U.T @ H)) + corr**2*((U.T @ H) @ (U.T @ H))
    exact(tag + ".rank_two_Gram", rank2_sq, projected @ projected, 1e-13)
    require(f"{tag}.coordinate_ceiling", np.max(np.abs(column_bias)) <= bound + 1e-13)
    return dict(n=n, rank=len(sv), n_features=X.shape[1], corr_H_D=corr,
                design_ceiling=ceiling, ridge_supremum=ridge_sup, condition_number=sv[0]/sv[-1],
                lambda_min_positive=min(eig), alpha=alpha, supremum=bound,
                max_coordinate_bias=np.max(np.abs(column_bias)), signed_coordinate_bias=column_bias.tolist(),
                attaining_weights_in_original_columns=attaining_weights,
                conditional_ridge_upper_bound=factor*np.linalg.norm(r)*np.sqrt(
                    (1+alpha/min(eig))*out["depth_perp_H"]["ridge_score"]), **out)


def escape():
    # Sylvester columns other than the DC column are centered and orthonormal.
    n, p = 512, 256
    basis = hadamard(n).astype(float) / np.sqrt(n)
    z = basis[:, 1:p+1]
    h, e = basis[:, p+1], basis[:, p+2]
    R2, c = .45, .4
    d = c*h + np.sqrt(R2/p)*z.sum(1) + np.sqrt(1-c*c-R2)*e
    exact("T6.escape.each_corr_squared", (z.T @ d)**2, R2/p, 1e-13)
    out = geometry("T6.escape", z, np.sqrt(n)*h, d)
    exact("T6.escape.subspace_R2", out["depth"]["OLS_R2"], R2, 1e-13)
    exact("T6.escape.supremum", out["supremum"], abs(c)*np.sqrt(R2)/(1-c*c), 1e-13)
    # Orthogonal to raw depth but not to depth conditioned on disease.
    orth = (h-c*d)[:, None]
    counter = geometry("T6.raw_depth_counterexample", orth, np.sqrt(n)*h, d)
    require("T6.escape.zero_depth_positive_bias", counter["depth"]["OLS_R2"] < 1e-13 and counter["supremum"] > .1)
    return {"p": p, "average_coordinate_r2": R2/p, "spread": out["supremum"],
            "joint_R2": out["depth"]["OLS_R2"], "zero_raw_R2_positive_bias": counter["supremum"]}


def donor_analysis(variants):
    raw = read_json(INPUT_DIR / "unified_table2_297donors_summary.json")
    table = pd.DataFrame(raw["canonical_donor_table"]).set_index("donor_id")
    columns = ["L16_2969", "L17_1785", "L17_1326", "L17_2415"]
    pairs = sorted((str(k), int(v)) for k, v in table.is_ipf.items())
    digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    require("cohort.membership", digest == raw["cohort_diagnostics"]["membership_sha256"] == COHORT_HASH)
    require("cohort.labels", table.index.is_unique and table.is_ipf.value_counts().to_dict() == {0:245,1:52})
    require("cohort.cells_studies", table.n_cells.sum() == raw["n_cells"] == 23596 and table.study.nunique() == 25)
    def center(a):
        return (a - a.groupby(table.study).transform("mean")).to_numpy(dtype=float)

    h, d = center(table.is_ipf), center(table.seq_len)
    a = h @ d / (h @ h)
    r = d - a*h
    ceiling = np.sqrt(len(h)) * abs(a) / np.linalg.norm(r)
    def estimate(name, frame):
        tag = "T6." + name
        require(tag + ".aligned_ids", frame.index.is_unique and set(frame.index) == set(table.index))
        frame = frame.loc[table.index].astype(float)
        raw_z = frame.to_numpy()
        require(tag + ".finite", np.isfinite(raw_z).all())
        fit = geometry(tag, center(frame), h, d)
        exact(tag + ".design_ceiling", fit["design_ceiling"], ceiling)
        means = raw_z.mean(axis=0)
        const_energy = means @ means
        variance = np.square(raw_z - means).sum(axis=1).mean()
        total = np.square(raw_z).sum(axis=1).mean()
        exact(tag + ".energy_partition_fraction", const_energy / total, 1 - variance / total)
        if fit["attaining_weights_in_original_columns"] is not None:
            response = raw_z @ fit["attaining_weights_in_original_columns"]
            studies = pd.get_dummies(table.study).to_numpy(dtype=float)
            design = np.column_stack([table.is_ipf, studies])
            with_depth = np.column_stack([design, table.seq_len / table.seq_len.std()])
            b0 = np.linalg.lstsq(design, response, rcond=None)[0][0]
            b1 = np.linalg.lstsq(with_depth, response, rcond=None)[0][0]
            exact(tag + ".original_study_design", abs(b0-b1), fit["supremum"])
        return dict(raw_mean_norm=np.sqrt(const_energy), sd_rms=np.sqrt(variance),
                    kappa_const=const_energy/total, columns=list(frame.columns), **fit)

    matrices = {"Geneformer": estimate("Geneformer", table[columns])}
    expected = {"scgpt_297donors_2peaks": ["scgpt_L12_497", "scgpt_L11_180"],
                "scgpt_297donors_cls512": [f"scgpt_cls_{i}" for i in range(512)]}
    for index, variant in enumerate(variants):
        prefixes = (["r1_40k"] if index < 6 else []) + [
            "r2_150k" if index < 6 else f"r2v{index}_150k"]
        for prefix in prefixes:
            for pool in ("cls","mean"):
                expected[f"{prefix}_{variant}_297donors_{pool}"] = [f"{pool}_{i}" for i in range(256)]
    folder = INPUT_DIR / "donor297_subspace_matrices"
    require("cohort.matrix_inventory", set(expected) == {f.stem for f in folder.glob("*.csv")} and len(expected) == 30)
    for name, cols in expected.items():
        path = source(folder / (name + ".csv"))
        frame = pd.read_csv(path, dtype={"donor_id":str}).set_index("donor_id")
        require("cohort.schema." + name, frame.columns.is_unique and
                list(frame.columns) == cols)
        fit = estimate(name, frame)
        require("cohort.rank." + name, fit["rank"] == min(272, len(frame.columns)))
        matrices[name] = fit
    exact("T6.full_study_residual_interpolation", matrices["scgpt_297donors_cls512"]["supremum"], ceiling)
    peaks = matrices["scgpt_297donors_2peaks"]
    require("T6.scGPT_2peaks_published_precision", [round(x,4) for x in
            [peaks["max_coordinate_bias"], peaks["supremum"], peaks["ridge_supremum"],
             peaks["depth"]["ridge_score"], peaks["depth_perp_H"]["ridge_score"]]]
            == [.2595,.2815,.2814,.2618,.2381])
    sc = read_json(INPUT_DIR / "scgpt_hlca_deconf_clamp_summary.json")["deconfounding_52ipf"]
    require("historical.scgpt_panel", sc["L12_497"]["rho_seq"] == -.5714 and sc["L12_497"]["loso_pass"] == "0/4")
    return dict(membership_sha256=digest, n_donors=len(table), n_cells=int(table.n_cells.sum()),
                cases=52, controls=245, rank_W=25, residual_dimension=272, depth="donor mean seq_len",
                a=a, norm_h=np.linalg.norm(h), norm_r=np.linalg.norm(r), design_ceiling=ceiling,
                matrices=matrices, scGPT_52_246_separate={key: sc[key] for key in ("L12_497", "L11_180")})


def cap_and_drift(rng):
    tau, gain = 4., .55
    h = rng.normal(size=(32, 64))
    h[:, 0] += 30.
    normed = h / np.sqrt((h*h).mean(1, keepdims=True) + 1e-6)
    a = tau*np.tanh(normed/tau)
    block = a.reshape(-1, 16)
    peak = np.abs(block).max(1)
    s = peak/6
    levels = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    idx = np.abs(np.abs(block[:, :, None]) / s[:, None, None] - levels).argmin(2)
    rounded = np.sign(block)*levels[idx]*s[:, None]
    require("T7.cap_and_scale", np.max(np.abs(a)) < tau and np.max(s) < tau/6)
    require("T7.nearest_rounding_bound", np.all(np.max(np.abs(rounded-block), axis=1) <= s + 1e-15))
    exact("T7.ideal_endpoints", np.abs(rounded).max(1), peak)
    exact("T7.largest_local_spacing", np.diff(s[:, None]*levels).max(1), 2*s)
    W, E = rng.normal(size=(2, 5, 64))
    E *= .03
    error = rounded.reshape(a.shape) - a
    shift = gain*((a+error) @ (W+E).T - a @ W.T)
    terms = gain*(a @ E.T + error @ W.T + error @ E.T)
    exact("T7.writeback_vector", terms, shift)
    q = rng.normal(size=shift.shape)
    gamma, alpha = q @ E, q @ W
    def cov(x, y):
        return ((x-x.mean(0))*(y-y.mean(0))).mean(0)
    projected = (gamma.mean(0)*a.mean(0) + cov(gamma, a) + alpha.mean(0)*error.mean(0)
                 + cov(alpha, error) + (gamma*error).mean(0))
    exact("T7.projected_Eq13", (q*shift).sum(1).mean(), gain*projected.sum())
    require("T7.projected_column_mean_bound", np.all(np.abs(gain*gamma.mean(0)*a.mean(0)) <= abs(gain)*np.abs(gamma.mean(0))*tau))
    require("T7.block_mean_bound", peak.mean()/6 <= tau/6 and abs(h[:,0].mean()) <= np.abs(h[:,:16]).max(1).mean())
    exact("T7.fixed_projection_SNR", abs((-2*a[:,0]).mean())/(-2*a[:,0]).std(),
          abs(a[:,0].mean())/a[:,0].std(), tolerance=1e-12)
    # C under common rescaling, both signs present.
    diff = np.array([3., -1.])
    C = lambda u: abs(u.mean()) / np.abs(u).mean()
    exact("T7.C_scale_invariance", C(diff), C(.1*diff))
    # Actual simulator scale on a max-P tensor, second block with amax 3.8.
    P = 4.
    effective = (torch.tensor(3.8/6/(P/448)).to(torch.float8_e4m3fn).float().item()*P/448)
    require("T7.stored_scale_exceeds_ideal", effective > 3.8/6)
    return dict(tau=tau, observed_max=float(peak.max()), max_ideal_scale=s.max(),
                mean_uncapped_anchor=h[:,0].mean(), mean_capped_anchor=a[:,0].mean(),
                local_scale_ideal=3.8/6, local_scale_FP8=effective, homogeneous_C=C(diff),
                mean_before_after=[diff.mean(), (.1*diff).mean()])


def model_module(path, name):
    spec = importlib.util.spec_from_file_location(name, source(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialization(old, new):
    """Matched synthetic masks and random labels; no donor or checkpoint supplied here."""
    gen = torch.Generator().manual_seed(SEED)
    V = 20275
    ids = torch.randint(3, V, (6, 32), generator=gen)
    valid = torch.ones_like(ids, dtype=torch.bool)
    masked = torch.rand(ids.shape, generator=gen) < .15
    labels = ids[masked]
    ids[masked] = 1
    stats = {}
    for label, module in [("Round1_default", old), ("only_tied_table_times_0.02", old),
                          ("revised_joint_init", new)]:
        torch.manual_seed(20261205)
        model = module.Model(V, module.VARIANTS[0], np.zeros(V), 4.).eval()
        with torch.no_grad():
            if label == "only_tied_table_times_0.02":
                model.tok_emb.weight.mul_(.02)
            x = model.encode_all(ids, valid)[masked]
            logits = model.head(x)
            require(f"init.{label}.weight_tying", model.head.weight is model.tok_emb.weight)
            stats[label] = dict(CE=torch.nn.functional.cross_entropy(logits, labels).item(),
                                sd=logits.std(1, unbiased=False).mean().item(),
                                mask_logit=logits[:, 1].mean().item(),
                                fraction_mask_argmax=(logits.argmax(1)==1).float().mean().item(),
                                n_targets=len(labels))
    require("init.synthetic_logit_spread", stats["Round1_default"]["sd"] > 10 and .2 < stats["revised_joint_init"]["sd"] < .5)
    # Exact variance relation in a finite isotropic distribution on +/- canonical axes.
    x = np.resize([1., -1.], 256)
    for sd in [1., .02]:
        logits = np.concatenate([16*sd*x, -16*sd*x])
        exact("T5.isotropic_variance." + str(sd), np.var(logits), sd**2*(x@x))
    return stats


def pilot(old, new, reference_hash):
    path = INPUT_DIR/"anchor_pilot_40k_3500s"
    csv = source(path/"pilot_metrics.csv")
    reference = HERE / "round1_40k_pilot_metrics_ref.csv"
    require("R1.exact_reference_csv", hashlib.sha256(csv.read_bytes()).hexdigest() == reference_hash
            and (not reference.exists() or source(reference).read_bytes() == csv.read_bytes()))
    df = pd.read_csv(csv)
    summary = read_json(path/"pilot_summary.json")
    cfg = summary["config"]
    require("R1.configuration", cfg["steps"] == 3500 and cfg["vocab_size"] == 20275 and cfg["weight_decay"] == .01)
    require("R1.variant_coverage", set(df.variant) == set(old.VARIANTS) and len(df) == 36)
    require("R1.unique_endpoints", not df.duplicated(["variant", "readout", "quant_mode"]).any())
    out = {}
    for variant in old.VARIANTS:
        metrics = summary["results"][variant]
        rows = df[df.variant == variant]
        require(f"R1.{variant}.budget", set(rows.steps) == {3500} and set(rows.n_donors) == {297})
        exact("R1.MLM." + variant, rows.val_loss_mlm, metrics["val_loss_mlm"])
        if metrics["val_loss_zero_depth"] is not None:
            exact("R1.zero_depth." + variant, rows.val_loss_zero_depth, metrics["val_loss_zero_depth"])
        pools = {}
        for pool in ["cls", "mean"]:
            frame = rows[rows.readout == pool]
            require(f"R1.{variant}.{pool}.modes", set(frame.quant_mode) == set(new.QUANT_MODES))
            clinical = metrics["readouts"][pool]["clinical"]
            require(f"R1.{variant}.{pool}.cohort", clinical["membership_sha256"] == "5fd328b506c2e83cb6f262cef5d2db74040b073fb4a1b77f6a70ac542eb68f76")
            for key in ["ols_survivors", "loso_survivors"]:
                require(f"R1.{variant}.{pool}.{key}", set(frame[key]) == {clinical[key]})
            exact(f"R1.{variant}.{pool}.heldout_raw", frame.depth_r2_raw, metrics["readouts"][pool]["depth_r2_raw"])
            record = frame[frame.quant_mode == "nvfp4_rot_off"].iloc[0]
            pools[pool] = {k:float(record[k]) for k in ["depth_r2_raw","depth_r2_panel_seq_len",
                              "l6_top1_abs","l6_gain","coh_ratio","ols_survivors","loso_survivors"]}
        if variant[:2] in {"V3","V4","V5"}:
            require(f"R1.{variant}.initial_cap", max(g["fc2_input_max_abs"] for g in metrics["initial_geometry"]) <= cfg["softcap"])
            require(f"R1.{variant}.terminal_cap", max(v["l6_top1_abs"] for v in pools.values()) <= cfg["softcap"])
        out[variant] = dict(val_loss_mlm=metrics["val_loss_mlm"], zero_depth=metrics["val_loss_zero_depth"],
                            val_orth=metrics["val_orth"], **pools)
    v5 = out[old.VARIANTS[-1]]
    exact("R1.V5.masked_score", df[df.variant == old.VARIANTS[-1]].val_orth, v5["val_orth"])
    require("R1.V5.different_views", v5["val_orth"] < .005 and v5["cls"]["depth_r2_raw"] > .42 and v5["mean"]["depth_r2_raw"] > .56)
    # Implementation check on held-fixed synthetic views, separate from float64 identities.
    inputs = torch.tensor(hadamard(16)[:, 1:7].copy(),dtype=torch.float32)
    target = torch.stack([inputs[:, 0], inputs[:, 1]], dim=1)
    z = inputs.numpy() / (1 + 1e-5)
    K = (z.astype(float) @ z.astype(float).T)/z.shape[1]
    unit = target.numpy()/4.
    expected = np.sum(unit*(K @ np.linalg.solve(K+.1*np.eye(16), unit)), axis=0).mean()
    implemented = float(new.subspace_ridge_r2(inputs, target))
    require("R1.synthetic_revised_float32", abs(implemented - expected) < 5e-6)
    old_score = float(old.depth_orthogonality({"cls":inputs, "mean":inputs}, target))
    require("R1.synthetic_old_float32", abs(old_score - 1/6) < 2e-6)
    model = new.Model(32, new.VARIANTS[3], np.zeros(32), 4., d=16, ff=32, layers=1)
    # Actual float32 E4M3 two-level code path. The second block's amax is not exact.
    operand = torch.tensor([[4., 2., 1., .5] * 4 + [3.8, 1.9, .95, .475] * 4])
    stored = new._sim_quant(operand, "nvfp4_rot_off", model._rot, model._levels, model._mids)
    tensor_scale = np.float32(4/448)
    reference = torch.tensor([72.,72.]).repeat_interleave(16)*float(tensor_scale)
    ix = torch.bucketize((operand/reference).abs().contiguous(), model._mids)
    exact("T7.actual_simulator_codebook", stored.numpy(), (model._levels[ix]*reference).numpy())
    sim_endpoint_error = float(stored[0,16] - operand[0,16])
    require("T7.simulated_endpoint_error", abs(sim_endpoint_error) > .01)
    return dict(rows=len(df), training_cells=cfg["corpus"]["n_train"], validation_cells=cfg["corpus"]["n_val"],
                probe_donors=[cfg["probe_train_donors"],cfg["probe_test_donors"]], variants=out,
                synthetic_revised_float32_error=abs(implemented-expected),
                synthetic_old_float32_score=old_score, stored_scale_endpoint_error=sim_endpoint_error)


def archived(legacy):
    historical = legacy["model_excerpt"]
    require("history.FC2_bias", "self.fc2 = nn.Linear(d_ff, d_model)" in historical)
    require("history.hidden_bias_parameter", "nn.Parameter(torch.zeros(d_model)) if explicit_bias else None" in historical)
    require("history.hidden_bias_location", "out = out + self.global_bias" in historical)
    require("history.decoder_bias", "self.head = nn.Linear(d_model, vocab_size, bias=False)" in historical)
    require("history.decoder_tied", "self.head.weight = self.tok_emb.weight" in historical)
    # A historical hidden bias has an exactly equivalent FC2-bias parameterization.
    rng = np.random.default_rng(SEED + 1)
    h, W = rng.normal(size=(6,11)), rng.normal(size=(7,11))
    b, hidden_bias = rng.normal(size=(2,7))
    exact("M1.hidden_bias_fold", (h @ W.T + b) + hidden_bias, h @ W.T + (b + hidden_bias))
    rec = read_json(INPUT_DIR / "pretrain_500k_anchor_audit_summary.json")
    pool = pd.read_csv(io.StringIO(legacy["Figure_5/5b_error_decomposition.csv"]))
    arms = pd.read_csv(io.StringIO(legacy["Figure_2/SourceData_Fig2d_donor_masked_loss.csv"]))
    require("history.seven_checkpoints", len(rec)==7)
    for key, item in rec.items():
        layers = item["all_layers"]
        top = max(layers, key=lambda x:x["top1_abs"])
        require(f"history.{key}.peak_layer_channel", len(layers)==6 and item["peak_layer"]==f"L{top['layer']}/6" and top["ch"]==item["peak_ch"])
        # Two published display precisions; the comparison is rounded, not an exact identity.
        require(f"history.{key}.peak_rounding", abs(top["top1_abs"] - item["top1_abs"]) < .001)
    require("history.M1_depth", all(rec["M1_Unbound_s"+s]["rho_depth"] < -.52 for s in ["05","06","07"]))
    require("history.M0_peak", rec["M0_Baseline_s05"]["peak_ch"] == 729)
    archived_zero = arms.Zero_1785_CLS_Low_freq_dCE - arms.Zero_1785_CLS_High_freq_dCE
    archived_mean = arms.MeanClamp_1785_CLS_Low_freq_dCE - arms.MeanClamp_1785_CLS_High_freq_dCE
    require("history.paired_donors", archived_zero.dropna().index.equals(archived_mean.dropna().index))
    retention = 1-archived_mean.mean()/archived_zero.mean()
    out = {}
    for label, rows in pool.groupby("quant"):
        rows = rows.sort_values("T")
        lower = rows.coh_norm / np.hypot(rows.coh_norm, rows.rand_rms)
        require(f"T4.{label}.eight_prefixes_Jensen", len(rows) == 8 and (lower <= rows.coh_ratio).all() and (rows.coh_ratio <= 1).all())
        out[label] = dict(drop=rows.rand_rms.iloc[0]/rows.rand_rms.iloc[-1],
                          shared_range=[rows.coh_norm.min(),rows.coh_norm.max()])
    return dict(explicit_bias_location="post-FC2, hidden dimension; decoder tied and bias-free",
                checkpoints={k:{key:v[key] for key in ("peak_layer","peak_ch","cv","iso","rho_depth","msk_rho_freq")}
                             for k,v in rec.items()}, pool=out, retained_fraction=retention,
                zero_T=archived_zero.mean(), mean_remaining_T=archived_mean.mean())


def manuscript_sources(legacy):
    """Check published English table transcription and recompute selected figure estimands."""
    table_map = [(47,53,"Table_1"),(81,91,"Table_2"),(105,121,"Table_3a"),
                 (120,136,"Table_3b"),(135,151,"Table_3c"),(231,236,"Supplementary_Table_1"),
                 (251,256,"Supplementary_Table_2"),(261,266,"Supplementary_Table_3"),
                 (275,280,"Supplementary_Table_4a"),(286,291,"Supplementary_Table_4b"),
                 (297,302,"Supplementary_Table_5a"),(314,319,"Supplementary_Table_5b"),
                 (324,329,"Supplementary_Table_5c"),(341,346,"Supplementary_Table_5d"),
                 (353,358,"Supplementary_Table_6")]
    en, zh = legacy["en"], legacy["zh"]
    def numbers(s):
        s = s.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻−", "0123456789--"))
        return re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?",s)
    def plain(text):
        return "".join(text.split()).replace("**", "").replace(chr(96), "").replace(r"\|", "|").strip("|")
    result = {}
    for english, chinese, name in table_map:
        tsv = legacy["Reported_tables/"+name+".tsv"].replace("\r\r\n","\n")
        rows = [row for row in csv.reader(io.StringIO(tsv),delimiter="\t") if row]
        differences = []
        for offset, row in enumerate(rows[1:],1):
            nums = numbers(en[english+offset])
            require(f"tables.{name}.row_{offset:02d}", bool(nums) and nums == numbers(" ".join(row)))
            require(f"tables.{name}.row_{offset:02d}.text",
                    plain(en[english+offset]) == plain("|".join(row)))
            if nums != numbers(zh[chinese+offset]):
                differences.append(chinese+offset+1)
        result[name] = dict(data_rows=len(rows)-1, en_header=english, zh_header=chinese,
                            zh_numeric_strings_differ_from_en=differences)
    census = pd.read_csv(io.StringIO(legacy["Figure_1/1a_22_model_peaks.csv"]))
    mlm = census[census.objective=="mlm"]
    de = pd.read_csv(io.StringIO(legacy["Figure_5/5d_all_24_conditions.csv"]))
    de["shift"] = (de.q_mac_pct-de.bf_mac_pct).abs()+(de.q_mono_pct-de.bf_mono_pct).abs()
    pairs = de.pivot(index=["seed","variant","quant"],columns="pool",values="shift")
    figs = json.loads(legacy["Figure_4/4a_block16.json"])
    require("tables.15_tables_125_rows", len(result) == 15 and sum(v["data_rows"] for v in result.values()) == 125)
    require("tables.source_figure_denominators", len(census)==22 and len(mlm)==18 and len(pairs)==12)
    return dict(english_table_transcription=result,
                literal_fig1_late_count=int((mlm.rel_depth>=.85).sum()),
                literal_fig1_CV_lt_005=mlm.loc[mlm.top1_cv<.05,"model"].tolist(),
                Fig4_block16=figs,
                Fig5d_increases=int((pairs.mean_pool>pairs.cls).sum()),
                Fig5d_medians=pairs.median().to_dict(),
                Fig5d_signed_rank_p=float(wilcoxon(pairs.mean_pool,pairs.cls,method="exact").pvalue))


# Lossless frozen source excerpts for a portable copy of the analysis directory.
# In the manuscript checkout, independently read the live files at their original
# paths. A partial checkout still validates every available live source.
def legacy_sources():
    data = json.loads(zlib.decompress(base64.b64decode(_FROZEN_EXCERPTS)))
    for lang in ("en", "zh"):
        path = HERE.parent / f"manuscript_{lang}_nc_final.md"
        if path.exists():
            data[lang] = source(path).read_text(encoding="utf-8-sig").splitlines()
    packs = list(HERE.parent.glob("NC_*/01_*/04_Source_Data.zip"))
    if len(packs) > 1:
        raise ValueError("Ambiguous manuscript source archive")
    if packs:
        with zipfile.ZipFile(source(packs[0])) as archive:
            for name in (k for k in data if k.startswith(("Reported_tables/", "Figure_"))):
                data[name] = archive.read(name).decode("utf-8-sig")
    return data


def round2_analysis():
    """Compare all Round-2 exported scalars, then audit the scientific contrasts."""
    variants = ("V0_StdPreLN", "V1_VocabPrior", "V2_LogitDepthBypass", "V3_MidFFNCap",
                "V4_BypassPlusCap", "V5_AnchorFree", "V6_PairedThinning", "V7_VarPreservedDeconf")
    steps = [0, 100, 250, 500, 1000, 2000, 4000, 7000, 10000, 12000]
    pools = ("cls", "mean")
    modes = ("nvfp4_rot_off", "nvfp4_rot_on", "w4a16_g128")
    digest = COHORT_HASH
    panels = [("anchor_evol_150k_12000s", variants[:6]),
              ("anchor_evol_150k_12000s_v6", variants[:7]),
              ("anchor_evol_150k_12000s_v7", variants[7:])]
    endpoints = {}
    originals = {}

    def numeric_row(tag, exported, reference):
        # parse with float_precision="round_trip"; distinguish unavailable scalars from zero
        require(tag + ".columns", set(exported.index) == set(reference))
        absent = [k for k, value in reference.items() if value is None]
        require(tag + ".null_mask", set(exported.index[exported.isna()]) == set(absent))
        present = [k for k in reference if k not in absent]
        exact(tag, exported[present].to_numpy(dtype=float), [reference[k] for k in present], 1e-13)

    for folder, expected in panels:
        path = INPUT_DIR / folder
        archive = read_json(path / "pilot_summary.json")
        cfg, results = archive["config"], archive["results"]
        tag = "R2." + folder
        require(tag + ".models", set(cfg["variants"]) == set(results) == set(expected))
        require(tag + ".design", cfg["corpus"]["n_train"] == 148976 and cfg["corpus"]["n_val"] == 1024
                and cfg["steps"] == 12000 and cfg["seed"] == 20261205 and not cfg["synthetic"]
                and (cfg["d"], cfg["ff"], cfg["layers"]) == (256, 1024, 6)
                and [cfg["probe_train_donors"], cfg["probe_test_donors"]] == [218, 230]
                and len(set(cfg["probe_classes"])) == 10)
        metrics = pd.read_csv(source(path / "pilot_metrics.csv"), float_precision="round_trip")
        metrics = metrics.set_index(["variant", "readout", "quant_mode"], verify_integrity=True)
        traj = pd.read_csv(source(path / "pilot_trajectory.csv"), float_precision="round_trip")
        traj = traj.set_index(["variant", "step"], verify_integrity=True)
        require(tag + ".metrics_grid", set(metrics.index) ==
                {(v, p, q) for v in expected for p in pools for q in modes})
        require(tag + ".trajectory_grid", set(traj.index) == {(v, t) for v in expected for t in steps})
        if folder.endswith("_v6"):
            reuse_log = source(path / "run.log").read_text(encoding="utf-8-sig")
        for variant in expected:
            item = results[variant]
            t = tag + "." + variant
            training, anchor = item["training"], item["anchor"]
            require(t + ".budget", training["steps"] == 12000 and training["masked_targets_seen"] == 114496935
                    and item["n_val_targets"] == 76158)
            if folder == panels[0][0]:
                originals[variant] = item
            elif variant in originals:
                old = originals[variant]
                require(t + ".checkpoint_reuse", "Reusing saved checkpoint for " + variant + ":" in reuse_log)
                require(t + ".old_archive_fields", all(item[k] == old[k] for k in old if k != "readouts")
                        and all(item["readouts"][p][k] == value for p in pools
                                for k, value in old["readouts"][p].items()))
            snaps = training["trajectory"]
            require(t + ".ordered_milestones", [s["step"] for s in snaps] == steps)
            for snap in snaps:
                numeric_row(t + ".snapshot." + str(snap["step"]), traj.loc[(variant, snap["step"]), :],
                            {k: v for k, v in snap.items() if k != "step"})
            ts = traj.loc[variant].loc[steps]
            exact(t + ".T1_all_ten", ts.T_low_minus_high, ts.target_gain_low_minus_high - ts.kl_cost_low_minus_high, 1e-13)
            require(t + ".trajectory_ranges", (ts.fisher_var_mean >= 0).all() and (ts.l6_cv >= 0).all()
                    and ts.global_peak_layer.isin(range(1, 7)).all()
                    and ts.cls_acc.between(0, 1).all() and ts.mean_acc.between(0, 1).all())
            exact(t + ".final_MLM", snaps[-1]["val_loss_mlm"], item["val_loss_mlm"], 1e-13)
            for pool in pools:
                ro = item["readouts"][pool]
                prefix = "" if pool == "cls" else "mean_pool_"
                layers = anchor["all_layers" if pool == "cls" else "mean_pool_layers"]
                require(t + "." + pool + ".peaks", len(layers) == 6
                        and [row["layer"] for row in layers] == list(range(1, 7))
                        and anchor[prefix + "peak"] == max(layers, key=lambda x: x["top1_abs"])
                        and anchor[prefix + "l6"] == layers[-1])
                clinical = ro["clinical"]
                require(t + "." + pool + ".cohort", clinical["membership_sha256"] == digest
                        and [clinical[k] for k in ("n_donors", "n_ipf", "n_normal", "n_cells")] == [297, 52, 245, 23596])
                chans = clinical["top10_channels"]
                require(t + "." + pool + ".screen", len(chans) == 10 and
                        clinical["ols_survivors"] == sum(c["full_ols_p"] < .05 for c in chans)
                        and clinical["loso_survivors"] == sum(c["full_ols_p"] < .05 and c["loso_p_lt_05"] >= 3 for c in chans))
                for mode in modes:
                    quant = ro["quant"][mode]
                    fields = {k: item[k] for k in ("val_loss_mlm", "val_loss_zero_depth", "val_orth", "val_objective")}
                    fields["steps"] = training["steps"]
                    fields.update({k: ro[k] for k in ro if k in metrics.columns})
                    for part in ("peak", "l6"):
                        fields.update({part + "_" + k: v for k, v in anchor[prefix + part].items()
                                       if not isinstance(v, (list, dict))})
                    fields.update({k: anchor["causal"][k] for k in ("cls_rho_freq", "msk_rho_freq", "ribo_msk_med_diff", "ribo_msk_p")})
                    fields.update({k: v for k, v in clinical.items() if k in metrics.columns})
                    for k, v in quant.items():
                        if isinstance(v, dict):
                            fields.update({k + "_" + j: x for j, x in v.items()})
                        else:
                            fields[k] = v
                    numeric_row(t + "." + pool + "." + mode, metrics.loc[(variant, pool, mode), :], fields)
            final = snaps[-1]
            target = [anchor["peak"][k] for k in ("layer", "top1_abs", "iso", "cv")]
            target.extend(anchor["l6"][k] for k in ("top1_abs", "iso", "cv", "max_abs_rho_raw_depth"))
            exact(t + ".endpoint_geometry", [final[k] for k in ("global_peak_layer", "global_peak_top1_abs",
                  "global_peak_iso", "global_peak_cv", "l6_top1_abs", "l6_iso", "l6_cv", "l6_max_abs_rho_raw_depth")],
                  target, 1e-13)
            if folder != panels[0][0]:
                endpoint = {"val_loss_mlm": item["val_loss_mlm"], "val_loss_zero_depth": item["val_loss_zero_depth"],
                            "msk_rho_freq_full": anchor["causal"]["msk_rho_freq"], "trajectory": snaps}
                for pool in pools:
                    row = metrics.loc[(variant, pool, "nvfp4_rot_off"), :]
                    keys = ("bf16_acc", "depth_r2_raw", "within_class_depth_r2_raw", "bio_eta2_raw", "thin_embed_cos",
                            "thin_pred_agree", "thin_l6_peak_shift", "coh_ratio", "flip_pct", "ols_survivors", "loso_survivors",
                            "l6_max_abs_rho_raw_depth", "l6_iso", "l6_cv", "l6_top1_abs")
                    endpoint[pool] = {k: float(row[k]) for k in keys}
                    layers = anchor["all_layers" if pool == "cls" else "mean_pool_layers"]
                    endpoint[pool]["layers"] = [{k: layer[k] for k in ("layer", "channel", "top1_abs", "cv", "iso")}
                                                for layer in layers]
                endpoints[variant] = endpoint

    # Display precision is an empirical regression check, separate from identity errors.
    benchmark = [endpoints[name] for name in variants]
    def displayed(tag, observed, reference, digits):
        require("R2.display." + tag, [round(float(x), digits) for x in observed] == reference)

    displayed("MLM", [v["val_loss_mlm"] for v in benchmark],
              [4.0526, 4.1759, 4.1582, 4.0712, 4.0734, 4.1226, 4.0789, 4.4934], 4)
    for key, digits, ref in [
        ("bf16_acc", 4, [.9436,.9569,.9542,.9528,.9363,.9511,.9230,.9535,.9407,.9514,.6918,.7882,.9383,.9466,.9082,.8604]),
        ("depth_r2_raw", 4, [.9557,.9887,.9663,.9886,.9306,.9876,.9253,.9880,.9543,.9872,.1969,.1219,.9806,.9844,.4904,.5714]),
        ("within_class_depth_r2_raw", 4, [.9505,.9873,.9623,.9873,.9241,.9860,.9172,.9865,.9490,.9856,.2585,.2778,.9783,.9826,.5439,.5992]),
        ("bio_eta2_raw", 4, [.1188]*16),
        ("thin_embed_cos", 4, [.3712,.9147,.9108,.9117,.5113,.9042,.2293,.9093,.7323,.8921,.8719,.8764,.9997,.9994,.9964,.9975]),
        ("thin_pred_agree", 4, [.9227,.9355,.9318,.9100,.8927,.9255,.8745,.9073,.9100,.9036,.7591,.8491,.8836,.8436,.8991,.8764]),
        ("coh_ratio", 4, [.1781,.4618,.3445,.5132,.0981,.4834,.1409,.4782,.2345,.4433,.5342,.5883,.7882,.9400,.4280,.5150]),
        ("flip_pct", 2, [2.09,1.71,3.34,2.68,4.12,1.55,3.54,1.60,4.04,1.88,36.22,28.26,29.77,12.54,6.42,7.28]),
        ("ols_survivors", 0, [6,3,7,4,5,4,3,4,1,6,0,0,9,5,6,9]),
        ("loso_survivors", 0, [5,2,7,4,5,4,3,2,1,5,0,0,8,4,3,6]),
    ]:
        displayed(key, [v[p][key] for v in benchmark for p in pools], ref, digits)
    def at(index, step, key):
        return benchmark[index]["trajectory"][steps.index(step)][key]

    displayed("step0_mlm", [at(i, 0, "val_loss_mlm") for i in range(8)],
              [9.9701, 9.1570, 9.1570, 9.9703, 9.1583, 9.1583, 9.1583, 9.1583], 4)
    displayed("step500_mlm", [at(i, 500, "val_loss_mlm") for i in range(8)],
              [9.0025,8.6399,8.6389,9.0090,8.6304,8.9076,8.6572,9.0127], 4)
    displayed("step500_cls_acc", [at(i, 500, "cls_acc") for i in range(8)],
              [.6509,.8509,.8464,.6145,.8336,.6182,.8264,.4291], 4)
    displayed("step2000_mean_acc", [at(i, 2000, "mean_acc") for i in (0,3)], [.9127,.9127], 4)
    displayed("step2000_mean_depth", [at(i, 2000, "mean_depth_r2") for i in (0,3)], [.9767,.9796], 4)
    displayed("late_isolation", [at(i, step, "l6_iso") for i, step in [(0,2000),(0,4000),(3,2000),(3,4000),(3,7000)]],
              [6.47,18.17,3.26,11.51,21.66], 2)
    displayed("V3_V4_global_peak_layers", [at(i, 12000, "global_peak_layer") for i in (3,4)], [1,2], 0)
    t3, t4 = [at(i, 12000, "T_low_minus_high") for i in (3,4)]
    displayed("V3_V4_T", [t3,t4], [.01405,.00029], 5)
    displayed("V3_V4_T_ratio", [t3/t4], [48.3], 1)
    displayed("V3_full_MASK_frequency", [benchmark[3]["msk_rho_freq_full"]], [-.3929], 4)
    displayed("V4_V7_zero_depth", [benchmark[i]["val_loss_zero_depth"] for i in (4,7)], [4.0983,4.5470], 4)
    displayed("V5_L1_CLS_CV", [benchmark[5]["cls"]["layers"][0]["cv"]], [.0013], 4)
    displayed("V6_layer_CLS_CV", [l["cv"] for l in benchmark[6]["cls"]["layers"]],
              [.0019,.0105,.0055,.0044,.0049,.0000], 4)
    displayed("V6_L6_mean_CV", [benchmark[6]["mean"]["l6_cv"]], [.0002], 4)
    displayed("V7_layer_CLS_CV", [l["cv"] for l in benchmark[7]["cls"]["layers"]],
              [.9680,1.0805,.9936,.9515,1.1891,1.0486], 4)
    displayed("V7_layer_CLS_iso", [l["iso"] for l in benchmark[7]["cls"]["layers"]],
              [6.97,6.63,6.24,6.40,5.47,5.41], 2)
    displayed("V7_CLS_peak_amplitudes", [benchmark[7]["cls"]["layers"][l]["top1_abs"] for l in (0,5)], [2.032,1.696], 3)
    displayed("V7_L6_max_rho", [benchmark[7]["cls"]["l6_max_abs_rho_raw_depth"]], [.403], 3)
    require("R2.V7_peak_CV_below_one", all(
        [l["layer"] for l in benchmark[7][p]["layers"] if l["cv"] < 1] == expected_layers
        for p, expected_layers in (("cls", [1,3,4]), ("mean", [4]))))
    for p in pools:
        require("R2.V7_tradeoff." + p, all(
            benchmark[i][p]["flip_pct"] < benchmark[7][p]["flip_pct"] < benchmark[j][p]["flip_pct"]
            and benchmark[5][p]["bf16_acc"] < benchmark[7][p]["bf16_acc"] < benchmark[i][p]["bf16_acc"]
            and benchmark[i]["val_loss_mlm"] < benchmark[7]["val_loss_mlm"]
            for i in (0,4) for j in (5,6)))
    return dict(seed=20261205, training_cells=148976, validation_cells=1024, milestones=steps,
                probe_donors=[218,230], unique_metric_rows=48, unique_snapshots=80,
                T_V3_over_V4=t3/t4, full_evaluation_quant_mode=modes[0], variants=endpoints)


def theorem8(rng):
    """Double-precision finite-panel examples, attained limits and counterexamples."""
    def check(name, actual, expected):
        return exact("T8." + name, actual, expected, tolerance=1e-13)

    def holds(name, condition):
        require("T8." + name, condition)

    # Population moments use denominator n; a zero-energy column has no CV or share.
    z = rng.normal(size=(16, 7)) + np.linspace(-2, 2, 7)
    mean = z.mean(0)
    variance = z.var(0)
    energy = np.square(z).sum(1).mean()
    check("energy", energy, mean @ mean + variance.sum())
    check("global_constant_share", mean @ mean / energy, 1 - variance.sum() / energy)
    cv = np.sqrt(variance) / abs(mean)
    share = mean ** 2 / np.square(z).mean(0)
    check("coordinate_share", share, 1 / (1 + cv ** 2))
    holds("coordinate_threshold", np.array_equal(share > .5, cv < 1))

    x = rng.normal(size=(8, 5))
    x[0] = 1  # Positive epsilon defines the zero-centered row as zero.
    centered = x - x.mean(1, keepdims=True)
    width = x.shape[1]
    mass = np.square(centered).sum(1)
    eps_ln = .125
    normalized = torch.nn.functional.layer_norm(torch.from_numpy(x), (width,), eps=eps_ln).numpy()
    check("LN_positive_epsilon", np.square(normalized).sum(1),
          width * mass / (mass + width * eps_ln))
    holds("LN_strict_norm_bound", np.all(np.square(normalized).sum(1) < width))
    gain, bias = rng.normal(size=(2, width))
    affine = torch.nn.functional.layer_norm(torch.from_numpy(x), (width,),
                                          torch.from_numpy(gain), torch.from_numpy(bias), eps_ln).numpy()
    check("affine_LN", affine, gain * normalized + bias)
    check("affine_energy", np.square(affine).sum(1).mean(),
          np.square(affine.mean(0)).sum() + affine.var(0).sum())
    # On a fixed sphere, all variance vanishes as cells approach the same point.
    # The third coordinate is [0, a] and keeps CV=1, despite its shrinking variance.
    sphere_dispersion = []
    for j, step in enumerate((.25, .0625, .015625)):
        sample = torch.tensor([[1., -1., 0., 0.], [1., -1., step, -step]], dtype=torch.float64)
        sphere = 1.5 * torch.nn.functional.layer_norm(sample, (4,), eps=0.).numpy()
        residual_energy = sphere.var(0).sum()
        check(f"fixed_LN_norm_{j}", np.square(sphere).sum(1), 9.)
        check(f"fixed_LN_transfer_{j}", np.square(sphere.mean(0)).sum(), 9. - residual_energy)
        check(f"vanishing_mean_CV_{j}", sphere[:, 2].std() / abs(sphere[:, 2].mean()), 1.)
        sphere_dispersion.append(residual_energy)
    holds("LN_variance_shrinks", np.all(np.diff(sphere_dispersion) < 0))

    # Exactly representable (dyadic) centers make the design rank stable near collapse.
    d = np.tile(np.array([-3., -1., 1., 3.]) / 4, 3)
    u = np.outer(d, [1., 2., -.5])
    up = np.outer(np.roll(d, 1), [-.5, 1., .5])
    mu = np.array([1., 1., 2.])
    sd = u.std(0)
    weights = np.array([[1., .5, 0.], [-1., 0., .5]])
    intercept = np.array([.125, -.125])
    delta = np.array([.03125, -.015625, .0078125])
    baseline = (u / sd) @ weights.T + intercept
    m = max(np.linalg.norm(v, axis=1).max() for v in (u, up))
    signal_energy = np.square(u).sum(1).mean()
    epsilons = [.25, .0625, .015625]
    cosine_losses, kappa_values = [], []
    for j, eps in enumerate(epsilons):
        a, b = mu + eps * u, mu + eps * up
        an, bn = (np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
        cos_loss = 1 - np.sum((a / an) * (b / bn), axis=1)
        check(f"cosine_identity_{j}", cos_loss, .5 * np.square(a / an - b / bn).sum(1))
        holds(f"cosine_quadratic_bound_{j}",
              eps * m < np.linalg.norm(mu) / 2 and
              np.all(cos_loss <= 2 * eps ** 2 * np.square(u - up).sum(1) / (mu @ mu) + 1e-15))
        kappa = np.square(a.mean(0)).sum() / np.square(a).sum(1).mean()
        check(f"constant_shortcut_{j}", 1 - kappa, eps ** 2 * signal_energy / (mu @ mu + eps ** 2 * signal_energy))
        ac = a - a.mean(0)
        fit = ac @ np.linalg.lstsq(ac, d, rcond=None)[0]
        check(f"OLS_depth_invariance_{j}", np.square(fit).sum() / (d @ d), 1.)
        check(f"standardizer_{j}", a.std(0), eps * sd)
        logits = (ac / a.std(0)) @ weights.T + intercept
        shifted = ((a + delta - a.mean(0)) / a.std(0)) @ weights.T + intercept
        check(f"standardized_clean_logits_{j}", logits, baseline)
        check(f"additive_logit_amplification_{j}", shifted - logits, weights @ (delta / sd) / eps)
        check(f"margin_amplification_{j}", (shifted - logits) @ np.array([1., -1.]),
              (weights[0] - weights[1]) @ (delta / sd) / eps)
        cosine_losses.append(float(cos_loss.mean()))
        kappa_values.append(float(kappa))
    holds("cosine_decreases_and_constant_share_rises",
          np.all(np.diff(cosine_losses) < 0) and np.all(np.diff(kappa_values) > 0))
    # Nonzero common-mode additive error changes both logits equally at every scale.
    common = weights @ np.array([0., 1., 1.])
    check("common_mode_zero_margin", common, [.5, .5])
    # Independent curvature of the paired cosine loss at the collapsed solution.
    shift = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    za = torch.from_numpy(mu) + shift * torch.from_numpy(u)
    zb = torch.from_numpy(mu) + shift * torch.from_numpy(up)
    loss = (1 - torch.nn.functional.cosine_similarity(za, zb, dim=1)).mean()
    score = torch.autograd.grad(loss, shift, create_graph=True)[0]
    curvature = torch.autograd.grad(score, shift)[0].item()
    perpendicular = (u - up) - np.outer((u - up) @ mu, mu) / (mu @ mu)
    check("cosine_score_autograd", score.item(), 0.)
    check("cosine_curvature_autograd", curvature, np.square(perpendicular).sum(1).mean() / (mu @ mu))

    # Distinct projections for lineage indicators, affine representations, and centered readouts.
    labels = np.repeat(np.arange(3), [3, 4, 5])
    one_hot = np.eye(3)[labels]
    n = len(labels)
    center = np.eye(n) - np.ones((n, n)) / n
    pc = one_hot @ np.linalg.pinv(one_hot)
    check("lineage_commutation", pc @ center, center @ pc)
    within = (np.eye(n) - pc) @ np.arange(n, dtype=float)
    depth = center @ (np.array([-1., .5, 2.])[labels] + .5 * within)
    q = pc @ depth
    v = depth - q
    total = depth @ depth
    eta = np.linalg.norm(q) / np.sqrt(total)
    check("lineage_orthogonality", q @ v, 0.)
    check("lineage_ANOVA", (q @ q + v @ v) / total, 1.)
    design = np.column_stack([one_hot[:, 1:], within ** 3, np.arange(n) % 3])
    centered_design = center @ design
    ps = centered_design @ np.linalg.pinv(centered_design)
    augmented = np.column_stack([np.ones(n), design])
    ps_plus = augmented @ np.linalg.pinv(augmented)
    check("affine_centered_depth_projection", ps_plus @ depth, ps @ depth)
    check("lineage_inclusion", ps @ q, q)
    check("conditioned_decomposition", np.linalg.norm(ps @ depth) ** 2 / total,
          eta ** 2 + np.linalg.norm(ps @ v) ** 2 / total)
    pure = center @ (one_hot @ np.array([[2., 0., 1.], [0., 1., 1.], [0., 0., 1.]]))
    p_pure = pure @ np.linalg.pinv(pure)
    check("pure_lineage_saturation", np.linalg.norm(p_pure @ depth) ** 2 / total, eta ** 2)
    check("pure_lineage_within_component", p_pure @ v, 0.)
    # For general S+, Cauchy-Schwarz on both pieces of <q,d> gives the weaker bound.
    # S contained in d-perp refutes the stronger bound eta-sqrt(R2) at R2=0.
    reject_depth = np.eye(n) - np.outer(depth, depth) / total
    for name, proj in [("depth_orthogonal", reject_depth), ("mixed", ps_plus), ("pure", p_pure)]:
        fit_ratio = np.linalg.norm(proj @ depth) / np.sqrt(total)
        residual = np.linalg.norm(q - proj @ q) / np.sqrt(total)
        check(f"general_inner_split_{name}",
              (proj @ q) @ (proj @ depth) / total + (q - proj @ q) @ (depth - proj @ depth) / total,
              eta ** 2)
        bound = eta * max(0., eta - fit_ratio) / np.sqrt(1 - fit_ratio ** 2)
        holds(f"general_lineage_bound_{name}", residual >= bound - 1e-14)
    error = np.linalg.norm(q - reject_depth @ q) / np.sqrt(total)
    check("rejected_depth_error", error, eta ** 2)
    holds("counterexample_stronger_bound", error < eta - 1e-6)
    # An affine decision threshold separates both labels perfectly but its span need
    # not reproduce the indicators. Choose depth orthogonal to this scalar readout.
    z_line = np.array([-3., -1., 1., 3.])
    binary = np.sign(z_line)
    d_line = binary - (binary @ z_line) / (z_line @ z_line) * z_line
    check("perfect_classifier_zero_OLS", d_line @ z_line, 0.)
    binary_q = np.array([d_line[binary == c].mean() for c in binary])
    check("perfect_classifier_lineage_share", (binary_q @ binary_q) / (d_line @ d_line), .2)

    # Absorb the original full-precision weight times the calibration mean in the bias.
    h = rng.normal(size=(15, 6)) + np.arange(6) / 3
    w = rng.normal(size=(4, 6))
    b = rng.normal(size=4)
    hmean = h.mean(0)
    y = h @ w.T + b
    arbitrary = rng.normal(size=6)
    check("arbitrary_FFN_shift", (h - arbitrary) @ w.T + (b + w @ arbitrary), y)
    hc, bc = h - hmean, b + w @ hmean
    check("centered_FFN_bias", hc @ w.T + bc, y)
    wq, hq = np.round(8 * w) / 8, np.round(16 * hc) / 16
    weight_error, activation_error = wq - w, hq - hc
    check("static_weight_error_before", (h @ weight_error.T).mean(0), weight_error @ hmean)
    check("static_weight_error_after", (hc @ weight_error.T).mean(0), np.zeros_like(b))
    yq = torch.nn.functional.linear(torch.from_numpy(hq), torch.from_numpy(wq), torch.from_numpy(bc)).numpy()
    check("quantized_affine_decomposition", yq - y,
          hc @ weight_error.T + activation_error @ w.T + activation_error @ weight_error.T)
    check("quantized_mean_residual", (yq - y).mean(0), wq @ activation_error.mean(0))
    peak = 1 + np.outer([-1., 1.], [0., .5, 1., 2.])
    mean2 = peak.mean(0) ** 2
    moment2 = np.square(peak).mean(0)
    check("FFN_ideal_hinge", mean2 * np.maximum(mean2 / moment2 - .5, 0), [.5, .3, 0., 0.])
    stabilizer = 1e-5
    holds("FFN_implemented_threshold", np.array_equal(mean2 / (moment2 + stabilizer) > .5,
                                                      mean2 > peak.var(0) + stabilizer))
    # GELU followed by RMS normalization and a cap imposes no across-cell CV floor.
    pre = torch.tensor([[2., -1.], [2., -1.]], dtype=torch.float64)
    gelu = torch.nn.functional.gelu(pre)
    capped = 4 * torch.tanh(gelu / torch.sqrt((gelu ** 2).mean(1, keepdim=True) + 1e-6) / 4)
    check("bounded_FFN_can_be_constant", capped.std(0, unbiased=False).numpy(), 0.)
    holds("bounded_FFN_nonzero_mean", (capped.mean(0).abs() > 0).all().item())
    return dict(collapse_scales=epsilons, mean_cosine_loss=cosine_losses, constant_share=kappa_values,
                synthetic_lineage_share=eta ** 2, orthogonal_space_relative_error=error,
                separable_two_class_OLS_R2=0., separable_two_class_eta2=float(binary_q @ binary_q / (d_line @ d_line)),
                paired_cosine_curvature=curvature)


def empirical_geometry(donors, round2):
    """Independent checks at manuscript display precision; folds use raw values."""
    fits = donors["matrices"]
    def selected(index, pool):
        return next(v for name, v in fits.items() if name.startswith("r2")
                    and f"_V{index}_" in name and name.endswith("_"+pool))
    v = [[selected(i,p) for p in ("cls","mean")] for i in range(8)]
    for key, digits, ref in [
        ("supremum", 4, [.5762,.5765,.5762,.5764,.5763,.5766,.5763,.5765,.5765,.5762,.5756,.5757,.5765,.5765,.5759,.5759]),
        ("ridge_supremum", 4, [.5654,.5649,.5608,.5639,.5640,.5623,.5644,.5632,.5649,.5624,.1920,.1968,.5609,.5602,.0992,.0861]),
        ("kappa_const", 4, [.4162,.3928,.4060,.3689,.4046,.3687,.3935,.3888,.5463,.3421,.9797,.9811,.9985,.9975,.0571,.0569]),
    ]:
        require("R2.donor_display." + key, [round(f[key],digits) for pair in v for f in pair] == ref)
    for index, mu, sd in [(5,[34.31,34.55],[4.94,4.80]),(6,[40.22,39.36],[1.58,1.97]),(7,[7.18,7.16],[29.20,29.14])]:
        require(f"R2.collapse_diagnostics.V{index}", [round(f["raw_mean_norm"],2) for f in v[index]] == mu
                and [round(f["sd_rms"],2) for f in v[index]] == sd)
    require("T6.scgpt512_display", round(fits["scgpt_297donors_cls512"]["ridge_supremum"],4)==.5654)
    require("T6.canonical_design_decimal", round(donors["design_ceiling"],8)==.57674601)
    ratio = [v[4][p]["ridge_supremum"]/v[7][p]["ridge_supremum"] for p in range(2)]
    j_ratio = [v[4][p]["depth_perp_H"]["ridge_score"]/v[7][p]["depth_perp_H"]["ridge_score"] for p in range(2)]
    exact("T6.R2.fold_relation", j_ratio, np.square(ratio))
    require("T6.R2.V4_V7_folds", [round(f,1) for f in ratio]==[5.7,6.5])
    require("T6.R2.V0_V5_coordinates", [round(v[i][0]["max_coordinate_bias"],3) for i in (0,5)]==[.502,.178])
    require("T6.R2.V4_V5_V7_J", [round(f["depth_perp_H"]["ridge_score"],4) for i in (4,5,7)
            for f in v[i]] == [.9594,.9510,.1108,.1164,.0296,.0223])
    ends = list(round2["variants"].values())
    changes = {}
    for i in (0,4,5,6):
        changes[f"V7_minus_V{i}"] = dict(
            MLM_nats=ends[7]["val_loss_mlm"] - ends[i]["val_loss_mlm"],
            bf16_accuracy_pp=[100*(ends[7][p]["bf16_acc"]-ends[i][p]["bf16_acc"]) for p in ("cls","mean")],
            flip_pp=[ends[7][p]["flip_pct"]-ends[i][p]["flip_pct"] for p in ("cls","mean")])
    return dict(V4_over_V7_B=ratio, V4_over_V7_J=j_ratio, contrasts=changes)


def legacy_identities(rng):
    """Independent finite constructions for the risk, pooling and readout equations."""
    def check(name, observed, expected):
        exact("legacy." + name, observed, expected, tolerance=1e-13)

    def holds(name, condition):
        require("legacy." + name, condition)

    # Conditional outputs: all contexts have positive probability on every token.
    z, shift, candidate = rng.uniform(-.7, .7, size=(3, 8, 5))
    p, ps, pt = (softmax(v, axis=-1) for v in (z, z + candidate, z + shift))
    centered = shift - (p * shift).sum(-1, keepdims=True)
    H_i = np.array([np.diag(row) - np.outer(row, row) for row in p])
    check("Eq1.centering", (p * centered).sum(-1), 0.)
    check("Eq1.Fisher_variance", np.einsum("ij,ijk,ik->i", shift, H_i, shift),
          (p * centered ** 2).sum(-1))
    check("Eq1.gauge_null", H_i @ np.ones(z.shape[1]), 0.)
    check("Eq1.softmax_gauge", softmax(z + shift - 7., axis=-1), pt)
    slopes = np.linspace(.3, .6, len(z))
    check("clamp.native_reparam", z + slopes[:, None] * candidate,
          (z + slopes.mean() * candidate) + (slopes - slopes.mean())[:, None] * candidate)
    holds("clamp.zero_changes_under_reparam", np.linalg.norm(slopes.mean() * candidate) > 1e-3)

    # Gauss-Legendre integration is independent of the endpoint/KL evaluation.
    nodes, weights = np.polynomial.legendre.leggauss(20)
    t, wt = (nodes + 1.) / 2, weights / 2
    path = softmax(z[None] + t[:, None, None] * shift, axis=-1)
    var_path = (path * (shift - (path * shift).sum(-1, keepdims=True)) ** 2).sum(-1)
    kl = (p * (np.log(p) - np.log(pt))).sum(-1)
    check("Eq3.path_KL", kl, (wt * (1 - t)) @ var_path)
    holds("Eq3.range_bound", np.all((kl >= -1e-15) & (kl <= np.ptp(shift, axis=1) ** 2 / 8)))
    gain = np.log(pt / p)
    check("Eq4.same_context_contrast", gain[:, 0] - gain[:, 1], shift[:, 0] - shift[:, 1])

    H = H_i.mean(0)
    rhs = (H_i @ shift[:, :, None]).mean(0).ravel()
    freq = p.mean(0)
    root = np.sqrt(freq)
    system = H / np.outer(root, root) + np.outer(root, root)
    profile = np.linalg.solve(system, rhs / root) / root
    check("Eq6a.normal_equation", H @ profile, rhs)
    check("Eq6a.gauge", freq @ profile, 0.)
    holds("Eq6a.gauge_fixed_positive_definite", np.linalg.eigvalsh(system).min() > 0.)
    # Gradient from the original objective, independently differentiated.
    b = torch.tensor(profile, dtype=torch.float64, requires_grad=True)
    dr = torch.tensor(shift) - b
    pp = torch.tensor(p)
    objective = (pp * (dr - (pp * dr).sum(-1, keepdim=True)) ** 2).sum(-1).mean()
    check("Eq6a.profile_autograd", torch.autograd.grad(objective, b)[0].numpy(), 0.)

    rem = shift - candidate
    cr = rem - (ps * rem).sum(-1, keepdims=True)
    skl = (ps * np.log(ps / pt)).sum(-1)
    gap = gain - np.log(ps / p)
    check("Eq7.candidate_gain", gap, cr - skl[:, None])
    q = softmax(z - .5 * candidate, axis=-1)
    var = (ps * cr ** 2).sum(1)
    chi2 = ((q - ps) ** 2 / ps).sum(1)
    bound = np.sqrt(chi2 * var) + .5 * np.exp(np.ptp(rem, axis=1)) * var
    holds("Eq8.candidate_risk_bound", np.all(abs((q * gap).sum(1)) <= bound + 1e-15))
    rare = 1e-10
    rare_gain = 1 - np.log1p(rare * np.expm1(1.))
    holds("rare_target_large_gain_small_variance", rare * (1 - rare) < 1e-9 and rare_gain > .99999)
    # Out-of-fold target -shift yields weighted residual variance four times the baseline.
    raw_var = (p * centered ** 2).sum(1).mean()
    poor_fit = -shift
    poor_residual = shift - poor_fit
    heldout_var = (p * (poor_residual - (p * poor_residual).sum(1, keepdims=True)) ** 2).sum(1).mean()
    check("Eq17.negative_heldout_Q", 1 - heldout_var / raw_var, -3.)

    a = np.array([.25, .75, 1.5, 1.])
    mu = a.mean()
    def physical_loss(s):
        return np.logaddexp(0., .25 * s ** 2 - .5 * s)
    check("Eq9.physical_endpoints", physical_loss(0.) - physical_loss(a),
          (physical_loss(0.) - physical_loss(mu)) + (physical_loss(mu) - physical_loss(a)))
    # In [0,1.5], |d/ds log(1+exp(s^2/4-s/2))| <= .5.
    holds("Eq9.mean_clamp_bound", np.all(abs(physical_loss(mu) - physical_loss(a)) <= .5 * abs(a - mu)))
    quad = lambda s: z[0] + s * shift[0] + s ** 2 * candidate[0]
    check("Eq10.midpoint_sharp", np.linalg.norm(quad(.5) - (quad(0.) + quad(1.)) / 2),
          np.linalg.norm(2 * candidate[0]) / 8)
    # Integrate the mixed derivative of an actual nonlinear softmax loss.
    uv0, uv1, uv2, interaction = z[:4]
    def loss2(u, v):
        logits = uv0 + u * uv1 + v * uv2 + u * v * interaction
        return logsumexp(logits) - logits[1]
    uu, vv = np.meshgrid(t, t, indexing="ij")
    logits = uv0 + uu[..., None] * uv1 + vv[..., None] * uv2 + (uu * vv)[..., None] * interaction
    du, dv = uv1 + vv[..., None] * interaction, uv2 + uu[..., None] * interaction
    prob = softmax(logits, axis=-1)
    mixed = ((prob * du * dv).sum(-1) - (prob * du).sum(-1) * (prob * dv).sum(-1)
             + prob @ interaction - interaction[1])
    check("Eq11.interaction_integral", loss2(1., 1.) - loss2(1., 0.) - loss2(0., 1.) + loss2(0., 0.),
          wt @ mixed @ wt)
    # A quadratic downstream readout attains the Hessian remainder in Eq. 13.
    c, change = z[0], shift[0] / 5
    check("Eq13.quadratic_remainder", ((c + change) @ (c + change) - c @ c) / 2 - c @ change,
          (change @ change) / 2)

    differences = rng.normal(size=(12, 4, 3))
    residual = differences - differences.mean(0)
    K = np.einsum("isj,itj->st", residual, residual) / len(differences)
    pooled = differences.mean(1)
    v = np.square(pooled - pooled.mean(0)).sum(1).mean()
    signal = np.linalg.norm(pooled.mean(0))
    c_share = signal / np.linalg.norm(pooled, axis=1).mean()
    check("Eq14.positional_covariance", K.mean(), v)
    holds("Eq14.Jensen", signal / np.hypot(signal, np.sqrt(v)) <= c_share + 1e-15 and c_share <= 1. + 1e-15)
    for j, rho in enumerate((-1/3, 0., .5, 1.)):
        target = (1 - rho) * np.eye(4) + rho * np.ones((4, 4))
        eig, directions = np.linalg.eigh(target)
        factors = np.sqrt(4 * np.maximum(0., eig))[:, None] * directions.T
        panel = np.vstack([factors, -factors])
        check(f"Eq15.panel_covariance_{j}", panel.T @ panel / len(panel), target)
        check(f"Eq15.equicorrelation_{j}", panel.mean(1).var(), rho + (1 - rho) / 4)

    # Three output categories with a matched moment and nonzero conditional error.
    baseline = np.array([.25, .5, .25])
    f = np.array([-1., 0., 1.])
    theta = .375
    p_star = softmax(np.log(baseline) + theta * f)
    truth = p_star + .02 * np.array([1., -2., 1.])
    holds("T2.ternary_distribution", truth.min() > 0. and np.linalg.norm(truth - p_star) > .01)
    check("T2.ternary_unit_mass", truth.sum(), 1.)
    check("T2.ternary_stationary", (p_star - truth) @ f, 0.)
    holds("T2.descent_sign_and_positive_curvature", (baseline - truth) @ f < 0. and p_star @ f ** 2 > (p_star @ f) ** 2)
    design = np.column_stack([np.ones(8), np.linspace(-1, 1, 8), np.cos(np.arange(8))])
    A = rng.uniform(-.7, .7, size=(3, 5))
    direction = design @ A
    scalar = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    lp = torch.log_softmax(torch.tensor(z) + scalar * torch.tensor(direction), dim=-1)
    risk = -(torch.tensor(q) * lp).sum(1).mean()
    grad = torch.autograd.grad(risk, scalar, create_graph=True)[0]
    check("Eq18.matrix_direction_score", grad.item(), ((p - q) * direction).sum(1).mean())
    check("Eq18.matrix_direction_curvature", torch.autograd.grad(grad, scalar)[0].item(),
          (p * (direction - (p * direction).sum(1, keepdims=True)) ** 2).sum(1).mean())

    # p>1 distinguishes the two proposed weight normalizations. The direct
    # primal ellipsoid quadratic and full/reduced OLS give independent checks.
    had = np.array([[1., 1.], [1., -1.]])
    basis = np.kron(had, np.kron(had, had)) / np.sqrt(8)
    x = basis[:, 1:5] * np.array([1., 1.5, 2., .5])
    n, p_dim = x.shape
    h = basis[:, 5]
    depth = .25 * h + basis[:, 1] + .5 * basis[:, 6]
    slope = (h @ depth) / (h @ h)
    r = depth - slope * h
    unit = r / np.linalg.norm(r)
    alpha = .1
    kernel = x @ x.T / p_dim
    solved = np.linalg.solve(kernel + alpha * np.eye(n), unit)
    J = unit @ kernel @ solved
    w_star = np.sqrt(n / J) * (x.T @ solved) / p_dim
    w_extra = w_star / np.sqrt(p_dim)
    primal = x.T @ x + p_dim * alpha * np.eye(p_dim)
    check("T6.correct_weights_primal_energy", w_star @ primal @ w_star, n)
    check("T6.extra_root_p_energy_fraction", w_extra @ primal @ w_extra / n, 1 / p_dim)
    y = x @ w_star
    beta0 = np.linalg.lstsq(h[:, None], y, rcond=None)[0][0]
    beta1 = np.linalg.lstsq(np.column_stack([h, depth]), y, rcond=None)[0][0]
    B = np.sqrt(n * J) * abs(slope) / np.linalg.norm(r)
    check("T6.correct_weights_exact_bias", abs(beta0 - beta1), B)
    holds("T6.extra_root_p_suboptimal", abs(slope * (r @ (x @ w_extra)) / (r @ r)) < B)
    check("T6.h_only_zero_projected_r", h * (h @ r) / (h @ h), 0.)
    null_beta = np.linalg.lstsq(np.column_stack([h, depth]), h, rcond=None)[0]
    check("T6.h_only_no_bias", null_beta, [1., 0.])

    # RMS normalization and elementwise tanh can break exact error cancellation.
    input_vec = np.array([2., 1.])
    err = np.array([1., -2.])
    cap = lambda t: np.tanh(t / np.sqrt(np.mean(t ** 2) + 1e-6))
    check("T7.uncapped_cancellation", err @ input_vec, 0.)
    holds("T7.cap_breaks_cancellation", err @ cap(input_vec) < 0.)
    rot = np.kron(had, np.kron(had, np.kron(had, had))) / 4
    block = cap(np.ones(16))
    rotated = rot @ block
    check("T7.rotation_peak_factor", np.max(abs(rotated)), 4 * np.max(abs(block)))
    holds("T7.rotation_exceeds_unrotated_cap", np.max(abs(block)) < 1. < np.max(abs(rotated)))
    # Zero covariance of independent sample-wise directions and activations
    # factorizes the mean, while random directions add a positive variance term.
    gamma = np.array([-1., 1., -1., 1.])
    act = np.array([1., 1., 3., 3.])
    check("T7.random_direction_mean", (gamma * act).mean(), gamma.mean() * act.mean())
    check("T7.random_direction_variance", (gamma * act).var(),
          gamma.mean() ** 2 * act.var() + gamma.var() * np.square(act).mean())
    return dict(ridge_positive_supremum=float(B), wrong_weight_energy_fraction=1 / p_dim,
                rare_target_gain=float(rare_gain), example_heldout_Q=-3.,
                four_endpoint_loss_interaction=float(wt @ mixed @ wt))


def main():
    if not __debug__:
        raise RuntimeError("Run the CPU verifier without -O.")
    sys.dont_write_bytecode = True
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = model_module(INPUT_DIR / "ref_run_anchor_elimination_pilot.py", "round1_model")
    new = model_module(INPUT_DIR / "ref_run_anchor_v6_and_500k_multiseed.py", "round2_model")
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=1):
        legacy = legacy_sources()
        report = dict(seed=SEED, device="cpu", versions=dict(python=platform.python_version(),
                      numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__), pandas=pd.__version__),
                      finite_loss=test_loss(rng, legacy), calibration=calibration(rng), escape=escape(),
                      donors=donor_analysis(new.VARIANTS), cap=cap_and_drift(rng),
                      initialization_synthetic=initialization(old,new), round1=pilot(old,new,legacy["upstream_sha256"]["round1_40k_pilot_metrics_ref.csv"]),
                      archived=archived(legacy), manuscript=manuscript_sources(legacy),
                      theorem8=theorem8(rng), round2=round2_analysis())
        report["empirical_contrasts"] = empirical_geometry(report["donors"], report["round2"])
        legacy_identities(rng)
        report["frozen_source_sha256"] = legacy["upstream_sha256"]
        report["verifier_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    largest = max(ERRORS, key=lambda name: ERRORS[name]["max_abs_error"])
    report.update(exact_checks=ERRORS, conditions=list(CHECKS), exact_check_count=len(ERRORS),
                  condition_count=len(CHECKS), check_count=len(ERRORS)+len(CHECKS),
                  max_exact_error=ERRORS[largest]["max_abs_error"], max_error_check=largest,
                  inputs_sha256=INPUTS)
    # Serialize first. A failed assertion, non-finite number or failed replace
    # cannot publish a partial report or damage a prior successful result.
    output = HERE / "unified_theory_v3_results.json"
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=HERE,
                                         suffix=".v3.tmp", delete=False) as tmp:
            temp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"{report['check_count']} named checks passed ({len(ERRORS)} numerical, {len(CHECKS)} conditions).")
    print(f"Maximum absolute residual {report['max_exact_error']:.17g} at {largest}.")
    print(f"31 donor representations, 80 unique snapshots, 15 manuscript tables / 125 rows. Wrote {output.name}.")


_FROZEN_EXCERPTS = (
    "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"
    "PqHhP9ixat2p1onSjMfESPhMNKspozpp8QLI+lZ3GPy3xeTYpt+Lg+A1RjEzZScyUnRcufjcxr8+M770/MZH75ELn/xEePESUAat"
    "Nj7/0dWP3tz81U82f//h5pvvjx/9LXDaZYau36QT4eMMkol58NkYIqjZ150Gn+2S2Ae46n14gFN//bNOgleoi0moO8ACxslh8IAM"
    "51FwN576eONPr2989NHGL39w7eWPrv38vR2BVmdPrz5PTIJXyEorysdMQBxFp1Cb5lqY69rshOnxG69AN40/e6wL2ZXLf7jy2etQ"
    "SMqc6qp2WXT88ptdTHeHqqRJ8JFJOnPgWzfOa0SWeUTzjFVVtOD67e7pxs/evXLx3JVPfrPx0q/yrfWN1z7ceO2HO6ByG+M6uVy/"
    "dfp71IBQV/smJr9nD7PufStydpr7rhzc1DuxwG5YHD/1E5HsFmcT8MWskM7H2zLvPUIYrOjvdta7vl4nvVPE2jnv35aVnbtyyWa5"
    "CKtOeOeJu4427+RKulrPJyx+9e23Nj95bPPVP18799Tmn/7UM3+7/MoUJ7tPtTHL54+/+O/nHt289Nnmn3+EH2emDn/9yNTnj/94"
    "56PGcF8nGU2Md4/alI29E6Pd80ENFO23umPdlRIFpDEesIwHlOVWM2TNtiMaX6kSKmt9cMdT6iB3BHwc5M6/OMh9asth0zH/w/St"
    "XNwbP/+Dq+ce+y+f7Z6GLn5JJ7t35jB+Kee6t4MYv5RT3e+9q/yvnuk+/uWF8evP7nGi+4Fv/sOXZJ57B+wbT3OXYYxfolnuHeDb"
    "Se7pw0kGkavL+8bn39946Zmrn/7pv3SOewfsG09xT5BfPrcd8v/aMe7dY9xwiLtObPzyjXCfZKF6Gwvtwaz9Z89unzBd/+mT23e0"
    "RP/Zc9t3MS//6VPbd7YbX7qZ7TuZiy/RxPZtZuHLM6/9Onr/SzOv/Toa/ss2sH0XLf4lGtc+Pv/m5p//wtyKKGiGq088vvn625vP"
    "PYGI9e8e2r5FB/8XjmzfRT9/OQa276rHvxTj2nfW9l/iYe076f0v7aj2bVbgyz+o/TrW4cs8qP06BuPLNql9d4Px/89p/7KOYZdK"
    "8A2HsMsM9v+9EexaGbry6XPj538+vvyDaz95ZfMHH8Nid8ewt2nm/5BB7JzDfp0x7KzHXnpBp7BffeIPWilLBbtXNl76PeC99sef"
    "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"
    "bQtgHa+M65xeBaZwGbyIyKLM802o3bqTvXeeOb0Lwb8SG/84dTqB2x3uLbO92Ro7SC10nOvdRWdLdhvJXnSIXER0dkeHFTppzxTX"
    "hdTuGVJhUJ3orTW0IjcnCi/oLO80DspJHVnYtzOQSoE0meYShJoyXBdEt1cQRd51hrc2goZM+rroILNqSc+8ofY77e/MWdS53ekT"
    "ZsMmZ3bvOrJ7skfvlclxS2lmN6LmKxefufruY1uGdjOaPv8nHFN+/+wus7s3Xzq/6+hundydh91pdHHoLuWH2kj7CIcN7//b5Vdl"
    "cjdbIV/9MM8X4+CnqfWp29lngR/7vSufnOdXJjYDaJsiAn2dlqeH1Zl5Mk3oSZ3arR0P2mXG1ttr59kicO3lC9eeeGLjVx9pHxkL"
    "+L/7RKf3xfl8XuaztpXWPIJn/Ol7GZkuSsL2ad0d9O02sjshb6eJ3UkRKPKayumeH1759OVe1cOT2P/aY2+2s/i48vOnfku1tj+2"
    "fxeKv0InYuW5TOzOff7n7PLqjBOSyd09zexs/vTlKxfP9aTP5tXK2Pjx+Pln9UTjXz6R39sdQKS9f3zPx08lDHFud6dbQTmJ4qgH"
    "w7eRr4PJHxYh7Pm0ts7DfOomHlimeEcmfuNn4xffvPr6uTjHe/PSO5zlzYbDN98HsCzuaYum9kc9+cTGhV+zea0dn/ok1sdp3spE"
    "Gz97d/z4r7Y+eQF+2Id4fvzqa72pXUd5t7VGDhh7+5XNpz6WxtpXJic27TTGe5Khdp7lnThql1HeKlcus5VXy7w3tmrShLJJzopo"
    "nmiEAdIeWDljKgrB1c9eGD/9pn6r2TlE2Gmot870VrRyfjfLgE+/eu3n/8KuxbQn5Lw78htL9S3jx8/LaDwO9W5nPv07OPDJxzfe"
    "fzb25HAFh3pnj+PfhUUjQHELyU9h44N5nvfV198dP/H8bqO8Jyd50yC8/QxRGAd7dQZ5d+Vj47lfb37w641zv+tQPQ7x7ohInq7b"
    "JZHYChniLdMI2xHeeYJ3FJ2iMfun9kxTU3dcSs+p11HhMqSPE717yuAz44//vPHUu5sf/ErnOmojEo4+FSd8TwGxUzLieyrKSTpu"
    "FhhO1/vkh5ufPKEGR8ZVvnTt5ReuXHqObaMXz43Pv3fl0h915BlP1sFevv+VB36B4fN07zzcm0rqhRd3GO49KT47TvjO+njrgG8c"
    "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"
    "ul01gdzcR/3TRp3zU3si+oER1LNbvNPAZ5ItY2nLlswMa6p/qlO3ddNSd0S6mP8X7VEr+LJFFtvG2mwXTD1L22X3VvQX7d7ocDRJ"
    "H5vhqH/evenfybw8uMlxRiHrKDLCHTmqgLn9ms1oKSMGR5l3MprJkhoDONmcGCvoB7PSaZx8hxKWN2f6WY9Wu2bGpRnFxF6U3XZ5"
    "7GvkttChTgv168YtTsa5LdQVv7nQ0HRXNM0SJm+Lp7Ayx26YnB1So80W2ul27RvK/uXulHlCe9dsspU7Tox2t7TMVY5WyyjJQHRZ"
    "7gHL1vlThGqCbtqvmKMlHdyOadJVp/2NLSMg/2EwA5lNoZuv72zH59XLuE9Zk0g1x8cW7zmF94tP9yuH4UtCjuDTLWZbbdtG+ncl"
    "zmjIwduatoR1dTvgR5e305x0066lHnI3M9o+kgAu6B4WedLEZukalbI6w8wL27Dmzewk13T3JOVDzpNrFFqqBh1v4rK04HXTNo5z"
    "2lzri9rZtj5t2toxBOW4Wt9Izof1yY7Gpg6L6eixCfckJQybeCjcregeyf2ldie2x4MpGlNPO/TMnOYc9yv8sVqemiNLCmw8mcTd"
    "XFFYx9uh5TdvqBGdWD39ZMdPysdWWM3XDNONpeAfSL/TroT2+fbfaDom/rnyskv8WX5C0djy/RQsTqtv7SzT6kMaqh0AdwRKtVmn"
    "1BYVmwy11eMLPHwscUJrTHfR3FpvB99517+LD44++PL83fXN3fnrl3dnX1+e355+xT8v3cmd5XE+myB4L+4+A5m3+IsFaL3Fqzdn"
    "V1fnly/uvjDQ3Yu7ny8ReovTxe+uX519/eLul/yzeH91cXe7ePTh1YePX9z9j7/+5Nnz3zBe9+bN9Yd69V179bOnz//51stfnl29"
    "PnbD4tXdzeXyPS3jnGtf3N5dvFq8ujy7veU2vvz86Yu77crIYjX6/MUdv7+4+/TiD+evj7/VJxefPdPvnl3yC17QTRwjT/XF3Wro"
    "6eLDdz+S6JUXL+4u3p7fLtzwr/7mONQ/ah1/+nf/8cXd87ub66tvF1+fvfrttzcowMXt+6/vbs5e3V3frNZ1++qvvvjqOAWW47Sc"
    "Mry4028v7j6+0B6+Xtycf3tzfnt7cX2l14+YsjwtZzUSeH05jOtkd+z69p/Pz789s51/dX2l9VwuHl1dt2eweN4SjY9Zy5RkfnF3"
    "j1VZPPNl8b3gtD38utyep0+Xm7N4+rRtyzh45k6nvJq4/J8f2xtDCUzDHX19bAt2g9+/LRtLcW0pdfE9Hd8Xd25mKVwh1TZT3bcr"
    "DsFWUOqw/F37+zPtxNlxg5EurpYbdP6HV+fvyFLuWERIWoN2IzknYUlzmyE/hCuGcWh7EBmMbeW7aQ+qVvCcDP/xLZjPxe85Mnc3"
    "51evd1y46LpR1x103TJ/WRs8HNK01UOxy46hTJdN4eFlr95fXm5e8JPjPLDbIS2+F3lW/Ko/+/3FXz37xfZeB7tkyqndaYhR59uO"
    "ic1KHkbf3pDfpgN4ef312eWinfHb9+/eTWKtP7EdaMd8e0VhWIoiSBDt/tySGJfMXbvaruyqiUMcppUMMepITHf+Y87ffUWtCRl1"
    "Mp20YSVli3wspdGuJEVac3thUgglLh5R+FpOEv+//+nv//Tv/3F68shiOXH5/s1//Ke/nxYy3p+E1+/P9FAu7s77Z2Jtqd7Og6mu"
    "xH74dNhSHSfByagsV/OPf/r3/zA9n0G75hUz3J/fP/37/2taaAhNuwOUX1tqd31teVJlo0OVHbY4PzgWF1b7qF38r01wA2PrL65+"
    "d44ZmmTbx4ey/P5KZuhbqcvVWvSfj3/y5VfoDzeyIK/9qjxafpd2/eIn3MLvr29eT0JEqL3Qy5Mg5aHdfi7T8wq7dCkzd9+fX736"
    "7liyfXb1Srepr3g8affF9x+9u7m+fXeycB8//j66/pme97H7eHF5dvPt+cu765dfn92e63jntPh1Gn+j1VFq+ViW8/ymWavFDxaf"
    "Pf8JZuBEiwRvHdcsgHyxLQsgJfvQBHzBGib7q2uvFN7d+e2dmYOvv2UvTn442dGXfyOLdv6Hu78xXPwf/8iEexnJ9tqf/t3f/RF9"
    "+uHjWQ/B33sI5hdcnb+/wYT94urC6j6SoJ998akWLGP5qc7j4ufPni9+f3H35vr93eL27v3r71jM1+d3ZyuLv/rYDzbe/3VNHy0+"
    "+dlvlh+Mx+0Dz37+/Oe89j9gKXnjp+eXr4+5gIzIwqY2y/fwIyt5/GShjWh/dzpd4cXdJ2fvb6WzzCNgcPnrCx3Xv1jo0Z9z9/c+"
    "xbovIcc6rA7Sf2nSI/VlNmFSxoMe4q+t2e1ogcc8/Mb0pVzXxac//vJHEgJ9zp3G6QF+vFILp/ZIFjfvL3VNPbppr45vrr9+f3tn"
    "j2TdoZDQxyrd66X+V8f+n/5x6ctw6FfK6e+XdsOUelQYtvjwy3/lf0Swy9O+G1br+bEt4lGTlh8dk0h1Hz7WxrT90+n4hsWyWdIR"
    "7zZXtXRziv5utVH/j109etNEbn1RdvqGZmnCalEjl1zfpM/eX95dHL86v7rT1nx9dvfqzeLs5u7iG+kodurq+F652j6tAe9l8Hh6"
    "2FhmyK8uPvkwZlJcXT67YM8ypWG1lrzpdMEFueCak4u1c0u2pCf4bI/Kr2noti0hFcxMXO3Wf136U+Pi163RG0HyITZBquOD5/Xc"
    "ZGRzT+TvXL5/fd5248Fi8uJ7NpzyToF5XlvMf26LKd509Wox/zAp6mxCrXtnLcmn39jHyv1Z0OcCi+LDNXBH6x4j584KQe0WsOBf"
    "3ZxdXB3fnl9Ke0m1fs89Wfzkrz79Usru2Z/+9n8/Wnz21emzX3z2p7/9u1376SOuq+K7+5X+16Y048jKhnvZW7pIzk6l4l42M+a2"
    "mYM5E3FauMccjSd1a+FOOvxRG8mwe+XP3TA8jafPn33xs9PnX3z5ZZhuYVp+V5WGs0mXfvH+68uL2zf6uttXb87fnu8Masy/2vkO"
    "c+PX443pk/cvtA+sn4vmrD16+uqV7vGby4t3t48ffoA/2Xhft/LxpxKhm/NvzuXUvtIy63gyfqRPSBj1X0ycvVZ2vDZsvZa3/5ZM"
    "zfSaPqBzsfxF1y7HX1/cLX5VnpbFl199bt+Zedv5J1KHp3Sf+furuyfSgvaiu798ehLaa9EuX+5fa5en1sZrwxNXpFyLXDx+DU9C"
    "vF/B87fX13dv/gWwBpl295v7XfBPcvv6fL8O/2Rsr4X7ZfgnyV4r8X4XhidxtdxYT+pyGbqlMt2o/izdL+PZs89OLq7uyqPHi1+T"
    "PKgPFpK2FrK6wNpC3HI/1h6HNu5+P9Lyc67k+/1wWpitJNpKPv9UrvLXObaFpKEtxB6dG5/4B8+mXaIsr+vvr1v8k2F9V+yWs59W"
    "jZNGYosXX11fXp69uz0niDkJ00aN4/2Cnv7qXywefet80YqSb8uxzwW3FBW7yNi+rzxJ7blh45di4cKT2D6a/f16xie5fTQmW094"
    "uJ40tA3SehROrtbzq/hUx6at6P67nM9PpisUe9W3rc5hfTG2N6k+ce2649rmpLKU8Vx2rQb0x4NX7p/YLz/9Qs9M0diPrr/5hueW"
    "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"
    "9jC1yTfaz7ueeQ0n4SN9ojbf3sAMbGIhZZoV7/27v/NHnkSuThzfdCRvq63Ou2yrk73W5f9wdyPTefz27Nuri7v3r8+bPN6+u/jt"
    "+doqH7SS8pTdZ7vtgR2Ze1PF3BxZDypRri5PSCUZ9vT93fUSjPS7BwdgE0fx6Ozq9SINpyATiG0QsDTMCFg9lUtxby0NgRHrSdJz"
    "CqtjyoCDu59y1Y1bN33y6O0SovDJL3+4uG3AioY4uEcqPF6t9kH8puc4EV4sxqWMje0xnrJlhG+n0749/+z0p9A/kN/7yBTqwNOM"
    "eTj9HnQXp98z+gc90hN7ivVoQPZQnOzCZGF9aPIWRzfdU2uGfHVuVcN2Fpoe+ubisj3XA/2oZeF9Kl1jZwzwdH7zO30OY/kXS1tu"
    "d3b7ngvJm3p1Tey7DqD73fnN64tXd1z8GUf19xe35yzp6/PbxaOv3oNO+93tyeLHF4poFZydX1EdiouLt2/13uKCa35z9gqkQvvw"
    "M2dxkO0Ljbc/XP2p00vPXMBFb6KeypGe28231EufuWhvl8XdNY55nv5eZ8FU8/lVK8wfNXH4/c2FdAvF3nXTrXtwZdI4rap1hi1u"
    "7sM7fB19A6djeZ8TTun3Z+84JNP6rmQMFnD2LR796X/9D8Z2xaJ+YIMEHv/Qlvq3/4Glsni2ydAqw0Kv8qkx58crVMHEUcjToGqN"
    "8L7Wri3o7l6k5szak//pd+8Ud5/fXtwu3JMF6KXj23fa2AV/df3uuxW4wlb/uRyABd2lrEFuLXvCY/qGv3t1ffn+7VWzb68M63b3"
    "+cOPnv/h3eXZxdXtQjcYJagf/bDzl1r/2+vf6R6r/LYstXtz8Y1E7dOzy9uLby7OXz9pT+J28doesh6UJOJ6ddc6lXYTGzfonyzw"
    "Ys84tu/0rH5/rtOhr/3q+t2xpQktQF3c2mdu2a4V8mJ1l4u21umPTuOp/mC6rYU9tmo1lB+4ExfaD/GkjB89WPvbi6sLqc7Fq/as"
    "wKnKUXvw9Q8XHp4snt7dTUfs9uLqt/riL8+/1UnCnWQlocnn2epTb7QVtwudWp78DyeJY09fI1Sbf9w+vbwPgomkZ7P8lLb/+t3t"
    "wpLp+mNZG5c/kp8sk6pzuWjxoD2iRUAHrd3qN++v7IHei6Qe9nsplteLry/O/hzdEzZAP9bUffFv2iE7u3mrAOCrfynLUIfF3Zub"
    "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"
    "29ggVxtIIOs9f7rUPC3zWROq6am+JNlusKrFixffnltW15ht0BRszmDEOw+YZN7fExbdU6f4oyGW47vr3xpyBp6hHyqk9vaKXUI7"
    "BwvNtY4pxQkJSWPGeH5niNXry+9uz98Cjno13Xn0oF2t+IksZFNPeq3dSXGhcciV7p14k3fK1NVu5QdBCnIp4U+kE06ll372/K9u"
    "Qceen73+7vjW1nL5Xk+t1UmeLG4uvr6+vQb39oiPLv70v/2fllj64f0Ze/D5299f0CVyawIDSORnn/7sK3/6yb/85JkuyC+fhVN9"
    "U+OBeG5qY0EbxMU37c5XTDPj6pGTol898wxMPp1QZjlaxI2HHhsVy2BvBnvqyHmoLQ079J96rb3HvgS4LM7fXUh3XF68fyufKJ26"
    "tHh7fXdxeX5sn2joraPF59dIsTH0cOL8CVBVj/o1gLRk4OJKSwuLt4D20GGvrt9Ih+op/GS6gDZbp4SBT+vHpPzxw6PF8/NXN+c6"
    "ed/xCUWYDz4R+MTDNRv9Vynuwx9K9K7vbmEaanjD9w3ZIqX24/PLu7Om235krDXDh0Z6Mxprjy8wCN2c317A9Na4hThvP8CCxN+Y"
    "DP9E1oiIjnWtP0ukOEBbYFK8NC3LJ3HsjYzv+4/+5zcoWiibF/V3YdE8yR/ZKDH3ISxpnWfmTMDxx2o2RUYwjIAfo4ZPOUzHUtyL"
    "R5/8eKxPT+X1f/Y8PnV6KudrC17J8evzV+axXl68vWDvvv4O1Oa3yCcJpNfHS463xmn1SGu1u//+l0uqgif3NEOSyvbzGCA6KAjz"
    "1xevL25OTKbd+HjJVrMUbF9zc85cE90Hysy7xjiVmraXXOl70e+elKud8UaSJFcP8y6nFQVRT/z5cTaIh5Z0dnl7vfjk0+mP470h"
    "GCzUMXep2kb6dLL8qydS6FfSDKD8F4/+6vlPfMmueGNmu7g6ficxklpcPP3KL27Pf3d+c3FnrTGvrm9eG3od9XzUnmfK+cNp6fpW"
    "BT3r2qWpoymoWLoXl9e3ty8vrt69v7v94MnffPD27Pa38jXO3r+W59NyWSf/+vb6au29O2j0+HQocqaO9PIfXl68Bl57993L85ub"
    "6xu9dRIZnEnR12lLQzg/dunoA/tCOVRXNrVdX/Hrv/lAv8lzkYn+YPn+hfT4Hz54Muh3zs3LV+f6xYZGeQb92axJz4jgow/aWl42"
    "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"
    "ftkYtlQZeYLMSK5g/nuiLNnvDJqeGYkuGUG1uT5XpqMjiWFpGI4KtA4gutOjh6x8wKT42GwB8gPuNhZ0w8rPBSoRXpYd20Aft7YE"
    "liUFeGM0GvUW/vrXv+wbv3z7+f0P+8FfH19+eedr//zl+7fL//v21Zbo//zXp8fXX+4//lR/8PP7L/evf363P7v/efv+5etvn79/"
    "/X79RY8sthdgdIZ5T035Hx9/PuY/P6s5iveyn0H7TMHr8Ls95B46P80jphwPvtvLcol/8MpK+Otf/+XT//7xOz4XF+0h+GyIvdP2"
    "5Mf/935X5ItUnDUGgSz17HmoWFEGKjJ/jU8+z+F3M0+TN5Nl+Pzj4LsjsFoLiyQyljiOftXacDhHBMsCZO185PvP71//+I/N6/6v"
    "T7b/bl++fXn+n7eHL/zzn5vuf/4YhDVsFjozxCjY5tffv3/51Tbjj22kD3ppCUMSZWbp2u5o2Z0iLh1lK8RqtuPvMQx/JmiLhL0C"
    "869Objv8mfiTYSrgmQn52nZ3XpJ6EKgqT3/wL/vrXz79+fu373+8X3/9/O3nq8VuHuDX67d/s7N4/fP+5ftnxYgfq/TJKsb7W31/"
    "3N2dx7n56/Xa3SP2m/2bm3vkW7nbv+3xwdm1TXh17fF+r++9vz8et2JB5+Xb+Z03P8Jf7z3crvBP3yxzav3xeLMtcc+38LgiexHr"
    "zb2Hd0tm3ny73x/R3eKbHfCr8D/XT4uD/cndHtn+8/Jo/c2K1PL2fnu3bOeawJy92U16s416u2FY9/ZI99ubeytv9vz5jdIi3D5N"
    "ttCnJFny68Nu4/54f7z7t9utP271er8V+9/t+g5b/NHzNb7dY7qF653q71ru8U50tC926fP/+vrnH7f3z//j+v16+c8vv9v33n2+"
    "W4x/j7bQSBb5t/v1zYOfaI97Dm+WATxu2R7Scrv49vYItwB1z96B/ZL229n3/vHnb59/Tp9//uV2/fzt+/X/vrvL7xY4P9l+snfm"
    "39v17rErvPvwuLeOIPjtFtP725t9wCdbW3F3nb2Lh52k9HjPaB02vvrrn7/d/efk/u3z719++fr986/v3//4cvtmq/O43L79u/2U"
    "9/cW7rfW3lp/r3ZPXO/3a23uqsvrzYd7qvdHfbe3cHt/1NujQsOxUu7xHu/2k9+0a37789vtjy+/EwY+/3b7/Pjy2/WXy68W3j8h"
    "E+gFYW5PkTd/e7h3y9GvJd/fkCJ8s5/owu12v8O0tILt/kjX9+Tudg25/Pr1//nz5usdWV8P9+v1DoreSsMrbqbOntni6z1fHxBy"
    "HlfbKvf4uJb3a7Q9c3s8UOPI9/zpr7/+P7UvXjY="
)


if __name__ == "__main__":
    main()
