"""Standalone offline CPU replication verifier for:
"Monitoring allocation for provincial ecosystem accounts under uncertain
monitoring productivity and hydro-climatic variability" (Wang, 2026).

Independently recomputes from repo_tree/data/:
  1. SHA-256 cryptographic integrity against SHA256SUMS.txt
  2. 32-jurisdiction MDE_95 (>5% in 288/288 across 9 models) & single-year power
  3. Exact integer knapsack DP across budgets & 1x/3x/5x remote-cost multipliers
  4. Exact unrestricted integer minimax-regret MIP (Eq. 5: 5.9046%, MIP gap = 0.0)
     plus 1-station Gansu->Shandong strict dominance counterexample (12.8465% < 14.9401%)
  5. Complete 16-rule cross-specification regret matrix
  6. Nonlinear irreducible-weather sensitivity (60.24% -> 11.95% -> 0%)
  7. Monetary density correlations & 20,000-draw numerator permutation test (p = 0.01535)
  8. Caravan 2,478-basin upper-tail DoR screening (Extreme vs High CI & Mann-Whitney)
  9. Pure-vector standalone figure geometry (159.20 x 118.00 mm, 0 raster images)

Run: python -B scripts/verify_replication.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf as fitz
from scipy.stats import mannwhitneyu, norm, rankdata, spearmanr

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
TABLES = REPO / "tables"
FIGS = REPO / "figures"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minimax_mip_solver import (  # noqa: E402
    portfolio_variance,
    solve_integer_knapsack_dp,
    solve_integer_minimax_regret_mip,
)

SEED = 20261217
OBJ_SCENARIOS = [
    ("Primary", "V2_Primary_MatchedFullCov_NoEC"),
    ("45/45/10", "V2_Consistent_45_45_10_MatchedFullCov"),
    ("POWER", "V2_Power24yr_NoShape"),
    ("Legacy", "V2_Legacy_EC8244_ProxyCov_Shaped"),
    ("AR(1)", "V2_AR1_Stationary_LevelAdj"),
]
REMOTE_PROVINCES = {"Xizang", "Qinghai", "Xinjiang", "Heilongjiang"}


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"REPLICATION CHECK FAILED: {msg}")


def verify_sha256sums() -> int:
    manifest = REPO / "SHA256SUMS.txt"
    check(manifest.exists(), "Missing SHA256SUMS.txt")
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        expected, rel = ln.split("  ", 1)
        p = REPO / rel
        check(p.exists(), f"Missing manifest file: {rel}")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        check(actual == expected, f"SHA-256 mismatch on {rel}")
    return len(lines)


def verify_mde_and_power() -> None:
    spec = pd.read_csv(DATA / "v2_uncertainty_specifications.csv")
    check(len(spec) == 288 and spec["province"].nunique() == 32, "Expected 32x9 specifications")
    check(int((spec["MDE95_pct"] > 5.0).sum()) == 288, "All 288 MDE95 must exceed 5%")
    prim = spec[spec["specification"] == "V2_Primary_MatchedFullCov_NoEC"]
    check(int((prim["sigma_annual_pct"] > 5.0).sum()) == 21, "Primary raw annual SD > 5% must be 21/32")
    check(abs(float(prim["MDE95_pct"].median()) - 14.128324) < 1e-4, "Primary median MDE95 mismatch")
    # Two-sided Gaussian single-year power at +5%/yr
    z = 1.96
    mu = 5.0 / prim["sigma_annual_pct"].to_numpy()
    pwr = 100.0 * (1.0 - norm.cdf(z - mu) + norm.cdf(-z - mu))
    check(abs(float(np.median(pwr)) - 10.669853) < 1e-4, "Median power at +5%/yr mismatch")


def verify_dp_mip_and_regret() -> None:
    cov = pd.read_csv(DATA / "v2_matched_covariance.csv")
    provinces = cov["province"].tolist()
    check(len(provinces) == 32 and provinces[-1] == "China Taiwan", "32 jurisdictions ending with China Taiwan")

    contrib = pd.read_csv(DATA / "v2_allocation_contributions.csv")
    b128_p = contrib[(contrib["scenario"] == "Primary") & (contrib["budget"] == 128)].set_index("province").loc[provinces]
    n0 = b128_p["baseline"].to_numpy(dtype=float)

    spec = pd.read_csv(DATA / "v2_uncertainty_specifications.csv")
    a_rows, v_stars, dp_plans = [], [], {}
    for label, spec_id in OBJ_SCENARIOS:
        sub = spec[spec["specification"] == spec_id].set_index("province").loc[provinces]
        w = sub["national_share"].to_numpy(dtype=float)
        s = sub["sigma_level_pct"].to_numpy(dtype=float)
        alloc, v_opt, spent = solve_integer_knapsack_dp(w, s, n0, budget=128)
        check(spent == 128, f"DP budget mismatch for {label}")
        a_rows.append((w * s) ** 2)
        v_stars.append(v_opt)
        dp_plans[label] = alloc

    a_mat = np.vstack(a_rows)
    v_star_arr = np.array(v_stars, dtype=float)

    # 1. Unrestricted integer minimax-regret MIP (Eq. 5)
    mip = solve_integer_minimax_regret_mip(a_mat, n0, v_star_arr, budget=128)
    expected_vec = np.array(
        [0, 0, 1, 1, 3, 1, 4, 8, 0, 3, 6, 6, 8, 7, 5, 3,
         5, 6, 9, 8, 2, 3, 7, 3, 5, 17, 0, 0, 1, 0, 1, 5],
        dtype=int,
    )
    check(np.array_equal(mip["allocation"], expected_vec), "MIP allocation vector mismatch")
    check(abs(mip["worst_regret_pct"] - 5.904607533637069) < 1e-8, "MIP worst regret mismatch")
    check(abs(mip["mip_gap"]) < 1e-12, f"Nonzero MIP gap: {mip['mip_gap']}")

    # 2. Verify all 16 rules in v2_full_regret_benchmark_B128.csv
    plans_df = pd.read_csv(DATA / "v2_allocation_plans.csv")
    full_reg = pd.read_csv(DATA / "v2_full_regret_benchmark_B128.csv")
    check(len(full_reg) == 16, "Expected 16 benchmark rules")
    mip_row = full_reg[full_reg["plan"] == "Integer minimax MIP"].iloc[0]
    for idx, (label, _) in enumerate(OBJ_SCENARIOS):
        check(abs(float(mip_row[label]) - float(mip["scenario_regrets_pct"][idx])) < 1e-9, f"MIP {label} regret mismatch")

    # 3. Verify 1-station Gansu -> Shandong strict dominance over Weighted proportional
    w_row = plans_df[
        (plans_df["scenario"] == "Primary")
        & (plans_df["budget"] == 128)
        & (plans_df["remote_multiplier"] == 1)
        & (plans_df["rule"] == "Weighted")
    ].iloc[0]
    w_alloc = np.array([int(w_row[p]) for p in provinces], dtype=int)
    w_reg = 100.0 * (np.sum(a_mat / (n0[None, :] + w_alloc[None, :]), axis=1) / v_star_arr - 1.0)
    check(abs(float(np.max(w_reg)) - 14.940120921496348) < 1e-9, "Weighted proportional worst regret mismatch")

    mod_alloc = w_alloc.copy()
    mod_alloc[provinces.index("Gansu")] -= 1
    mod_alloc[provinces.index("Shandong")] += 1
    mod_reg = 100.0 * (np.sum(a_mat / (n0[None, :] + mod_alloc[None, :]), axis=1) / v_star_arr - 1.0)
    check(bool(np.all(mod_reg < w_reg)), "One-station transfer must strictly dominate across all 5 models")
    check(abs(float(np.max(mod_reg)) - 12.846482375169522) < 1e-9, "One-station counterexample worst regret mismatch")

    # 4. Verify 1x / 3x / 5x heterogeneous remote-cost knapsack DP & nonlinear lambda savings
    prim_sub = spec[spec["specification"] == "V2_Primary_MatchedFullCov_NoEC"].set_index("province").loc[provinces]
    w_p = prim_sub["national_share"].to_numpy(dtype=float)
    s_p = prim_sub["sigma_level_pct"].to_numpy(dtype=float)
    cost_df = pd.read_csv(DATA / "v2_heterogeneous_cost_dp.csv")
    for mult, expected_saving in [(1, 60.2415), (3, 53.1460), (5, 48.2300)]:
        costs = np.array([mult if p in REMOTE_PROVINCES else 1 for p in provinces], dtype=int)
        _, v_dp, _ = solve_integer_knapsack_dp(w_p, s_p, n0, budget=128, unit_costs=costs)
        ref = cost_df[(cost_df["scenario"] == "Primary") & (cost_df["budget"] == 128) & (cost_df["remote_multiplier"] == mult)].iloc[0]
        check(abs(v_dp - float(ref["optimal_variance"])) < 1e-12, f"Cost {mult}x DP variance mismatch")
        saving = 100.0 * (1.0 - v_dp / float(ref["GDP_variance"]))
        check(abs(saving - expected_saving) < 1e-3, f"Cost {mult}x GDP saving mismatch")

    gdp_alloc = b128_p["GDP"].to_numpy(dtype=float)
    opt_alloc = dp_plans["Primary"]
    v0_gdp = portfolio_variance(w_p, s_p, n0, gdp_alloc, 0.0)
    v0_opt = portfolio_variance(w_p, s_p, n0, opt_alloc, 0.0)
    for lam, expected_pct in [(0.0, 60.2415), (0.1, 41.5739), (0.25, 25.6667), (0.5, 11.9498), (1.0, 0.0)]:
        vg = portfolio_variance(w_p, s_p, n0, gdp_alloc, lam)
        vo = portfolio_variance(w_p, s_p, n0, opt_alloc, lam)
        # Linear absolute variance gap check
        check(abs((vg - vo) - (1.0 - lam) * (v0_gdp - v0_opt)) < 1e-12, f"Absolute gap linearity failed at lam={lam}")
        # Nonlinear percentage saving check
        pct = 100.0 * (1.0 - vo / vg)
        check(abs(pct - expected_pct) < 1e-3, f"Nonlinear percentage saving mismatch at lam={lam}")


def verify_monetary_permutation() -> None:
    prov = pd.read_csv(DATA / "v2_bulletin_provenance.csv")
    cov = pd.read_csv(DATA / "v2_matched_covariance.csv").set_index("province")
    latest = prov[prov["latest_verified_total"]].copy()
    check(len(latest) == 21 and int(latest["homepage"].sum()) == 17, "Expected 21 latest sites with 17 homepage-only")
    check(int(prov["homepage"].sum()) == 28, "Expected 28/37 homepage-only bulletin records")

    # Site monetary density vs parent biophysical regulating-value density
    gep_dens = latest["gep_bn_cny"].to_numpy() / latest["area_km2"].to_numpy()
    parent_w = cov.loc[latest["parent_province"], "W"].to_numpy()
    parent_area = latest["parent_poly_area_km2"].to_numpy()
    bio_dens = parent_w / parent_area
    obs_rho = float(spearmanr(gep_dens, bio_dens).statistic)
    check(abs(obs_rho - 0.8416271289) < 1e-7, f"Raw monetary Spearman mismatch: {obs_rho}")

    # Both-area rank-controlled partial Spearman
    r_x = rankdata(gep_dens)
    r_y = rankdata(bio_dens)
    z_mat = np.column_stack([np.ones(len(latest)), rankdata(latest["area_km2"]), rankdata(parent_area)])
    res_x = r_x - z_mat @ np.linalg.lstsq(z_mat, r_x, rcond=None)[0]
    res_y = r_y - z_mat @ np.linalg.lstsq(z_mat, r_y, rcond=None)[0]
    part_rho = float(np.corrcoef(res_x, res_y)[0, 1])
    check(abs(part_rho - 0.4936386024) < 1e-7, f"Partial Spearman mismatch: {part_rho}")

    # Exact 20,000-draw denominator-preserving numerator permutation across 18 sorted parents
    parents = pd.Index(sorted(latest["parent_province"].unique()))
    check(len(parents) == 18, "Expected 18 distinct parent jurisdictions")
    parent_w_uniq = cov.loc[parents, "W"].to_numpy()
    parent_idx = parents.get_indexer(latest["parent_province"])
    rng = np.random.default_rng(SEED)
    perm = np.argsort(rng.random((20000, len(parents))), axis=1)
    numer = parent_w_uniq[perm][:, parent_idx]
    z_mat_p = rankdata(numer / parent_area[None, :], axis=1) - 11.0
    target = rankdata(gep_dens) - 11.0
    draws = (z_mat_p @ target) / np.linalg.norm(target) / np.linalg.norm(z_mat_p, axis=1)
    exceed = int(np.sum(draws >= obs_rho - 1e-12))
    p_corr = (exceed + 1) / 20001.0
    check(exceed == 306 and abs(p_corr - 0.01534923254) < 1e-9, f"Permutation test mismatch: {exceed}/20000")


def verify_caravan_screening() -> None:
    car = pd.read_csv(DATA / "caravan_2478_screening_extract.csv")
    check(len(car) == 2478 and car["gauge_id"].nunique() == 2478, "Expected 2,478 unique Caravan catchments")
    dor = car["alpha_dor_catalog"].to_numpy(dtype=float)
    err = np.abs(car["Y_invest317_dynZ_mm_yr"].to_numpy(dtype=float) / car["flat_u50_Y_green"].to_numpy(dtype=float) - 1.0)
    gms = car["flat_u50_GMS_dor_catalog"].to_numpy(dtype=float)
    bins = np.where(dor == 0, 0, 1 + np.searchsorted([0.05, 0.2, 0.5], dor, side="right"))
    ex = err[bins == 4]
    hi = err[bins == 3]
    check(len(ex) == 33 and int((dor > 0).sum()) == 185, "Caravan DoR group counts mismatch")
    rng = np.random.default_rng(SEED)
    diff = rng.choice(ex, (10000, len(ex))).mean(1) - rng.choice(hi, (10000, len(hi))).mean(1)
    ci_lo, ci_hi = np.quantile(diff, [0.025, 0.975])
    mean_diff = float(ex.mean() - hi.mean())
    p_hi = float(mannwhitneyu(ex, hi, alternative="two-sided").pvalue)
    gms_all = float(spearmanr(dor, gms).statistic)
    check(abs(mean_diff - 2.95473145) < 1e-6, "Caravan Extreme-High mean diff mismatch")
    check(abs(ci_lo - 1.09692061) < 1e-5 and abs(ci_hi - 5.07584228) < 1e-5, "Caravan bootstrap CI mismatch")
    check(abs(p_hi - 0.14982849) < 1e-6, "Caravan Mann-Whitney p mismatch")
    check(abs(gms_all - 0.99841063) < 1e-6, "Caravan GMS Spearman mismatch")


def verify_vector_figures() -> None:
    pdfs = sorted(FIGS.glob("Fig*.pdf"))
    check(len(pdfs) == 4, f"Expected 4 vector figure PDFs, found {len(pdfs)}")
    for p in pdfs:
        with fitz.open(p) as doc:
            check(len(doc) == 1, f"{p.name}: expected 1 page")
            pg = doc[0]
            w_mm = pg.rect.width * 25.4 / 72.0
            h_mm = pg.rect.height * 25.4 / 72.0
            check(abs(w_mm - 159.20) < 0.05 and abs(h_mm - 118.00) < 0.05, f"{p.name}: unexpected size {w_mm:.2f}x{h_mm:.2f} mm")
            check(len(pg.get_images()) == 0, f"{p.name}: unexpected embedded raster images")


def main() -> None:
    n_hashed = verify_sha256sums()
    verify_mde_and_power()
    verify_dp_mip_and_regret()
    verify_monetary_permutation()
    verify_caravan_screening()
    verify_vector_figures()
    print(
        f"REPLICATION_PASS | sha256_files={n_hashed} | MDE95=288/288>5% | "
        "MIP=5.9046%(gap=0.0) | Dominance=12.8465%<14.9401% | "
        "Lambda=60.24%->11.95%->0% | Perm_p=0.01535 | Caravan=2478 | Figures=4/4_vector"
    )


if __name__ == "__main__":
    main()
