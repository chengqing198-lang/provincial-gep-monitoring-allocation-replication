"""Exact integer knapsack DP and unrestricted integer minimax-regret MIP solvers
for provincial ecosystem accounting monitoring allocation.

Implements Eqs. (3)-(5) and Supplementary Note S1.2 of:
"Monitoring allocation for provincial ecosystem accounts under uncertain
monitoring productivity and hydro-climatic variability" (Wang, 2026).

Pure CPU, zero external network dependencies.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def portfolio_variance(
    weights: np.ndarray,
    level_sd: np.ndarray,
    baseline: np.ndarray,
    additions: np.ndarray,
    irreducible_fraction: float = 0.0,
) -> float:
    """Evaluate conditional national design variance V_lambda(m) under Eq. (3)."""
    w = np.asarray(weights, dtype=float)
    s = np.asarray(level_sd, dtype=float)
    n0 = np.asarray(baseline, dtype=float)
    m = np.asarray(additions, dtype=float)
    base_var = (w * s) ** 2
    return float(
        np.sum(
            base_var
            * (irreducible_fraction + (1.0 - irreducible_fraction) / (n0 + m))
        )
    )


def solve_integer_knapsack_dp(
    weights: np.ndarray,
    level_sd: np.ndarray,
    baseline: np.ndarray,
    budget: int,
    unit_costs: np.ndarray | None = None,
    irreducible_fraction: float = 0.0,
) -> tuple[np.ndarray, float, int]:
    """Solve exact integer knapsack dynamic program (Eq. S2) under unit_costs."""
    w = np.asarray(weights, dtype=float)
    s = np.asarray(level_sd, dtype=float)
    n0 = np.asarray(baseline, dtype=float)
    k_n = len(w)
    costs = np.ones(k_n, dtype=int) if unit_costs is None else np.asarray(unit_costs, dtype=int)
    base_var = (w * s) ** 2
    lam = float(irreducible_fraction)

    # DP table: J[k, b] = minimum variance over first k jurisdictions using budget <= b
    dp = np.full((k_n + 1, budget + 1), np.inf, dtype=float)
    choice = np.zeros((k_n, budget + 1), dtype=int)
    dp[0, :] = 0.0

    for k in range(k_n):
        c = int(costs[k])
        max_m = budget // c
        ms = np.arange(max_m + 1)
        term = base_var[k] * (lam + (1.0 - lam) / (n0[k] + ms))
        for b in range(budget + 1):
            lim = b // c
            cand = dp[k, b - c * ms[: lim + 1]] + term[: lim + 1]
            best = int(np.argmin(cand))
            dp[k + 1, b] = cand[best]
            choice[k, b] = best

    best_b = int(np.argmin(dp[k_n]))
    alloc = np.zeros(k_n, dtype=int)
    rem = best_b
    for k in range(k_n - 1, -1, -1):
        m_k = int(choice[k, rem])
        alloc[k] = m_k
        rem -= int(costs[k]) * m_k

    val = portfolio_variance(w, s, n0, alloc, lam)
    return alloc, val, int(np.dot(costs, alloc))


def solve_integer_minimax_regret_mip(
    a_matrix: np.ndarray,
    baseline: np.ndarray,
    v_star: np.ndarray,
    budget: int,
) -> dict:
    """Solve exact unrestricted integer minimax-regret MIP (Eq. 5).

    Parameters
    ----------
    a_matrix : (S, K) float array
        Scenario-specific coefficients a_{s,k} = W_{s,k}^2 * sigma_{level,s,k}^2.
    baseline : (K,) float array
        Baseline monitoring counts n_{0,k}.
    v_star : (S,) float array
        Single-scenario integer DP optimal variances V_s^*.
    budget : int
        Total integer station additions B.

    Returns
    -------
    dict with keys: allocation (K,), worst_regret_pct, scenario_regrets_pct,
    mip_gap, dual_bound, status.
    """
    a = np.asarray(a_matrix, dtype=float)
    n0 = np.asarray(baseline, dtype=float)
    vs = np.asarray(v_star, dtype=float)
    n_scen, n_juris = a.shape

    # Binary step variables x_{k,j} in {0,1}, j=1..B, plus epigraph variable t >= 0.
    # Marginal reciprocal decrease d_{k,j} = 1/(n0_k + j - 1) - 1/(n0_k + j) > 0
    # is strictly decreasing in j, guaranteeing prefix ordering x_{k,j} <= x_{k,j-1}.
    steps = np.arange(1, budget + 1, dtype=float)
    d = 1.0 / (n0[:, None] + steps[None, :] - 1.0) - 1.0 / (n0[:, None] + steps[None, :])
    v0 = np.sum(a / n0[None, :], axis=1)

    n_bin = n_juris * budget
    n_vars = n_bin + 1  # last variable is t (worst-case regret in %)
    c = np.zeros(n_vars, dtype=float)
    c[-1] = 1.0

    integrality = np.ones(n_vars, dtype=int)
    integrality[-1] = 0
    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    ub[-1] = np.inf

    rows, cols, vals = [], [], []
    lhs, rhs = [], []
    row_idx = 0

    # Budget constraint: sum_{k,j} x_{k,j} == budget
    rows.extend([row_idx] * n_bin)
    cols.extend(range(n_bin))
    vals.extend([1.0] * n_bin)
    lhs.append(float(budget))
    rhs.append(float(budget))
    row_idx += 1

    # Scenario epigraph constraints:
    # 100 * ( (v0_s - sum_{k,j} a_{s,k} d_{k,j} x_{k,j}) / V_s^* - 1 ) <= t
    # => -sum_{k,j} (100 * a_{s,k} * d_{k,j} / V_s^*) x_{k,j} - t <= -100*(v0_s / V_s^* - 1)
    for s_idx in range(n_scen):
        coeff = -(100.0 / vs[s_idx]) * (a[s_idx, :, None] * d).ravel()
        rows.extend([row_idx] * n_bin)
        cols.extend(range(n_bin))
        vals.extend(coeff.tolist())
        rows.append(row_idx)
        cols.append(n_bin)
        vals.append(-1.0)
        lhs.append(-np.inf)
        rhs.append(-100.0 * (v0[s_idx] / vs[s_idx] - 1.0))
        row_idx += 1

    mat = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(mat, lhs, rhs),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"Minimax MIP did not converge: {res.message}")

    x = np.rint(res.x[:n_bin]).astype(int).reshape(n_juris, budget)
    if np.any(x[:, 1:] > x[:, :-1]):
        raise ValueError("Prefix-order violation detected in MIP solution")
    alloc = x.sum(axis=1)
    if int(alloc.sum()) != budget:
        raise ValueError(f"Budget violation: {alloc.sum()} != {budget}")

    scen_var = np.sum(a / (n0[None, :] + alloc[None, :]), axis=1)
    scen_reg = 100.0 * (scen_var / vs - 1.0)
    worst = float(np.max(scen_reg))
    return dict(
        allocation=alloc,
        worst_regret_pct=worst,
        scenario_regrets_pct=scen_reg,
        mip_gap=float(getattr(res, "mip_gap", 0.0)),
        dual_bound=float(getattr(res, "mip_dual_bound", res.fun)),
        status=int(res.status),
    )
