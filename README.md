# Monitoring allocation for provincial ecosystem accounts under uncertain monitoring productivity and hydro-climatic variability

**Author:** Chenchen Wang (ORCID: [0009-0005-4884-3861](https://orcid.org/0009-0005-4884-3861))  
**Release:** `v1.0.0` (Standalone CPU-Only Replication Archive)  
**License:** MIT (code & derived summaries); upstream open datasets retain their respective CC-BY-4.0 / public-domain licenses.

![Productivity, heterogeneous cost, and cross-specification minimax regret robustness](figures/Fig3_Productivity_Cost_and_Regret_Robustness.png)

## Overview

Once subnational Gross Ecosystem Product (GEP) accounts inform ecological fiscal transfers—as prioritized under China's November 4, 2026 joint notice on *Specifications for Gross Ecosystem Product (GEP) Accounting* (NDRC et al., 2026, Document No. `[2026] 1487`) alongside UN SEEA-EA—statistical agencies must allocate scarce monitoring budgets across jurisdictions facing substantial hydro-climatic variability and unresolved monitoring productivity.

This repository provides the standalone CPU-only replication data, exact integer knapsack dynamic programming and unrestricted integer minimax-regret MIP solvers, publication tables, pure-vector figures (`159.20 × 118.00 mm`), and SHA-256 verification suite for **32 Chinese provincial-level jurisdictions** (31 Mainland provinces plus **China Taiwan**; Hong Kong and Macao SARs excluded to match the hydrological and forest inventory panel).

### Certified Headline Results (Conditional Design-Variance Framework)

| Dimension | Certified Quantitative Result |
|---|---|
| **Three-tier regret hierarchy (`B = 128`, 5 rival models)** | Single-model DP optima: **`18.23%–36.35%`** worst-case regret; best prespecified comparator (`W_k · σ_level,k`): **`14.94%`** (`94.65%` relative variance efficiency; strictly dominated by a 1-station Gansu → Shandong transfer at `12.85%`); exact unrestricted **integer minimax-regret MIP** (`Eq. 5`, `MIP gap = 0.0`): **`5.90%`** (`5.9046%`) |
| **Conditional variance savings & heterogeneous costs (`B = 128`)** | Integer DP vs hypothetical GDP-proportional siting: **`60.24%`** (`1×` equal costs, `λ = 0%`), **`53.15%`** (`3×` remote costs), **`48.23%`** (`5×` remote costs in Xizang, Qinghai, Xinjiang, Heilongjiang; `259` certificate rows across `192` distinct DP instances) |
| **Nonlinear irreducibility (`λ`) response** | Absolute inter-rule variance gaps scale linearly with `1 − λ`, while GDP-relative percentage savings decline nonlinearly from **`60.24%`** (`λ = 0%`) → **`41.57%`** (`10%`) → **`25.67%`** (`25%`) → **`11.95%`** (`50%`) → **`0%`** (`100%`) |
| **Matched covariance & interprovincial synchrony** | Overlapping-year matching (`15` Mainland annual changes `2001–2016`; `9` China Taiwan changes `2015–2024`) flips runoff–vegetation correlation positive in **`22/32`** jurisdictions (vs `0/32` rain–shortwave proxy); interprovincial synchrony raises Mainland composite SD by **`2.459×`** (`5.189%` vs `2.110%`) |
| **Single-year detection thresholds & power** | **`32/32`** jurisdictions exceed `+5%/yr` two-sided `1.96`-SD thresholds (`MDE_95`) across all **`9/9`** models (**`288/288`**; primary median **`14.13%`**, median Gaussian power at `+5%/yr` = **`10.67%`**) |
| **Descriptive monetary cross-check & upper-tail reservoir screen** | Compiled monetary GEP density vs biophysical regulating-value density across `21` latest total-GEP sites: **`ρ = 0.842`** (both-area partial `0.494`, 20,000-draw numerator permutation **`p = 0.01535`**); partial GeoDAR (`924/5,284` dams, `674.07 km³`) + Caravan `2,478`-basin screening nominates **11 Extreme-DoR jurisdictions** for local reservoir carryover audits |

> **Scope note:** All monitoring allocation findings are conditional design-variance analyses under an assumed inverse-count variance law and stipulated cost/prior scenarios; neither monitoring productivity nor deployment costs are empirically estimated. An auxiliary non-China global 30-tile leave-one-tile-out (LOJO) interval diagnostic is archived strictly in Supplementary Information (`data/v2_tableS4_lojo_with_clipped.csv`).

---

## One-Command Standalone Verification (CPU Only, `<10 s`)

```bash
pip install -r requirements.txt
python -B scripts/verify_replication.py
```

`verify_replication.py` independently verifies:
1. Byte-level SHA-256 integrity of every archive file against `SHA256SUMS.txt`;
2. `288/288` single-year `MDE_95 > 5%` exceedance and `10.67%` median single-year power;
3. Exact integer knapsack DP (`1×/3×/5×` costs) and exact unrestricted integer minimax-regret MIP (`5.90460753%`, `MIP gap = 0.0`, 32-jurisdiction allocation sum `128`) plus the 1-station Gansu → Shandong strict dominance counterexample (`12.8465% < 14.9401%`);
4. Linear absolute variance gap vs nonlinear GDP-relative percentage savings across `λ ∈ [0, 1]`;
5. Exact 20,000-draw numerator permutation test (`306/20,000` exceedances, `p = 0.01535`);
6. Caravan `2,478`-basin upper-tail screening directly from `data/caravan_2478_screening_extract.csv` (Extreme vs High mean difference `+2.955`, 95% CI `[+1.097, +5.076]`, Mann–Whitney `p = 0.1498`, `GMS` Spearman `0.9984`);
7. Pure-vector geometry (`159.20 × 118.00 mm`, `0` embedded raster bitmaps) across all four figures.

---

## Repository Structure

```text
.
├── LICENSE                          # MIT License
├── CITATION.cff                     # Citation metadata (ORCID 0009-0005-4884-3861)
├── .zenodo.json                     # Zenodo deposit metadata
├── requirements.txt                 # Minimal CPU-only Python dependencies
├── SHA256SUMS.txt                   # Cryptographic checksums for all archive files
├── scripts/
│   ├── minimax_mip_solver.py        # Reusable exact integer knapsack DP & minimax MIP solver
│   └── verify_replication.py        # End-to-end standalone verification script
├── data/                            # Open-license derived empirical CSVs/JSONs + Caravan 7-col extract
├── tables/                          # All 10 publication tables (Table 1-4, Table S1-S6)
└── figures/                         # Four pure-vector PDF & 600-dpi PNG figures (Fig. 1-4)
```

## Data Provenance & Redistribution Boundaries

Consistent with Supplementary Note S2 of the manuscript:
- **Open-license raw sources** (CC-BY-4.0 / public domain): Mainland surface runoff (Huang et al., 2023, `10.5281/zenodo.7849026`), Blue Water Resources (Liu, 2022, `10.5281/zenodo.6973846`), GeoDAR v1.1 (Wang et al., 2022, `10.5281/zenodo.6163413`), Chinese EC towers (Huang and Shi, 2026, `10.5281/zenodo.21635729`), Caravan catchments (Kratzert et al., 2023, `10.1038/s41597-023-01975-w`), and NASA POWER monthly API (`power.larc.nasa.gov`).
- **Derived Caravan screening extract**: Because downloading raw Caravan alone does not regenerate annual dynamic-Z water-yield model outputs, `data/caravan_2478_screening_extract.csv` provides the exact 7-column derived extract (from CC-BY-4.0 inputs) required to recompute Table S3 and all Caravan screening tests.
- **Excluded third-party materials**: Third-party web-service administrative boundary polygons (`china_100000_full.json`) and commercial news-portal bulletin texts are omitted from redistribution; all `28/37` homepage-only bulletin records (`17/21` latest total-GEP sites) are explicitly flagged (`homepage = True`) in `data/v2_bulletin_provenance.csv`.

---

## 中文简介

本项目为论文《不确定监测效能与水文气候波动下的省域生态产品总值（GEP）监测配置》的独立纯 CPU 复现仓库（覆盖中国 32 个省级行政区，含 31 省区市与 **China Taiwan**）。仓库内置精确整数背包动态规划与无约束整数极小化极大遗憾混合整数规划求解器（`MIP gap = 0`，最坏遗憾压降至 `5.90%`）、全部开源派生分析数据表（含 Caravan 2,478 流域七列派生筛查表）、10 张出版级数据表、4 幅纯矢量出版插图及一键自校验脚本 `python -B scripts/verify_replication.py`。
