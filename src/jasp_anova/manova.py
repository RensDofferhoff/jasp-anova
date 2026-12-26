"""Classical MANOVA powered by `jasp-sdk` + NumPy/SciPy/Polars."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    TermSpec,
    build_design_matrix,
    build_display_map,
    clean_slug,
    coerce_model_terms,
    coerce_str_list,
    default_model_terms,
    make_footnotes,
    orth_basis,
    sanitize_row,
    term_display_str,
    vovk_sellke_mpr,
)


class ManovaOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dependent: list[str] = jasp.Vars()
    fixedFactors: list[str] = jasp.Vars(min_levels=2)
    randomFactors: list[str] = jasp.Vars(min_levels=2)
    components: list[Any] = Field(default_factory=list)
    modelTerms: list[TermSpec] = Field(default_factory=list)
    includeIntercept: bool = True

    testPillai: bool = True
    testWilks: bool = False
    testHotellingLawley: bool = False
    testRoy: bool = False

    anovaTables: bool = False
    vovkSellke: bool = False
    boxMTest: bool = False
    shapiroTest: bool = False

    # Invisible plot sizes
    plotWidth: int = 480
    plotHeight: int = 320
    plotWidthQQPlot: int = 300
    plotHeightQQPlot: int = 300
    plotWidthDescriptivesPlotLegend: int = 430
    plotHeightDescriptivesPlotLegend: int = 300
    plotWidthDescriptivesPlotNoLegend: int = 350
    plotHeightDescriptivesPlotNoLegend: int = 300

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for lk in ("dependent", "fixedFactors", "randomFactors"):
            if lk in out:
                out[lk] = coerce_str_list(out[lk])
        if "modelTerms" in out:
            out["modelTerms"] = coerce_model_terms(out["modelTerms"])
        return out


def _multivariate_test_stats(
    eig: np.ndarray, q: float, df_res: float, test_name: str
) -> tuple[float, float, float, float, float]:
    """Exact R `stats:::summary.manova` test statistic, approx F, num Df, den Df, and p-value."""
    p = float(len(eig))
    if test_name == "Pillai":
        stat = float(np.sum(eig / (1.0 + eig)))
        s = min(p, q)
        n_p = 0.5 * (df_res - p - 1.0)
        m_p = 0.5 * (abs(p - q) - 1.0)
        tmp1 = 2.0 * m_p + s + 1.0
        tmp2 = 2.0 * n_p + s + 1.0
        app_f = (tmp2 / tmp1 * stat) / (s - stat) if (tmp1 > 0.0 and s > stat) else float("nan")
        df_num = s * tmp1
        df_den = s * tmp2
    elif test_name == "Wilks":
        stat = float(np.prod(1.0 / (1.0 + eig)))
        tmp1 = df_res - 0.5 * (p - q + 1.0)
        tmp2 = (p * q - 2.0) / 4.0
        tmp3_d = p * p + q * q - 5.0
        tmp3 = math.sqrt(((p * q) ** 2 - 4.0) / tmp3_d) if tmp3_d > 0.0 else 1.0
        df_num = p * q
        df_den = tmp1 * tmp3 - 2.0 * tmp2
        app_f = (
            ((stat ** (-1.0 / tmp3) - 1.0) * df_den) / df_num
            if (stat > 0.0 and df_num > 0.0)
            else float("nan")
        )
    elif test_name == "Hotelling-Lawley":
        stat = float(np.sum(eig))
        s = min(p, q)
        m_p = 0.5 * (abs(p - q) - 1.0)
        n_p = 0.5 * (df_res - p - 1.0)
        tmp1 = 2.0 * m_p + s + 1.0
        tmp2 = 2.0 * (s * n_p + 1.0)
        app_f = (tmp2 * stat) / (s * s * tmp1) if (s > 0.0 and tmp1 > 0.0) else float("nan")
        df_num = s * tmp1
        df_den = tmp2
    else:  # Roy
        stat = float(np.max(eig))
        tmp1 = max(p, q)
        tmp2 = df_res - tmp1 + q
        app_f = (tmp2 * stat) / tmp1 if tmp1 > 0.0 else float("nan")
        df_num = tmp1
        df_den = tmp2

    p_val = (
        float(stats.f.sf(app_f, df_num, df_den))
        if (math.isfinite(app_f) and app_f >= 0.0 and df_num > 0.0 and df_den > 0.0)
        else float("nan")
    )
    return stat, app_f, df_num, df_den, p_val


@jasp.step(cache="auto")
def _manova_fit_step(
    df: pl.DataFrame,
    dep_cols: list[str],
    factor_cols: list[str],
    term_comps: list[list[str]],
    include_intercept: bool,
) -> dict[str, Any]:
    Y = np.column_stack(
        [
            np.asarray(df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for c in dep_cols
        ]
    )
    n, n_resp = Y.shape
    # Column-scale Y to O(1) before forming SSP matrices so extreme or heterogeneous DV scales
    # (e.g. 1e200, 1e-200, or contExpon + contOutlier) never overflow, underflow, or trigger false singularity.
    y_col_scales = np.max(np.abs(Y), axis=0)
    y_col_scales = np.where((y_col_scales > 0.0) & np.isfinite(y_col_scales), y_col_scales, 1.0)
    Y_s = Y / y_col_scales[None, :]

    X, term_col_idxs, factor_levels = build_design_matrix(
        df, factor_cols, [], term_comps, include_intercept=True
    )

    # Sequential QR orthogonalization matching stats::summary.manova (Type I SSP)
    # Build orthonormal basis incrementally term-by-term
    seq_items: list[tuple[list[str] | None, list[int]]] = [
        (None, [0]),
        *list(zip(term_comps, term_col_idxs)),
    ]
    Q_acc = np.zeros((n, 0), dtype=np.float64)
    term_ssps: list[tuple[list[str] | None, int, np.ndarray]] = []
    for t_obj, col_idxs in seq_items:
        if not col_idxs:
            continue
        X_block = X[:, col_idxs]
        # Project out previous Q_acc
        if Q_acc.shape[1] > 0:
            X_resid = X_block - Q_acc @ (Q_acc.T @ X_block)
        else:
            X_resid = X_block
        Q_new = orth_basis(X_resid)
        df_t = int(Q_new.shape[1])
        if df_t <= 0:
            continue
        eff = Q_new.T @ Y_s
        H_t = eff.T @ eff
        Q_acc = np.hstack([Q_acc, Q_new])
        if t_obj is not None or include_intercept:
            term_ssps.append((t_obj, df_t, H_t))

    df_res = n - int(Q_acc.shape[1])
    if df_res <= 0:
        raise ValueError("Not enough residual degrees of freedom for MANOVA.")
    resid = Y_s - Q_acc @ (Q_acc.T @ Y_s)
    SS_res = resid.T @ resid
    if np.linalg.matrix_rank(SS_res) < n_resp:
        raise ValueError("MANOVA residual covariance matrix is singular.")

    # Conditioning scaling matching summary.manova
    sss = np.diag(SS_res).copy()
    for _, _, H_t in term_ssps:
        sss = sss + np.diag(H_t)
    sc = np.sqrt(np.maximum(np.diag(SS_res), 0.0))
    sc = np.where(sc < np.sqrt(np.maximum(sss, 0.0)) * 1e-6, 1.0, sc)
    inv_sc = 1.0 / sc
    D_mat = np.outer(inv_sc, inv_sc)
    E_scaled = SS_res * D_mat

    all_tests = ("Pillai", "Wilks", "Hotelling-Lawley", "Roy")
    mv_out: dict[str, list[dict[str, Any]]] = {tt: [] for tt in all_tests}
    for t_obj, df_t, H_t in term_ssps:
        H_scaled = H_t * D_mat
        A1 = np.linalg.solve(E_scaled, H_scaled)
        eig = np.real(np.linalg.eigvals(A1))
        for tt in all_tests:
            stat, app_f, df_num, df_den, p_val = _multivariate_test_stats(
                eig, float(df_t), float(df_res), tt
            )
            mv_out[tt].append(
                {
                    "term": t_obj,
                    "df": int(df_t),
                    "app_f": app_f,
                    "test_stat": stat,
                    "df_num": df_num,
                    "df_den": df_den,
                    "p": p_val,
                }
            )
    for tt in all_tests:
        mv_out[tt].append(
            {
                "term": "Residuals",
                "df": int(df_res),
                "app_f": float("nan"),
                "test_stat": float("nan"),
                "df_num": float("nan"),
                "df_den": float("nan"),
                "p": float("nan"),
            }
        )

    # Univariate ANOVA tables per DV
    uni_out: dict[str, list[dict[str, Any]]] = {}
    for d_idx, dv in enumerate(dep_cols):
        rows_d: list[dict[str, Any]] = []
        with np.errstate(over="ignore"):
            sc2 = np.float64(y_col_scales[d_idx]) ** 2
        ss_res_s_d = float(SS_res[d_idx, d_idx])
        ms_res_s_d = ss_res_s_d / float(df_res)
        with np.errstate(over="ignore"):
            ss_res_d = float(np.float64(ss_res_s_d) * sc2)
            ms_res_d = float(np.float64(ms_res_s_d) * sc2)
        for t_obj, df_t, H_t in term_ssps:
            ss_t_s_d = float(H_t[d_idx, d_idx])
            ms_t_s_d = ss_t_s_d / float(df_t)
            f_d = ms_t_s_d / ms_res_s_d if ms_res_s_d > 0.0 else float("nan")
            p_d = float(stats.f.sf(f_d, df_t, df_res)) if math.isfinite(f_d) else float("nan")
            with np.errstate(over="ignore"):
                ss_t_d = float(np.float64(ss_t_s_d) * sc2)
                ms_t_d = float(np.float64(ms_t_s_d) * sc2)
            rows_d.append(
                {
                    "term": t_obj,
                    "sum_sq": ss_t_d,
                    "df": int(df_t),
                    "mean_sq": ms_t_d,
                    "f_val": f_d,
                    "p": p_d,
                }
            )
        rows_d.append(
            {
                "term": "Residuals",
                "sum_sq": ss_res_d,
                "df": int(df_res),
                "mean_sq": ms_res_d,
                "f_val": float("nan"),
                "p": float("nan"),
            }
        )
        uni_out[dv] = rows_d

    return {
        "manova": mv_out,
        "anova": uni_out,
    }


@jasp.step(cache="auto")
def _manova_boxm_step(
    df: pl.DataFrame,
    dep_cols: list[str],
    factor_cols: list[str],
) -> dict[str, Any] | None:
    """Box's M-test for homogeneity of covariance matrices (independent of MANOVA fit)."""
    if not factor_cols:
        return None
    Y = np.column_stack(
        [
            np.asarray(df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for c in dep_cols
        ]
    )
    n_resp = Y.shape[1]
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    y_sc = np.max(np.abs(Yc), axis=0)
    y_sc = np.where((y_sc > 0.0) & np.isfinite(y_sc), y_sc, 1.0)
    Y_s = Yc / y_sc[None, :]
    cell_keys = df.select(
        pl.concat_str([pl.col(c).cast(pl.String) for c in factor_cols], separator="\x1f").alias("__cell")
    ).get_column("__cell").to_list()
    unique_cells = sorted(set(cell_keys))
    nlev = len(unique_cells)
    dfs: list[float] = []
    mats: list[np.ndarray] = []
    for lv in unique_cells:
        idx_g = [i for i, k in enumerate(cell_keys) if k == lv]
        if len(idx_g) - 1 < n_resp:
            continue
        dfs.append(float(len(idx_g) - 1))
        mats.append(np.cov(Y_s[idx_g], rowvar=False, ddof=1))
    if nlev < 2:
        return {
            "chi_sq": float("nan"),
            "df": None,
            "p": float("nan"),
            "note": "Box's M-test requires at least 2 factor groups.",
        }
    if len(mats) < nlev:
        return {
            "chi_sq": float("nan"),
            "df": None,
            "p": float("nan"),
            "note": (
                "Too few observations to calculate statistic. "
                "Each (sub)group must have at least as many observations as there are dependent variables."
            ),
        }
    sum_df = sum(dfs)
    pooled = sum(df_g * S_g for df_g, S_g in zip(dfs, mats)) / sum_df
    sign_p, logdet_pool = np.linalg.slogdet(pooled)
    signs_g = [np.linalg.slogdet(S_g) for S_g in mats]
    if sign_p <= 0.0 or any(sg <= 0.0 for sg, _ in signs_g):
        return {
            "chi_sq": float("nan"),
            "df": None,
            "p": float("nan"),
            "note": "One or more covariance matrices are singular; Box's M-test could not be computed.",
        }
    logdet_sum = sum(df_g * ld for df_g, (_, ld) in zip(dfs, signs_g))
    minus2logM = float(sum_df * logdet_pool - logdet_sum)
    co = (
        (2.0 * n_resp * n_resp + 3.0 * n_resp - 1.0)
        / (6.0 * (n_resp + 1.0) * (nlev - 1.0))
    ) * (sum(1.0 / d for d in dfs) - 1.0 / sum_df)
    chi_sq = minus2logM * (1.0 - co)
    df_b = int(((n_resp * (n_resp - 1)) // 2 + n_resp) * (nlev - 1))
    p_b = float(stats.chi2.sf(chi_sq, df_b)) if (math.isfinite(chi_sq) and df_b > 0) else float("nan")
    return {"chi_sq": chi_sq, "df": df_b, "p": p_b, "note": None}


@jasp.step(cache="auto")
def _manova_shapiro_step(
    df_deps: pl.DataFrame,
    dep_cols: list[str],
) -> dict[str, Any]:
    """Generalized Shapiro-Wilk multivariate normality test (Villasenor-Alva & Gonzalez-Estrada, 2009)."""
    Y = np.column_stack(
        [
            np.asarray(df_deps.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for c in dep_cols
        ]
    )
    n, n_resp = Y.shape
    if 12 <= n <= 5000 and n > n_resp:
        Yc = Y - np.mean(Y, axis=0, keepdims=True)
        # Uniform scalar scaling preserves the exact eigenbasis of S while avoiding overflow/underflow.
        # If column scales differ by > 1e6 (e.g. contExpon vs contOutlier), standardize columns so S is invertible.
        col_sc = np.max(np.abs(Yc), axis=0)
        nz_sc = col_sc[col_sc > 0.0]
        if nz_sc.size == n_resp:
            ratio = float(np.max(nz_sc) / np.min(nz_sc))
            if ratio > 1e6:
                Ys = Yc / col_sc[None, :]
            else:
                Ys = Yc / float(np.max(nz_sc))
        else:
            Ys = Yc
        S = np.cov(Ys, rowvar=False, ddof=1)
        eigvals, eigvecs = np.linalg.eigh(S)
        if np.all(eigvals > 1e-12):
            S_inv_half = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
            Z = Ys @ S_inv_half
            ws = [float(stats.shapiro(Z[:, j]).statistic) for j in range(n_resp)]
            w_star = float(np.mean(ws))
            ln_n = math.log(float(n))
            w1 = math.log(max(1.0 - w_star, 1e-16))
            m_val = -1.5861 - 0.31082 * ln_n - 0.083751 * (ln_n**2) + 0.0038915 * (ln_n**3)
            s_val = math.exp(-0.4803 - 0.082676 * ln_n + 0.0030302 * (ln_n**2))
            s2 = s_val * s_val
            sigma2 = math.log((float(n_resp) - 1.0 + math.exp(s2)) / float(n_resp))
            mu1 = m_val + 0.5 * s2 - 0.5 * sigma2
            p_sh = float(stats.norm.sf(w1, loc=mu1, scale=math.sqrt(sigma2)))
            return {"w": w_star, "p": p_sh, "note": None}
        return {
            "w": float("nan"),
            "p": float("nan"),
            "note": "The design matrix is not invertible. This might be due to collinear dependent variables.",
        }
    return {
        "w": float("nan"),
        "p": float("nan"),
        "note": "Results unavailable due to sample size (must be between 12 and 5000) or insufficient observations.",
    }


@jasp.analysis("Manova", options_model=ManovaOptions)
def manova(data: jasp.Dataset, opts: ManovaOptions) -> jasp.Report:
    """Classical MANOVA powered by pure NumPy/SciPy/Polars."""
    report = jasp.Report()
    all_facs = list(dict.fromkeys(opts.fixedFactors))

    if len(opts.dependent) < 2 or not all_facs:
        report.callout(
            "hint",
            "Assign at least two Dependent Variables and at least one Fixed Factor to run MANOVA.",
            level="info",
            title="MANOVA",
        )
        return report

    terms_parsed = opts.modelTerms or default_model_terms(all_facs)
    term_comps = [t.components for t in terms_parsed]
    if not term_comps:
        raise ValueError("At least one model term is required for MANOVA.")

    req_cols = list(dict.fromkeys([*opts.dependent, *all_facs]))
    display_map = build_display_map(data, req_cols)
    sub = data.select(req_cols)
    raw_df = sub.to_polars()

    valid_exprs: list[pl.Expr] = [
        pl.col(dv).cast(pl.Float64).is_finite() for dv in opts.dependent
    ] + [pl.col(fv).is_not_null() for fv in all_facs]
    df_clean = raw_df.filter(pl.all_horizontal(valid_exprs))

    if df_clean.height < len(opts.dependent) + 2:
        raise ValueError("Not enough complete observations for MANOVA.")

    res = _manova_fit_step(
        df_clean,
        opts.dependent,
        all_facs,
        term_comps,
        opts.includeIntercept,
    )

    def _fmt_case(term_obj: Any) -> str:
        if term_obj is None:
            return "(Intercept)"
        if isinstance(term_obj, str):
            return term_obj
        return term_display_str(term_obj, display_map)

    all_tests = ("Pillai", "Wilks", "Hotelling-Lawley", "Roy")
    sel_tests = [
        tt
        for flag, tt in zip(
            (opts.testPillai, opts.testWilks, opts.testHotellingLawley, opts.testRoy),
            all_tests,
        )
        if flag
    ]
    if not sel_tests:
        sel_tests = ["Pillai"]

    for tt in sel_tests:
        cols = [
            jasp.TableColumn(key="cases", label="Cases", type="string"),
            jasp.TableColumn(key="df", label="df", type="int"),
            jasp.TableColumn(key="app_f", label="Approx. F", type="number"),
            jasp.TableColumn(key="test_stat", label=tt, type="number"),
            jasp.TableColumn(key="df_num", label="Num df", type="number"),
            jasp.TableColumn(key="df_den", label="Den df", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
        if opts.vovkSellke:
            cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
        tk = [c.key for c in cols]
        rows_out = []
        for r in res["manova"][tt]:
            row = {
                **r,
                "cases": _fmt_case(r["term"]),
                "mpr": vovk_sellke_mpr(r["p"]) if r["term"] != "Residuals" else None,
            }
            rows_out.append(sanitize_row({k: row.get(k) for k in tk}))
        report.table(f"manova/{tt}", f"MANOVA: {tt} Test", columns=cols, rows=rows_out)

    if opts.anovaTables:
        for dv in opts.dependent:
            dv_disp = display_map.get(dv, jg.decode_label(dv))
            cols = [
                jasp.TableColumn(key="cases", label="Cases", type="string"),
                jasp.TableColumn(key="sum_sq", label="Sum of Squares", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="mean_sq", label="Mean Square", type="number"),
                jasp.TableColumn(key="f_val", label="F", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
            if opts.vovkSellke:
                cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
            uk = [c.key for c in cols]
            rows_out = []
            for r in res["anova"][dv]:
                row = {
                    **r,
                    "cases": _fmt_case(r["term"]),
                    "mpr": vovk_sellke_mpr(r["p"]) if r["term"] != "Residuals" else None,
                }
                rows_out.append(sanitize_row({k: row.get(k) for k in uk}))
            report.table(
                f"anova/{clean_slug(dv)}",
                f"ANOVA: {dv_disp}",
                columns=cols,
                rows=rows_out,
            )

    if opts.boxMTest and all_facs:
        bm = _manova_boxm_step(df_clean, opts.dependent, all_facs)
        if bm is not None:
            bm_notes = [bm["note"]] if bm.get("note") else []
            report.table(
                "assumptions/boxm",
                "Box's M-test for Homogeneity of Covariance Matrices",
                columns=[
                    jasp.TableColumn(key="chi_sq", label="χ²", type="number"),
                    jasp.TableColumn(key="df", label="df", type="int"),
                    jasp.TableColumn(key="p", label="p", type="pvalue"),
                ],
                rows=[sanitize_row({"chi_sq": bm["chi_sq"], "df": bm["df"], "p": bm["p"]})],
                footnotes=make_footnotes(bm_notes, "fn_bm"),
            )

    if opts.shapiroTest:
        sh = _manova_shapiro_step(df_clean.select(list(opts.dependent)), opts.dependent)
        sh_notes = [sh["note"]] if sh.get("note") else []
        report.table(
            "assumptions/shapiro",
            "Shapiro-Wilk Test for Multivariate Normality",
            columns=[
                jasp.TableColumn(key="w", label="Shapiro-Wilk", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ],
            rows=[sanitize_row({"w": sh["w"], "p": sh["p"]})],
            footnotes=make_footnotes(sh_notes, "fn_sh"),
        )

    return report
