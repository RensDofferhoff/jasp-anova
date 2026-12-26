"""Classical ANOVA and ANCOVA powered by `jasp-sdk` + `jasp-graphs` + NumPy/SciPy/Polars."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    ContrastSpec,
    TermSpec,
    adjust_pvalues,
    bca_ci_summary,
    bonferroni_confidence_level,
    build_contrast_matrix,
    build_design_matrix,
    build_display_map,
    clean_slug,
    coerce_components,
    coerce_contrasts,
    coerce_model_terms,
    coerce_single_str,
    coerce_str_list,
    coerce_term_list,
    compact_letter_display,
    compute_grouped_descriptives,
    default_model_terms,
    dunnett_two_sided_p_and_crit,
    eff_size_cohen_d_and_ci,
    emit_anova_common_plots,
    eta_ci_from_es,
    factor_level_orders,
    kruskal_wallis_stat,
    make_footnotes,
    mann_whitney_rank_biserial,
    normalize_ci_level,
    orth_basis,
    parse_custom_contrasts,
    partial_eta_ci_from_f,
    partial_omega_ci_from_f,
    proj_ss_and_rank,
    safe_std,
    safe_var,
    sanitize_row,
    term_display_str,
    term_key_canon,
    vovk_sellke_mpr,
)
from .order_restrictions import (
    emit_order_restrictions_report,
    run_anova_order_restrictions_step,
)


class _AnovaBaseOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dependent: str = jasp.Var()
    fixedFactors: list[str] = jasp.Vars(min_levels=2)
    randomFactors: list[str] = jasp.Vars(min_levels=2)
    wlsWeights: str = jasp.Var()
    modelTerms: list[TermSpec] = Field(default_factory=list)
    components: list[Any] = Field(default_factory=list)
    sumOfSquares: Literal["type1", "type2", "type3"] = "type3"

    # Display
    descriptives: bool = False
    effectSizeEstimates: bool = False
    effectSizeEtaSquared: bool = False
    effectSizePartialEtaSquared: bool = False
    effectSizeOmegaSquared: bool = True
    effectSizePartialOmegaSquared: bool = False
    effectSizeGeneralEtaSquared: bool = False
    effectSizeCi: bool = False
    effectSizeCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    vovkSellke: bool = False

    # Assumptions
    homogeneityTests: bool = False
    homogeneityCorrectionNone: bool = True
    homogeneityCorrectionBrown: bool = False
    homogeneityCorrectionWelch: bool = False
    qqPlot: bool = False
    qqPlotCi: bool = False
    qqPlotCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)

    # Contrasts
    contrasts: list[ContrastSpec] = Field(default_factory=list)
    customContrasts: list[Any] = Field(default_factory=list)
    contrastCi: bool = False
    contrastCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    contrastEffectSize: bool = False

    # Post Hoc
    postHocAvailableTerms: list[Any] = Field(default_factory=list)
    postHocTerms: list[list[str]] = Field(default_factory=list)
    postHocTypeStandard: bool = True
    postHocTypeStandardEffectSize: bool = False
    postHocTypeStandardBootstrap: bool = False
    postHocTypeStandardBootstrapSamples: int = Field(default=1000, ge=2, le=100000)
    postHocTypeGames: bool = False
    postHocTypeDunnet: bool = False
    postHocTypeDunn: bool = False
    postHocCorrectionTukey: bool = True
    postHocCorrectionScheffe: bool = False
    postHocCorrectionBonferroni: bool = False
    postHocCorrectionHolm: bool = False
    postHocCorrectionSidak: bool = False
    postHocCorrectionFdr: bool = False
    postHocCi: bool = False
    postHocCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    postHocSignificanceFlag: bool = False
    postHocConditionalTable: bool = False
    postHocLetterTable: bool = False
    postHocLetterAlpha: float = Field(default=0.05, gt=0.0, lt=1.0)

    # Marginal Means
    marginalMeanAvailableTerms: list[Any] = Field(default_factory=list)
    marginalMeanTerms: list[list[str]] = Field(default_factory=list)
    marginalMeanComparedToZero: bool = False
    marginalMeanCiCorrection: Literal["none", "bonferroni", "sidak"] = "none"
    marginalMeanBootstrap: bool = False
    marginalMeanBootstrapSamples: int = Field(default=1000, ge=2, le=100000)

    # Simple Main Effects
    simpleMainEffectAvailableFactors: list[Any] = Field(default_factory=list)
    simpleMainEffectFactor: str = ""
    simpleMainEffectModeratorFactorOne: str = ""
    simpleMainEffectModeratorFactorTwo: str = ""
    simpleEffectSizeEstimates: bool = False
    simpleEffectSizePartialEtaSquared: bool = False
    simpleEffectSizePartialOmegaSquared: bool = True
    simpleEffectSizeCi: bool = False
    simpleEffectSizeCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)

    # Nonparametrics
    kruskalWallisAvailableFactors: list[Any] = Field(default_factory=list)
    kruskalWallisFactors: list[str] = Field(default_factory=list)
    kruskalEffectSizeEstimates: bool = False
    kruskalEpsilon: bool = True
    kruskalEta: bool = False
    kruskalCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)

    # Plots
    descriptivePlotAvailableFactors: list[Any] = Field(default_factory=list)
    descriptivePlotHorizontalAxis: str = ""
    descriptivePlotSeparateLines: str = ""
    descriptivePlotSeparatePlot: str = ""
    descriptivePlotErrorBar: bool = True
    descriptivePlotErrorBarType: Literal["ci", "se"] = "ci"
    descriptivePlotCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    normalizeErrorBarsDescriptives: bool = True

    barPlotVariables: list[Any] = Field(default_factory=list)
    barPlotHorizontalAxis: str = ""
    barPlotSeparatePlots: str = ""
    barPlotErrorBars: bool = False
    barPlotErrorBarType: Literal["ci", "se"] = "ci"
    barPlotCiInterval: float = Field(default=0.95, gt=0.0, lt=1.0)
    barPlotHorizontalZeroFix: bool = True

    rainCloudAvailableFactors: list[Any] = Field(default_factory=list)
    rainCloudHorizontalAxis: str = ""
    rainCloudSeparatePlots: str = ""
    rainCloudHorizontalDisplay: bool = False
    rainCloudYAxisLabel: str = ""

    # Export to data
    residualsSavedToData: bool = False
    residualsSavedToDataColumn: str = ""
    residualsSavedToDataType: Literal["raw", "standard", "student"] = "raw"
    predictionsSavedToData: bool = False
    predictionsSavedToDataColumn: str = ""

    # Order restrictions / UI passthroughs
    restrictedModels: list[Any] = Field(default_factory=list)
    restrictedAvailableCoefficients: bool = False
    restrictedBootstrap: bool = False
    restrictedBootstrapCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    restrictedBootstrapSamples: int = Field(default=1000, ge=2, le=100000)
    restrictedHeterogeneityCorrection: str = "none"
    restrictedInformedHypothesisTestForAllModels: bool = False
    restrictedInterceptInclusion: bool = False
    restrictedMarginalMeanForAllModels: bool = False
    restrictedMarginalMeanTerms: list[Any] = Field(default_factory=list)
    restrictedModelTerms: list[Any] = Field(default_factory=list)
    restrictedModelComparison: str = "complement"
    restrictedModelComparisonCoefficients: bool = False
    restrictedModelComparisonCoefficientsHighlight: bool = True
    restrictedModelComparisonMatrix: bool = False
    restrictedModelComparisonReference: str = "Model 1"
    restrictedModelComparisonWeights: bool = True
    restrictedModelSummaryForAllModels: bool = False
    informedHypothesisTest: bool = False
    marginalMean: bool = False
    summary: bool = False
    syntax: str = ""

    # Invisible plot sizes
    plotWidth: int = 480
    plotHeight: int = 320
    plotWidthDescriptivesPlotLegend: int = 430
    plotHeightDescriptivesPlotLegend: int = 300
    plotWidthDescriptivesPlotNoLegend: int = 350
    plotHeightDescriptivesPlotNoLegend: int = 300
    plotWidthQQPlot: int = 300
    plotHeightQQPlot: int = 300

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for sk in (
            "dependent",
            "wlsWeights",
            "simpleMainEffectFactor",
            "simpleMainEffectModeratorFactorOne",
            "simpleMainEffectModeratorFactorTwo",
            "descriptivePlotHorizontalAxis",
            "descriptivePlotSeparateLines",
            "descriptivePlotSeparatePlot",
            "barPlotHorizontalAxis",
            "barPlotSeparatePlots",
            "rainCloudHorizontalAxis",
            "rainCloudSeparatePlots",
        ):
            if sk in out:
                out[sk] = coerce_single_str(out[sk])

        for lk in ("fixedFactors", "randomFactors", "covariates", "kruskalWallisFactors"):
            if lk in out:
                out[lk] = coerce_str_list(out[lk])

        if "modelTerms" in out:
            out["modelTerms"] = coerce_model_terms(out["modelTerms"])
        if "postHocTerms" in out:
            out["postHocTerms"] = coerce_term_list(out["postHocTerms"])
        if "marginalMeanTerms" in out:
            out["marginalMeanTerms"] = coerce_term_list(out["marginalMeanTerms"])
        if "contrasts" in out:
            out["contrasts"] = coerce_contrasts(out["contrasts"])
        for qml_list_key in (
            "restrictedMarginalMeanTerms",
            "restrictedModelTerms",
            "restrictedModels",
            "customContrasts",
            "rainCloudAvailableFactors",
        ):
            if qml_list_key in out and isinstance(out[qml_list_key], dict):
                val = out[qml_list_key].get("value", [])
                out[qml_list_key] = val if isinstance(val, list) else ([val] if val else [])

        for ck in (
            "effectSizeCiLevel",
            "qqPlotCiLevel",
            "contrastCiLevel",
            "postHocCiLevel",
            "simpleEffectSizeCiLevel",
            "kruskalCiLevel",
            "descriptivePlotCiLevel",
            "barPlotCiInterval",
            "restrictedBootstrapCiLevel",
        ):
            if ck in out:
                out[ck] = normalize_ci_level(out[ck])
        return out


class AnovaOptions(_AnovaBaseOptions):
    pass


class AncovaOptions(_AnovaBaseOptions):
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    wlsWeights: str = jasp.Var(min_numeric_levels=2)
    factorCovariateIndependenceCheck: bool = False


# ── Pure Computation Helpers & Cached Steps ──────────────────────────────────


def _fit_linear_model_and_ss(
    df: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    sum_of_squares: str,
    wls_col: str = "",
    *,
    factor_levels_override: dict[str, list[str]] | None = None,
    compute_ss: bool = True,
    compute_jackknife: bool = False,
    allow_zero_df_res: bool = False,
) -> dict[str, Any]:
    """Fit WLS/OLS linear model and compute exact Type I / II / III SS & diagnostics."""
    y = np.asarray(df.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    n = len(y)
    if wls_col and wls_col in df.columns:
        w = np.asarray(df.get_column(wls_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
        sqrt_w = np.sqrt(w)
    else:
        sqrt_w = np.ones(n, dtype=np.float64)

    X, term_col_idxs, factor_levels = build_design_matrix(
        df,
        factor_cols,
        cov_cols,
        term_comps,
        factor_levels=factor_levels_override,
        include_intercept=True,
    )
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w

    # Column-scale Xw and scalar-scale yw to O(1) so extreme scales (1e-200..1e200)
    # never distort SVD rank or overflow/underflow sums of squares and standard errors.
    col_scales = np.max(np.abs(Xw), axis=0) if Xw.size else np.ones(Xw.shape[1], dtype=np.float64)
    col_scales = np.where(col_scales > 0.0, col_scales, 1.0)
    Xw_s = Xw / col_scales[None, :]

    y_scale = float(np.max(np.abs(yw))) if yw.size else 1.0
    if not (math.isfinite(y_scale) and y_scale > 0.0):
        y_scale = 1.0
    yw_s = yw / y_scale

    U, s, Vt = np.linalg.svd(Xw_s, full_matrices=False)
    tol = max(Xw_s.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)
    rank = int(np.sum(s > tol)) if s.size else 0
    if sum_of_squares == "type3" and rank < Xw_s.shape[1]:
        raise ValueError(
            "Your design contains empty cells. Please try a different type of sum of squares or remove an interaction effect from the model."
        )
    if factor_levels_override is not None and rank < Xw_s.shape[1]:
        raise ValueError("Rank deficiency in bootstrap/resample design matrix.")

    U_r = U[:, :rank]
    s_r = s[:rank]
    Vt_r = Vt[:rank, :]
    beta_s = Vt_r.T @ ((U_r.T @ yw_s) / s_r)
    beta = (beta_s * y_scale) / col_scales
    fitted_s = (X / col_scales[None, :]) @ beta_s
    fitted = fitted_s * y_scale
    raw_residuals = y - fitted

    df_res = max(n - rank, 0)
    if df_res <= 0:
        if not allow_zero_df_res:
            raise ValueError("Not enough residual degrees of freedom to estimate error variance.")
        rw_s = np.zeros_like(yw_s)
        ss_res_s = 0.0
        ms_res_s = 0.0
        ss_res = 0.0
        ms_res = 0.0
    else:
        rw_s = yw_s - (Xw_s @ beta_s)
        ss_res_s = float(np.dot(rw_s, rw_s))
        ms_res_s = ss_res_s / float(df_res)
        with np.errstate(over="ignore"):
            y_scale_sq = np.float64(y_scale) ** 2
            ss_res = float(np.float64(ss_res_s) * y_scale_sq)
            ms_res = float(np.float64(ms_res_s) * y_scale_sq)

    # Covariance of beta_s = ms_res_s * (Xw_s^T Xw_s)^+ (always O(1))
    inv_gram_s = (Vt_r.T / (s_r * s_r)) @ Vt_r
    cov_beta_s = ms_res_s * inv_gram_s
    with np.errstate(over="ignore", invalid="ignore"):
        scale_vec = np.float64(y_scale) / col_scales
        cov_beta = (cov_beta_s * scale_vec[:, None]) * scale_vec[None, :]

    # Leverage h_i = ||U_r[i, :]||^2
    h = np.sum(U_r * U_r, axis=1)
    denom_h = np.maximum(1.0 - h, 1e-12)
    sigma_s = math.sqrt(max(ms_res_s, 0.0))
    sigma = sigma_s * y_scale
    if sigma_s > 0.0:
        std_residuals = rw_s / (sigma_s * np.sqrt(denom_h))
        r2 = std_residuals * std_residuals
        stud_residuals = std_residuals * np.sqrt(
            np.maximum((df_res - 1.0) / np.maximum(df_res - r2, 1e-12), 0.0)
        )
    else:
        std_residuals = np.zeros_like(rw_s)
        stud_residuals = np.zeros_like(rw_s)

    jack_beta: np.ndarray | None = None
    jack_sigma: np.ndarray | None = None
    if compute_jackknife and rank > 0 and df_res > 1:
        good_h = (1.0 - h) > 1e-10
        denom_exact = np.where(good_h, 1.0 - h, 1.0)
        delta_beta_s = (Vt_r.T / s_r) @ U_r.T
        jack_beta_s = np.where(
            good_h[:, None],
            beta_s[None, :] - ((rw_s / denom_exact)[:, None] * delta_beta_s.T),
            np.nan,
        )
        jack_beta = (jack_beta_s * y_scale) / col_scales[None, :]
        ss_res_jack_s = np.where(good_h, ss_res_s - (rw_s * rw_s) / denom_exact, np.nan)
        jack_sigma = (
            np.where(
                good_h,
                np.sqrt(np.maximum(ss_res_jack_s / float(df_res - 1), 0.0)),
                np.nan,
            )
            * y_scale
        )

    term_rows: list[dict[str, Any]] = []
    if compute_ss:
        ss_full_proj_s = float(np.sum((U_r.T @ yw_s) ** 2))
        with np.errstate(over="ignore"):
            y_scale_sq_f = np.float64(y_scale) ** 2

        def _make_term_row(t_name: list[str], ss_t_s: float, df_t: int) -> dict[str, Any]:
            ms_t_s = ss_t_s / float(df_t)
            f_t = ms_t_s / ms_res_s if ms_res_s > 0.0 else float("nan")
            p_t = float(stats.f.sf(f_t, df_t, df_res)) if math.isfinite(f_t) else float("nan")
            with np.errstate(over="ignore"):
                ss_t = float(np.float64(ss_t_s) * y_scale_sq_f)
                ms_t = float(np.float64(ms_t_s) * y_scale_sq_f)
            return {
                "term": t_name,
                "sum_sq": ss_t,
                "sum_sq_s": ss_t_s,
                "df": float(df_t),
                "mean_sq": ms_t,
                "f_val": f_t,
                "p": p_t,
            }

        if sum_of_squares == "type1":
            prev_ss, prev_rank = proj_ss_and_rank(Xw_s[:, :1], yw_s)
            for t, idxs in zip(term_comps, term_col_idxs):
                end_col = (idxs[-1] + 1) if idxs else 1
                cur_ss, cur_rank = proj_ss_and_rank(Xw_s[:, :end_col], yw_s)
                ss_t_s = max(cur_ss - prev_ss, 0.0)
                df_t = max(cur_rank - prev_rank, 0)
                prev_ss, prev_rank = cur_ss, cur_rank
                if df_t <= 0:
                    continue
                term_rows.append(_make_term_row(t, ss_t_s, df_t))
        elif sum_of_squares == "type2":
            term_sets = [set(t) for t in term_comps]
            for j, (t, idxs) in enumerate(zip(term_comps, term_col_idxs)):
                tj_set = term_sets[j]
                keep_no_rel = [0]
                keep_with_t = [0]
                for k_idx, (tk_set, k_cols) in enumerate(zip(term_sets, term_col_idxs)):
                    is_rel = tj_set <= tk_set
                    if not is_rel:
                        keep_no_rel.extend(k_cols)
                        keep_with_t.extend(k_cols)
                    elif k_idx == j:
                        keep_with_t.extend(k_cols)
                ss_0, rk_0 = proj_ss_and_rank(Xw_s[:, keep_no_rel], yw_s)
                ss_1, rk_1 = proj_ss_and_rank(Xw_s[:, keep_with_t], yw_s)
                df_t = max(rk_1 - rk_0, 0)
                if df_t <= 0:
                    continue
                ss_t_s = max(ss_1 - ss_0, 0.0)
                term_rows.append(_make_term_row(t, ss_t_s, df_t))
        else:  # type3
            all_col_mask = np.ones(Xw_s.shape[1], dtype=bool)
            for t, idxs in zip(term_comps, term_col_idxs):
                if not idxs:
                    continue
                mask = all_col_mask.copy()
                mask[idxs] = False
                ss_red, rk_red = proj_ss_and_rank(Xw_s[:, mask], yw_s)
                df_t = rank - rk_red
                if df_t <= 0:
                    continue
                ss_t_s = max(ss_full_proj_s - ss_red, 0.0)
                term_rows.append(_make_term_row(t, ss_t_s, df_t))

    return {
        "term_rows": term_rows,
        "ss_res": ss_res,
        "ss_res_s": ss_res_s,
        "df_res": float(df_res),
        "ms_res": ms_res,
        "ms_res_s": ms_res_s,
        "y_scale": y_scale,
        "col_scales": col_scales,
        "sigma": sigma,
        "beta": beta,
        "cov_beta": cov_beta,
        "cov_beta_s": cov_beta_s,
        "fitted": fitted,
        "raw_residuals": raw_residuals,
        "std_residuals": std_residuals,
        "stud_residuals": stud_residuals,
        "factor_levels": factor_levels,
        "cov_means": {
            c: float(df.get_column(c).cast(pl.Float64).mean()) for c in cov_cols
        },
        "n_obs": n,
        "jack_beta": jack_beta,
        "jack_sigma": jack_sigma,
    }


def _quad_se(C: np.ndarray, core: dict[str, Any]) -> np.ndarray:
    """Scale-safe standard errors sqrt(diag(C @ cov_beta @ C^T)) avoiding overflow/underflow."""
    C_2d = np.atleast_2d(np.asarray(C, dtype=np.float64))
    cov_s = core.get("cov_beta_s")
    col_scales = core.get("col_scales")
    y_scale = float(core.get("y_scale", 1.0))
    if cov_s is not None and col_scales is not None:
        C_s = C_2d / col_scales[None, :]
        return np.sqrt(np.maximum(np.sum((C_s @ cov_s) * C_s, axis=1), 0.0)) * y_scale
    cov_beta = core["cov_beta"]
    return np.sqrt(np.maximum(np.sum((C_2d @ cov_beta) * C_2d, axis=1), 0.0))


def _enrich_table_with_effect_sizes(
    term_rows: list[dict[str, Any]],
    ss_res: float,
    df_res: float,
    ms_res: float,
    n_obs: int,
    ci_level: float,
    *,
    compute_ci: bool = False,
    ss_res_s: float | None = None,
    ms_res_s: float | None = None,
) -> list[dict[str, Any]]:
    """Compute eta^2, partial eta^2, omega^2, partial omega^2, generalized eta^2, and CIs."""
    use_scaled = ss_res_s is not None and ms_res_s is not None and all("sum_sq_s" in r for r in term_rows)
    ss_res_eff = float(ss_res_s) if use_scaled and ss_res_s is not None else float(ss_res)
    ms_res_eff = float(ms_res_s) if use_scaled and ms_res_s is not None else float(ms_res)
    ss_total = sum(float(r["sum_sq_s"] if use_scaled else r["sum_sq"]) for r in term_rows) + ss_res_eff
    out: list[dict[str, Any]] = []
    for r in term_rows:
        ss_i = float(r["sum_sq_s"] if use_scaled else r["sum_sq"])
        df_i = float(r["df"])
        f_i = float(r["f_val"])
        p_i = float(r["p"])

        eta = ss_i / ss_total if ss_total > 0.0 else float("nan")
        p_eta = ss_i / (ss_i + ss_res_eff) if (ss_i + ss_res_eff) > 0.0 else float("nan")
        omg_raw = (
            (ss_i - df_i * ms_res_eff) / (ss_total + ms_res_eff)
            if (ss_total + ms_res_eff) > 0.0
            else float("nan")
        )
        omg = max(omg_raw, 0.0) if math.isfinite(omg_raw) else float("nan")
        pomg_raw = (
            (ss_i - df_i * ms_res_eff) / (ss_i + (float(n_obs) - df_i) * ms_res_eff)
            if (ss_i + (float(n_obs) - df_i) * ms_res_eff) > 0.0
            else float("nan")
        )
        pomg = max(pomg_raw, 0.0) if math.isfinite(pomg_raw) else float("nan")
        ges = ss_i / (ss_i + ss_res_eff) if (ss_i + ss_res_eff) > 0.0 else float("nan")

        row = {
            **r,
            "mpr": vovk_sellke_mpr(p_i),
            "eta": eta,
            "partial_eta": p_eta,
            "omega": omg,
            "partial_omega": pomg,
            "gen_eta": ges,
        }
        if compute_ci:
            row["eta_lo"], row["eta_hi"] = eta_ci_from_es(eta, df_i, df_res, ci_level)
            row["partial_eta_lo"], row["partial_eta_hi"] = eta_ci_from_es(
                p_eta, df_i, df_res, ci_level
            )
            row["omega_lo"], row["omega_hi"] = eta_ci_from_es(omg, df_i, df_res, ci_level)
            row["partial_omega_lo"], row["partial_omega_hi"] = eta_ci_from_es(
                pomg, df_i, df_res, ci_level
            )
        else:
            row["eta_lo"] = row["eta_hi"] = float("nan")
            row["partial_eta_lo"] = row["partial_eta_hi"] = float("nan")
            row["omega_lo"] = row["omega_hi"] = float("nan")
            row["partial_omega_lo"] = row["partial_omega_hi"] = float("nan")
        out.append(row)
    return out


def _reference_grid_contrasts(
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    factor_levels: dict[str, list[str]],
    cov_means: dict[str, float],
    target_vars: list[str],
) -> tuple[np.ndarray, list[tuple[str, ...]]]:
    """Build `emmeans` equal-weighted marginal reference grid design vectors `L` for `target_vars`."""
    if not factor_cols:
        # Covariate-only edge case
        grid_df = pl.DataFrame({c: [cov_means[c]] for c in cov_cols})
        X_g, _, _ = build_design_matrix(
            grid_df,
            [],
            cov_cols,
            term_comps,
            factor_levels={},
            include_intercept=True,
        )
        return X_g, [()]

    all_combos = list(itertools.product(*(factor_levels[f] for f in factor_cols)))
    grid_dict: dict[str, Any] = {
        f: [c[i] for c in all_combos] for i, f in enumerate(factor_cols)
    }
    for c in cov_cols:
        grid_dict[c] = [cov_means[c]] * len(all_combos)
    grid_df = pl.DataFrame(grid_dict)
    X_g, _, _ = build_design_matrix(
        grid_df,
        factor_cols,
        cov_cols,
        term_comps,
        factor_levels=factor_levels,
        include_intercept=True,
    )

    var_idxs = [factor_cols.index(v) for v in target_vars]
    target_combos = list(itertools.product(*(factor_levels[v] for v in target_vars)))
    combo_to_rows: dict[tuple[str, ...], list[int]] = {tc: [] for tc in target_combos}
    for r_idx, c in enumerate(all_combos):
        key = tuple(c[vi] for vi in var_idxs)
        combo_to_rows[key].append(r_idx)

    L_rows = [
        np.mean(X_g[combo_to_rows[tc]], axis=0) for tc in target_combos
    ]
    return np.vstack(L_rows), target_combos


@jasp.step(cache="auto")
def _anova_core_step(
    df: pl.DataFrame,
    dep_col: str,
    fixed_factors: list[str],
    random_factors: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    sum_of_squares: str,
    wls_col: str,
) -> dict[str, Any]:
    """Pure linear model fit and Type I/II/III sums of squares (no Levene/Welch/BF)."""
    factor_cols = list(dict.fromkeys([*fixed_factors, *random_factors]))
    fit = _fit_linear_model_and_ss(
        df, dep_col, factor_cols, cov_cols, term_comps, sum_of_squares, wls_col=wls_col
    )
    return {
        "term_rows": fit["term_rows"],
        "ss_res": fit["ss_res"],
        "ss_res_s": fit["ss_res_s"],
        "df_res": fit["df_res"],
        "ms_res": fit["ms_res"],
        "ms_res_s": fit["ms_res_s"],
        "y_scale": fit["y_scale"],
        "col_scales": fit["col_scales"],
        "sigma": fit["sigma"],
        "beta": fit["beta"],
        "cov_beta": fit["cov_beta"],
        "cov_beta_s": fit["cov_beta_s"],
        "fitted": fit["fitted"],
        "raw_residuals": fit["raw_residuals"],
        "std_residuals": fit["std_residuals"],
        "stud_residuals": fit["stud_residuals"],
        "factor_levels": fit["factor_levels"],
        "cov_means": fit["cov_means"],
        "n_obs": fit["n_obs"],
    }


@jasp.step(cache="auto")
def _anova_brown_forsythe_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    f_col: str,
    lvls: list[str],
    base_row: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], float]:
    """One-way Brown-Forsythe homogeneity correction."""
    y_raw = np.asarray(df_sub.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    y_mu = float(np.mean(y_raw))
    y_d = y_raw - y_mu
    y_sc = float(np.max(np.abs(y_d)))
    y_arr = y_d / y_sc if (math.isfinite(y_sc) and y_sc > 0.0) else y_d
    g_arr = df_sub.get_column(f_col).cast(pl.String).to_numpy()
    ns = np.array([float(np.sum(g_arr == lv)) for lv in lvls])
    means = np.array([float(np.mean(y_arr[g_arr == lv])) for lv in lvls])
    vars_g = np.array([float(np.var(y_arr[g_arr == lv], ddof=1)) for lv in lvls])
    k = len(lvls)
    N = float(np.sum(ns))
    y_bar = float(np.sum(ns * means) / N)
    num = float(np.sum(ns * (means - y_bar) ** 2))
    c_i = (1.0 - ns / N) * vars_g
    denom = float(np.sum(c_i))
    f_bf = num / denom if denom > 0.0 else float("nan")
    df1_bf = float(k - 1)
    denom_df2 = float(np.sum((c_i * c_i) / np.maximum(ns - 1.0, 1.0)))
    df2_bf = (denom * denom) / denom_df2 if denom_df2 > 0.0 else float("nan")
    p_bf = (
        float(stats.f.sf(f_bf, df1_bf, df2_bf))
        if (math.isfinite(f_bf) and math.isfinite(df2_bf))
        else float("nan")
    )
    bf_row = {
        **base_row,
        "df": df1_bf,
        "mean_sq": float(base_row["sum_sq"]) / df1_bf,
        "f_val": f_bf,
        "p": p_bf,
    }
    return ("Brown-Forsythe", [bf_row], df2_bf)


@jasp.step(cache="auto")
def _anova_welch_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    f_col: str,
    lvls: list[str],
    base_row: dict[str, Any],
) -> tuple[tuple[str, list[dict[str, Any]], float], str | None, list[str]]:
    """One-way Welch homogeneity correction."""
    y_raw = np.asarray(df_sub.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    y_mu = float(np.mean(y_raw))
    y_d = y_raw - y_mu
    y_sc = float(np.max(np.abs(y_d)))
    y_arr = y_d / y_sc if (math.isfinite(y_sc) and y_sc > 0.0) else y_d
    g_arr = df_sub.get_column(f_col).cast(pl.String).to_numpy()
    ns = np.array([float(np.sum(g_arr == lv)) for lv in lvls])
    means = np.array([float(np.mean(y_arr[g_arr == lv])) for lv in lvls])
    vars_g = np.array([float(np.var(y_arr[g_arr == lv], ddof=1)) for lv in lvls])
    k = len(lvls)
    zero_lvls = [
        lvls[idx]
        for idx, vv in enumerate(vars_g)
        if not math.isfinite(float(vv)) or float(vv) <= 0.0
    ]
    df1_w = float(k - 1)
    welch_zero_var_factor: str | None = None
    welch_zero_var_levels: list[str] = []
    if zero_lvls:
        welch_zero_var_factor = f_col
        welch_zero_var_levels = zero_lvls
        df2_w = float("nan")
        f_w = float("nan")
        p_w = float("nan")
    else:
        w_g = ns / vars_g
        W_sum = float(np.sum(w_g))
        y_w = float(np.sum(w_g * means) / W_sum)
        term_lam = float(np.sum(((1.0 - w_g / W_sum) ** 2) / np.maximum(ns - 1.0, 1.0)))
        df2_w = (k * k - 1.0) / (3.0 * term_lam) if term_lam > 0.0 else float("nan")
        f_w = (
            (np.sum(w_g * (means - y_w) ** 2) / df1_w)
            / (1.0 + (2.0 * (k - 2.0) / (k * k - 1.0)) * term_lam)
            if k >= 2
            else float("nan")
        )
        p_w = (
            float(stats.f.sf(f_w, df1_w, df2_w))
            if (math.isfinite(f_w) and math.isfinite(df2_w))
            else float("nan")
        )
    w_row = {
        **base_row,
        "df": df1_w,
        "mean_sq": float(base_row["sum_sq"]) / df1_w,
        "f_val": float(f_w),
        "p": p_w,
    }
    return (("Welch", [w_row], df2_w), welch_zero_var_factor, welch_zero_var_levels)


@jasp.step(cache="auto")
def _anova_levene_step(
    df_facs: pl.DataFrame,
    raw_residuals: np.ndarray,
    fixed_factors: list[str],
) -> dict[str, float] | None:
    """Levene's test on |raw_residuals| across fixed factor combinations."""
    if not fixed_factors:
        return None
    abs_raw = np.abs(raw_residuals)
    r_sc = float(np.max(abs_raw)) if abs_raw.size else 0.0
    abs_res = abs_raw / r_sc if (math.isfinite(r_sc) and r_sc > 0.0) else abs_raw
    cell_keys = df_facs.select(
        pl.concat_str([pl.col(c).cast(pl.String) for c in fixed_factors], separator="\x1f").alias("__cell")
    ).get_column("__cell")
    lv_df = pl.DataFrame({"__y": abs_res, "__cell": cell_keys})
    agg = lv_df.group_by("__cell", maintain_order=False).agg(
        n=pl.len(), mean=pl.col("__y").mean(), ss=((pl.col("__y") - pl.col("__y").mean()) ** 2).sum()
    )
    n_tot = len(abs_res)
    k_cells = agg.height
    if k_cells >= 2 and n_tot > k_cells:
        grand = float(np.mean(abs_res))
        ss_between = float(
            sum(float(r["n"]) * (float(r["mean"]) - grand) ** 2 for r in agg.iter_rows(named=True))
        )
        ss_within = float(sum(float(r["ss"]) for r in agg.iter_rows(named=True)))
        df1_l = float(k_cells - 1)
        df2_l = float(n_tot - k_cells)
        f_l = (ss_between / df1_l) / (ss_within / df2_l) if ss_within > 0.0 else float("nan")
        p_l = float(stats.f.sf(f_l, df1_l, df2_l)) if math.isfinite(f_l) else float("nan")
        return {"f_val": f_l, "df1": df1_l, "df2": df2_l, "p": p_l}
    return None


@jasp.step(cache="auto")
def _anova_independence_step(
    df: pl.DataFrame,
    cov_col: str,
    fixed_factors: list[str],
    sum_of_squares: str,
    wls_col: str,
) -> dict[str, Any]:
    terms = [t.components for t in default_model_terms(fixed_factors, include_interactions=True)]
    return _fit_linear_model_and_ss(
        df, cov_col, fixed_factors, [], terms, sum_of_squares, wls_col=wls_col
    )


@jasp.step(cache="always")
def _anova_bootstrap_fits_step(
    df: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    sum_of_squares: str,
    wls_col: str,
    factor_levels: dict[str, list[str]],
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Shared seeded bootstrap OLS fits + jackknife draws for MM & post-hoc (`cache="always"`)."""
    fit_j = _fit_linear_model_and_ss(
        df,
        dep_col,
        factor_cols,
        cov_cols,
        term_comps,
        sum_of_squares,
        wls_col=wls_col,
        factor_levels_override=factor_levels,
        compute_ss=False,
        compute_jackknife=True,
    )
    rng = np.random.default_rng(1)
    n = df.height
    boot_betas: list[np.ndarray] = []
    boot_sigmas: list[float] = []
    for b in range(bootstrap_samples):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx_b = rng.integers(0, n, size=n)
        try:
            f_b = _fit_linear_model_and_ss(
                df[idx_b],
                dep_col,
                factor_cols,
                cov_cols,
                term_comps,
                sum_of_squares,
                wls_col=wls_col,
                factor_levels_override=factor_levels,
                compute_ss=False,
            )
            boot_betas.append(f_b["beta"])
            boot_sigmas.append(float(f_b["sigma"]))
        except Exception:
            continue
    return {
        "boot_betas": np.vstack(boot_betas) if boot_betas else None,
        "boot_sigmas": np.array(boot_sigmas, dtype=np.float64) if boot_sigmas else None,
        "jack_beta": fit_j["jack_beta"],
        "jack_sigma": fit_j["jack_sigma"],
    }


@jasp.step(cache="auto")
def _anova_contrast_item_step(
    core: dict[str, Any],
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    vs: list[str],
    ct: str,
    custom_contrasts_item: list[Any],
) -> dict[str, Any] | None:
    """Compute one contrast item on a cached core fit (independent of CI level and sibling items)."""
    if not vs or not all(v in core["factor_levels"] for v in vs):
        return None
    beta = core["beta"]
    cov_beta = core["cov_beta"]
    df_res = float(core["df_res"])
    sigma = float(core["sigma"])

    L_em, combos = _reference_grid_contrasts(
        factor_cols,
        cov_cols,
        term_comps,
        core["factor_levels"],
        core["cov_means"],
        vs,
    )
    lvls = core["factor_levels"][vs[0]] if len(vs) == 1 else [", ".join(c) for c in combos]

    if ct == "custom":
        W, c_names, err_msg = parse_custom_contrasts(custom_contrasts_item, vs, lvls)
        if err_msg is not None:
            return {"variables": vs, "contrast": ct, "error": err_msg, "rows": [], "coef_rows": []}
    else:
        built = build_contrast_matrix(lvls, ct)
        if built is None:
            return None
        W, c_names = built

    mu_vec = L_em @ beta
    rows: list[dict[str, Any]] = []
    show_custom_table = (ct == "custom") or (len(vs) > 1)
    for j, cname in enumerate(c_names):
        w_j = W[:, j]
        c_vec = w_j @ L_em
        est = float(c_vec @ beta)
        se = float(_quad_se(c_vec, core)[0])
        t_val = est / se if se > 0.0 else float("nan")
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_res)) if math.isfinite(t_val) else float("nan")
        d_val, _, _, _ = eff_size_cohen_d_and_ci(
            est, se, sigma, df_res, w_j, mu_vec, df_res, 0.95, rescale_weights=True
        )
        rows.append(
            {
                "comparison": str(j + 1) if show_custom_table else cname,
                "w_j": w_j.tolist(),
                "estimate": est,
                "se": se,
                "df": df_res,
                "t_ratio": t_val,
                "p": p_val,
                "cohen_d": d_val,
            }
        )

    coef_rows: list[dict[str, Any]] = []
    if show_custom_table:
        for r_i, combo in enumerate(combos):
            cr: dict[str, Any] = {vs[v_i]: combo[v_i] for v_i in range(len(vs))}
            for j in range(W.shape[1]):
                cr[f"comp_{j + 1}"] = float(W[r_i, j])
            coef_rows.append(cr)

    return {
        "variables": vs,
        "contrast": ct,
        "error": None,
        "rows": rows,
        "coef_rows": coef_rows,
        "n_comps": len(c_names),
        "sigma": sigma,
        "df_res": df_res,
        "mu_vec": mu_vec,
    }


def _finalize_anova_contrast_ci(item: dict[str, Any], ci_level: float) -> dict[str, Any]:
    if item.get("error"):
        return item
    df_res = float(item["df_res"])
    sigma = float(item["sigma"])
    mu_vec = item["mu_vec"]
    t_crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df_res))
    out_rows: list[dict[str, Any]] = []
    for r in item["rows"]:
        nr = dict(r)
        est = float(r["estimate"])
        se = float(r["se"])
        w_j = np.asarray(r["w_j"], dtype=np.float64)
        _, _, d_lo, d_hi = eff_size_cohen_d_and_ci(
            est, se, sigma, df_res, w_j, mu_vec, df_res, ci_level, rescale_weights=True
        )
        nr["ci_lo"] = est - t_crit * se
        nr["ci_hi"] = est + t_crit * se
        nr["cohen_d_lo"] = float(d_lo)
        nr["cohen_d_hi"] = float(d_hi)
        out_rows.append(nr)
    return {**item, "rows": out_rows}


@jasp.step(cache="auto")
def _anova_mm_term_step(
    core: dict[str, Any],
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    vars_raw: list[str],
) -> dict[str, Any] | None:
    """Compute marginal means for one term (independent of adjustment, CI level, bootstrap, and siblings)."""
    vs = [v for v in vars_raw if v in core["factor_levels"]]
    if not vs:
        return None
    L_em, combos = _reference_grid_contrasts(
        factor_cols, cov_cols, term_comps, core["factor_levels"], core["cov_means"], vs
    )
    beta = core["beta"]
    cov_beta = core["cov_beta"]
    df_res = float(core["df_res"])
    ests_raw = L_em @ beta
    ses_raw = _quad_se(L_em, core)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_raw = np.where(ses_raw > 0.0, ests_raw / ses_raw, np.nan)
    p_raw = np.where(np.isfinite(t_raw), 2.0 * stats.t.sf(np.abs(t_raw), df=df_res), np.nan)
    return {
        "vars": vs,
        "combos": combos,
        "L_em": L_em,
        "ests_raw": ests_raw,
        "ses_raw": ses_raw,
        "t_raw": t_raw,
        "p_raw": p_raw,
        "df_res": df_res,
    }


def _finalize_anova_mm_term(
    mm_base: dict[str, Any],
    adj_method: str,
    ci_level: float,
    boot_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    vs = mm_base["vars"]
    combos = mm_base["combos"]
    L_em = mm_base["L_em"]
    ests_raw = mm_base["ests_raw"]
    ses_raw = mm_base["ses_raw"]
    t_raw = mm_base["t_raw"]
    p_raw_arr = mm_base["p_raw"]
    df_res = float(mm_base["df_res"])
    m = len(combos)
    if adj_method == "bonferroni":
        t_crit = float(stats.t.ppf(1.0 - (1.0 - ci_level) / (2.0 * m), df=df_res))
    elif adj_method == "sidak":
        adj_conf = ci_level ** (1.0 / m)
        t_crit = float(stats.t.ppf(0.5 + 0.5 * adj_conf, df=df_res))
    else:
        t_crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df_res))
    p_adj_arr = adjust_pvalues(p_raw_arr, adj_method if adj_method in ("bonferroni", "sidak") else "none")

    boot_emms: np.ndarray | None = None
    jack_emms: np.ndarray | None = None
    if boot_bundle is not None and boot_bundle.get("boot_betas") is not None:
        boot_emms = boot_bundle["boot_betas"] @ L_em.T
        if boot_bundle.get("jack_beta") is not None:
            jack_emms = boot_bundle["jack_beta"] @ L_em.T

    rows: list[dict[str, Any]] = []
    for r_idx, combo in enumerate(combos):
        est_hat = float(ests_raw[r_idx])
        se_hat = float(ses_raw[r_idx])
        t_val = float(t_raw[r_idx])
        p_val = float(p_adj_arr[r_idx])
        bias_val: float | None = None
        if boot_emms is not None:
            b_col = boot_emms[:, r_idx]
            j_col = jack_emms[:, r_idx] if jack_emms is not None else None
            est, bias_v, se, ci_lo, ci_hi = bca_ci_summary(
                est_hat, b_col, j_col, conf=ci_level
            )
            bias_val = bias_v
        else:
            est = est_hat
            se = se_hat
            ci_lo = est_hat - t_crit * se_hat
            ci_hi = est_hat + t_crit * se_hat
        row_obj: dict[str, Any] = {v: val for v, val in zip(vs, combo)}
        row_obj.update(
            {
                "lsmean": est,
                "bias": bias_val,
                "se": se,
                "df": df_res,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "t_ratio": t_val,
                "p": p_val,
            }
        )
        rows.append(row_obj)
    return {"vars": vs, "rows": rows}


def _ci_crit_for_corr(
    primary_corr: str, k_fam: int, rank_fam: int, n_pairs: int, df_res: float, ci_level: float
) -> float:
    if primary_corr == "p_tukey":
        return float(stats.studentized_range.ppf(ci_level, max(k_fam, 2), df_res) / math.sqrt(2.0))
    if primary_corr == "p_scheffe":
        rk = max(rank_fam, 1)
        return math.sqrt(float(rk) * float(stats.f.ppf(ci_level, rk, df_res)))
    if primary_corr == "p_bonf":
        return float(stats.t.ppf(1.0 - (1.0 - ci_level) / (2.0 * max(n_pairs, 1)), df=df_res))
    if primary_corr == "p_sidak":
        adj_c = float(ci_level) ** (1.0 / max(n_pairs, 1))
        return float(stats.t.ppf(0.5 + 0.5 * adj_c, df=df_res))
    return float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df_res))


@jasp.step(cache="auto")
def _anova_posthoc_term_step(
    core: dict[str, Any],
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    vars_raw: list[str],
) -> dict[str, Any] | None:
    """Compute pairwise post-hoc statistics for one term (independent of CI/corrections/Dunnett/GH/bootstrap)."""
    vs = [v for v in vars_raw if v in core["factor_levels"]]
    if not vs:
        return None
    L_em, combos = _reference_grid_contrasts(
        factor_cols, cov_cols, term_comps, core["factor_levels"], core["cov_means"], vs
    )
    lbls = [", ".join(c) for c in combos]
    k = len(combos)
    if k < 2:
        return None
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    jasp.check_limit(
        "pairwise comparisons",
        len(pairs),
        500,
        step_id="anova_posthoc",
        title="Post Hoc Comparisons",
    )
    beta = core["beta"]
    cov_beta = core["cov_beta"]
    df_res = float(core["df_res"])
    sigma = float(core["sigma"])

    C_pw = np.vstack([L_em[i] - L_em[j] for i, j in pairs])
    ests_raw = C_pw @ beta
    ses_raw = _quad_se(C_pw, core)
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = np.where(ses_raw > 0.0, ests_raw / ses_raw, np.nan)
    p_raw = np.where(np.isfinite(ts), 2.0 * stats.t.sf(np.abs(ts), df=df_res), np.nan)
    mu_vec = L_em @ beta
    cd_raw = np.empty(len(pairs), dtype=np.float64)
    for p_i, (ii, jj) in enumerate(pairs):
        w_p = np.zeros(k, dtype=np.float64)
        w_p[ii] = 1.0
        w_p[jj] = -1.0
        dv, _, _, _ = eff_size_cohen_d_and_ci(
            float(ests_raw[p_i]), float(ses_raw[p_i]), sigma, df_res, w_p, mu_vec, df_res, 0.95, rescale_weights=False
        )
        cd_raw[p_i] = dv

    rank_c = max(int(orth_basis(C_pw.T).shape[1]), 1)
    p_tukey = np.where(
        np.isfinite(ts),
        stats.studentized_range.sf(np.abs(ts) * math.sqrt(2.0), k, df_res),
        np.nan,
    )
    p_scheffe = np.where(
        np.isfinite(ts),
        stats.f.sf((ts * ts) / float(rank_c), rank_c, df_res),
        np.nan,
    )
    p_bonf = adjust_pvalues(p_raw, "bonferroni")
    p_holm = adjust_pvalues(p_raw, "holm")
    p_sidak = adjust_pvalues(p_raw, "sidak")
    p_fdr = adjust_pvalues(p_raw, "fdr")

    return {
        "vars": vs,
        "combos": combos,
        "levels": lbls,
        "pairs": pairs,
        "k": k,
        "rank_c": rank_c,
        "C_pw": C_pw,
        "ests_raw": ests_raw,
        "ses_raw": ses_raw,
        "ts": ts,
        "cd_raw": cd_raw,
        "p_raw": p_raw,
        "p_tukey": p_tukey,
        "p_scheffe": p_scheffe,
        "p_bonf": p_bonf,
        "p_holm": p_holm,
        "p_sidak": p_sidak,
        "p_fdr": p_fdr,
        "df_res": df_res,
        "sigma": sigma,
        "mu_vec": mu_vec,
    }


@jasp.step(cache="auto")
def _anova_posthoc_cond_term_step(
    core: dict[str, Any],
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    vars_raw: list[str],
) -> list[dict[str, Any]]:
    """Compute conditional post-hoc blocks for one interaction term (independent of CI/corrections/bootstrap)."""
    vs = [v for v in vars_raw if v in core["factor_levels"]]
    if len(vs) < 2:
        return []
    L_em, combos = _reference_grid_contrasts(
        factor_cols, cov_cols, term_comps, core["factor_levels"], core["cov_means"], vs
    )
    k = len(combos)
    if k < 2:
        return []
    beta = core["beta"]
    cov_beta = core["cov_beta"]
    df_res = float(core["df_res"])
    sigma = float(core["sigma"])
    mu_vec = L_em @ beta

    cond_blocks: list[dict[str, Any]] = []
    for focus_pos, focus_var in enumerate(vs):
        other_positions = [p for p in range(len(vs)) if p != focus_pos]
        other_combos = list(
            dict.fromkeys(
                tuple(combos[idx][p] for p in other_positions) for idx in range(k)
            )
        )
        sub_blocks: list[dict[str, Any]] = []
        for oc in other_combos:
            sub_idxs = [
                idx for idx in range(k)
                if tuple(combos[idx][p] for p in other_positions) == oc
            ]
            sub_k = len(sub_idxs)
            if sub_k < 2:
                continue
            sub_pairs = [(a, b) for ii, a in enumerate(sub_idxs) for b in sub_idxs[ii + 1 :]]
            C_sub = np.vstack([L_em[a] - L_em[b] for a, b in sub_pairs])
            s_est_raw = C_sub @ beta
            s_se_raw = _quad_se(C_sub, core)
            with np.errstate(divide="ignore", invalid="ignore"):
                s_t = np.where(s_se_raw > 0.0, s_est_raw / s_se_raw, np.nan)
            s_pr = np.where(np.isfinite(s_t), 2.0 * stats.t.sf(np.abs(s_t), df=df_res), np.nan)
            s_ptuk = np.where(
                np.isfinite(s_t),
                stats.studentized_range.sf(np.abs(s_t) * math.sqrt(2.0), sub_k, df_res),
                np.nan,
            )
            sub_rank = max(sub_k - 1, 1)
            s_psch = np.where(
                np.isfinite(s_t),
                stats.f.sf((s_t * s_t) / float(sub_rank), sub_rank, df_res),
                np.nan,
            )
            s_pbonf = adjust_pvalues(s_pr, "bonferroni")
            s_pholm = adjust_pvalues(s_pr, "holm")
            s_psid = adjust_pvalues(s_pr, "sidak")
            s_pfdr = adjust_pvalues(s_pr, "fdr")
            s_cd_raw = np.empty(len(sub_pairs), dtype=np.float64)
            for r_i, (a, b) in enumerate(sub_pairs):
                w_sub = np.zeros(k, dtype=np.float64)
                w_sub[a] = 1.0
                w_sub[b] = -1.0
                dv, _, _, _ = eff_size_cohen_d_and_ci(
                    float(s_est_raw[r_i]), float(s_se_raw[r_i]), sigma, df_res, w_sub, mu_vec, df_res, 0.95, rescale_weights=False
                )
                s_cd_raw[r_i] = dv
            sub_blocks.append(
                {
                    "cond_lbl": ", ".join(oc),
                    "sub_k": sub_k,
                    "sub_rank": sub_rank,
                    "sub_pairs": sub_pairs,
                    "contrast_a": [combos[a][focus_pos] for a, _ in sub_pairs],
                    "contrast_b": [combos[b][focus_pos] for _, b in sub_pairs],
                    "C_sub": C_sub,
                    "s_est_raw": s_est_raw,
                    "s_se_raw": s_se_raw,
                    "s_t": s_t,
                    "s_cd_raw": s_cd_raw,
                    "s_pr": s_pr,
                    "s_ptuk": s_ptuk,
                    "s_psch": s_psch,
                    "s_pbonf": s_pbonf,
                    "s_pholm": s_pholm,
                    "s_psid": s_psid,
                    "s_pfdr": s_pfdr,
                }
            )
        if sub_blocks:
            cond_blocks.append(
                {
                    "focus_var": focus_var,
                    "k": k,
                    "df_res": df_res,
                    "sigma": sigma,
                    "mu_vec": mu_vec,
                    "sub_blocks": sub_blocks,
                }
            )
    return cond_blocks


def _finalize_anova_posthoc_term(
    ph_base: dict[str, Any],
    ci_level: float,
    primary_corr: str,
    any_corr_enabled: bool,
    boot_bundle: dict[str, Any] | None = None,
    cond_raw: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    k = int(ph_base["k"])
    pairs = ph_base["pairs"]
    lbls = ph_base["levels"]
    rank_c = int(ph_base["rank_c"])
    C_pw = ph_base["C_pw"]
    ests_raw = ph_base["ests_raw"]
    ses_raw = ph_base["ses_raw"]
    ts = ph_base["ts"]
    cd_raw = ph_base["cd_raw"]
    df_res = float(ph_base["df_res"])
    sigma = float(ph_base["sigma"])
    mu_vec = ph_base["mu_vec"]

    boot_beta_arr = boot_bundle["boot_betas"] if boot_bundle is not None else None
    boot_sig_arr = boot_bundle["boot_sigmas"] if boot_bundle is not None else None
    jack_beta = boot_bundle["jack_beta"] if boot_bundle is not None else None
    jack_sigma = boot_bundle["jack_sigma"] if boot_bundle is not None else None

    if boot_beta_arr is not None and boot_sig_arr is not None:
        b_ests = boot_beta_arr @ C_pw.T
        b_cds = b_ests / np.where(boot_sig_arr > 0.0, boot_sig_arr, np.nan)[:, None]
        j_ests = (jack_beta @ C_pw.T) if jack_beta is not None else None
        j_cds = (
            j_ests / np.where(jack_sigma > 0.0, jack_sigma, np.nan)[:, None]
            if (j_ests is not None and jack_sigma is not None)
            else None
        )
        ests = np.empty(len(pairs), dtype=np.float64)
        biases: np.ndarray | None = np.empty(len(pairs), dtype=np.float64)
        ses = np.empty(len(pairs), dtype=np.float64)
        ci_los = np.empty(len(pairs), dtype=np.float64)
        ci_his = np.empty(len(pairs), dtype=np.float64)
        cd_vals = np.empty(len(pairs), dtype=np.float64)
        cd_los = np.empty(len(pairs), dtype=np.float64)
        cd_his = np.empty(len(pairs), dtype=np.float64)
        for p_i in range(len(pairs)):
            med, bias_v, bse, blo, bhi = bca_ci_summary(
                float(ests_raw[p_i]),
                b_ests[:, p_i],
                j_ests[:, p_i] if j_ests is not None else None,
                conf=ci_level,
            )
            ests[p_i], biases[p_i], ses[p_i], ci_los[p_i], ci_his[p_i] = med, bias_v, bse, blo, bhi
            cd_med, _, _, c_lo, c_hi = bca_ci_summary(
                float(cd_raw[p_i]),
                b_cds[:, p_i],
                j_cds[:, p_i] if j_cds is not None else None,
                conf=ci_level,
            )
            cd_vals[p_i], cd_los[p_i], cd_his[p_i] = cd_med, c_lo, c_hi
    else:
        d_ci_lvl = bonferroni_confidence_level(ci_level, k) if any_corr_enabled else ci_level
        cd_los = np.empty(len(pairs), dtype=np.float64)
        cd_his = np.empty(len(pairs), dtype=np.float64)
        for p_i, (ii, jj) in enumerate(pairs):
            w_p = np.zeros(k, dtype=np.float64)
            w_p[ii] = 1.0
            w_p[jj] = -1.0
            _, _, dlo, dhi = eff_size_cohen_d_and_ci(
                float(ests_raw[p_i]),
                float(ses_raw[p_i]),
                sigma,
                df_res,
                w_p,
                mu_vec,
                df_res,
                d_ci_lvl,
                rescale_weights=False,
            )
            cd_los[p_i], cd_his[p_i] = dlo, dhi
        ests = ests_raw
        ses = ses_raw
        biases = None
        crit = _ci_crit_for_corr(primary_corr, k, rank_c, len(pairs), df_res, ci_level)
        ci_los = ests - crit * ses
        ci_his = ests + crit * ses
        cd_vals = cd_raw

    std_rows: list[dict[str, Any]] = []
    for idx, (i, j) in enumerate(pairs):
        std_rows.append(
            {
                "i": i,
                "j": j,
                "contrast_a": lbls[i],
                "contrast_b": lbls[j],
                "estimate": float(ests[idx]),
                "bias": float(biases[idx]) if biases is not None else None,
                "ci_lo": float(ci_los[idx]),
                "ci_hi": float(ci_his[idx]),
                "se": float(ses[idx]),
                "df": df_res,
                "t_ratio": float(ts[idx]),
                "cohen_d": float(cd_vals[idx]),
                "cohen_d_lo": float(cd_los[idx]),
                "cohen_d_hi": float(cd_his[idx]),
                "p_raw": float(ph_base["p_raw"][idx]),
                "p_tukey": float(ph_base["p_tukey"][idx]),
                "p_scheffe": float(ph_base["p_scheffe"][idx]),
                "p_bonf": float(ph_base["p_bonf"][idx]),
                "p_holm": float(ph_base["p_holm"][idx]),
                "p_sidak": float(ph_base["p_sidak"][idx]),
                "p_fdr": float(ph_base["p_fdr"][idx]),
            }
        )

    cond_blocks_out: list[dict[str, Any]] = []
    for cb in (cond_raw or []):
        c_rows: list[dict[str, Any]] = []
        cb_k = int(cb["k"])
        cb_df = float(cb["df_res"])
        cb_sig = float(cb["sigma"])
        cb_mu = cb["mu_vec"]
        for sb in cb["sub_blocks"]:
            sub_k = int(sb["sub_k"])
            sub_rank = int(sb["sub_rank"])
            sub_pairs = sb["sub_pairs"]
            C_sub = sb["C_sub"]
            s_est_raw = sb["s_est_raw"]
            s_se_raw = sb["s_se_raw"]
            s_t = sb["s_t"]
            s_cd_raw = sb["s_cd_raw"]
            s_d_ci_lvl = bonferroni_confidence_level(ci_level, sub_k) if any_corr_enabled else ci_level
            s_qc = _ci_crit_for_corr(primary_corr, sub_k, sub_rank, len(sub_pairs), cb_df, ci_level)
            if boot_beta_arr is not None and boot_sig_arr is not None:
                sb_ests = boot_beta_arr @ C_sub.T
                sb_cds = sb_ests / np.where(boot_sig_arr > 0.0, boot_sig_arr, np.nan)[:, None]
                sj_ests = (jack_beta @ C_sub.T) if jack_beta is not None else None
                sj_cds = (
                    sj_ests / np.where(jack_sigma > 0.0, jack_sigma, np.nan)[:, None]
                    if (sj_ests is not None and jack_sigma is not None)
                    else None
                )
            for r_i, (a, b) in enumerate(sub_pairs):
                if boot_beta_arr is not None and boot_sig_arr is not None:
                    est_v, bias_v, se_v, lo_v, hi_v = bca_ci_summary(
                        float(s_est_raw[r_i]),
                        sb_ests[:, r_i],
                        sj_ests[:, r_i] if sj_ests is not None else None,
                        conf=ci_level,
                    )
                    cd_v, _, _, cd_lo_v, cd_hi_v = bca_ci_summary(
                        float(s_cd_raw[r_i]),
                        sb_cds[:, r_i],
                        sj_cds[:, r_i] if sj_cds is not None else None,
                        conf=ci_level,
                    )
                else:
                    w_sub = np.zeros(cb_k, dtype=np.float64)
                    w_sub[a] = 1.0
                    w_sub[b] = -1.0
                    _, _, cd_lo_v, cd_hi_v = eff_size_cohen_d_and_ci(
                        float(s_est_raw[r_i]),
                        float(s_se_raw[r_i]),
                        cb_sig,
                        cb_df,
                        w_sub,
                        cb_mu,
                        cb_df,
                        s_d_ci_lvl,
                        rescale_weights=False,
                    )
                    est_v = float(s_est_raw[r_i])
                    bias_v = None
                    se_v = float(s_se_raw[r_i])
                    lo_v = est_v - s_qc * se_v
                    hi_v = est_v + s_qc * se_v
                    cd_v = float(s_cd_raw[r_i])
                c_rows.append(
                    {
                        "condition": sb["cond_lbl"],
                        "contrast_a": sb["contrast_a"][r_i],
                        "contrast_b": sb["contrast_b"][r_i],
                        "estimate": est_v,
                        "bias": bias_v,
                        "ci_lo": lo_v,
                        "ci_hi": hi_v,
                        "se": se_v,
                        "df": cb_df,
                        "t_ratio": float(s_t[r_i]),
                        "cohen_d": cd_v,
                        "cohen_d_lo": float(cd_lo_v),
                        "cohen_d_hi": float(cd_hi_v),
                        "p_raw": float(sb["s_pr"][r_i]),
                        "p_tukey": float(sb["s_ptuk"][r_i]),
                        "p_scheffe": float(sb["s_psch"][r_i]),
                        "p_bonf": float(sb["s_pbonf"][r_i]),
                        "p_holm": float(sb["s_pholm"][r_i]),
                        "p_sidak": float(sb["s_psid"][r_i]),
                        "p_fdr": float(sb["s_pfdr"][r_i]),
                    }
                )
        if c_rows:
            cond_blocks_out.append({"focus_var": cb["focus_var"], "rows": c_rows})

    return {
        "vars": ph_base["vars"],
        "levels": lbls,
        "pairs": pairs,
        "standard": std_rows,
        "conditional": cond_blocks_out,
    }


@jasp.step(cache="auto")
def _anova_dunnett_factor_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    dv: str,
) -> dict[str, Any] | None:
    """One-way Dunnett base stats for one factor (independent of CI level and sibling factors)."""
    fit1 = _fit_linear_model_and_ss(df_sub, dep_col, [dv], [], [[dv]], "type3", compute_ss=False)
    L1, c1 = _reference_grid_contrasts(
        [dv], [], [[dv]], fit1["factor_levels"], fit1["cov_means"], [dv]
    )
    k1 = len(c1)
    if k1 < 2:
        return None
    lv1 = [c[0] for c in c1]
    C_dn = np.vstack([L1[i] - L1[0] for i in range(1, k1)])
    C_dn_s = C_dn / fit1["col_scales"][None, :]
    cov_dn_s = C_dn_s @ fit1["cov_beta_s"] @ C_dn_s.T
    sd_dn_s = np.sqrt(np.maximum(np.diag(cov_dn_s), 1e-300))
    corr_dn = cov_dn_s / np.outer(sd_dn_s, sd_dn_s)
    sd_dn = sd_dn_s * float(fit1["y_scale"])
    est_dn = C_dn @ fit1["beta"]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_dn = np.where(sd_dn > 0.0, est_dn / sd_dn, np.nan)
    return {
        "var": dv,
        "comparisons": [f"{lv1[i]} - {lv1[0]}" for i in range(1, k1)],
        "est_dn": est_dn,
        "sd_dn": sd_dn,
        "t_dn": t_dn,
        "corr_dn": corr_dn,
        "df_res": float(fit1["df_res"]),
    }


def _finalize_dunnett_ci(dn_base: dict[str, Any], ci_level: float) -> dict[str, Any]:
    est_dn = dn_base["est_dn"]
    sd_dn = dn_base["sd_dn"]
    t_dn = dn_base["t_dn"]
    p_dn, crit_dn = dunnett_two_sided_p_and_crit(
        t_dn, dn_base["corr_dn"], float(dn_base["df_res"]), ci_level=ci_level
    )
    return {
        "var": dn_base["var"],
        "rows": [
            {
                "comparison": comp,
                "estimate": float(est_dn[idx]),
                "se": float(sd_dn[idx]),
                "t_ratio": float(t_dn[idx]),
                "p_dunnet": float(p_dn[idx]),
                "ci_lo": float(est_dn[idx] - crit_dn * sd_dn[idx]),
                "ci_hi": float(est_dn[idx] + crit_dn * sd_dn[idx]),
            }
            for idx, comp in enumerate(dn_base["comparisons"])
        ],
    }


@jasp.step(cache="auto")
def _anova_games_factor_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    gv: str,
) -> dict[str, Any] | None:
    """One-way Games-Howell base stats for one factor (independent of CI level and sibling factors)."""
    y_arr = np.asarray(df_sub.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    col_s = df_sub.get_column(gv)
    g_arr = col_s.cast(pl.String).to_numpy()
    lvls_g = jasp.factor_levels(col_s)
    kg = len(lvls_g)
    if kg < 2:
        return None
    g_rows: list[dict[str, Any]] = []
    for i in range(kg):
        for j in range(i + 1, kg):
            yi = y_arr[g_arr == lvls_g[i]]
            yj = y_arr[g_arr == lvls_g[j]]
            ni, nj = len(yi), len(yj)
            if ni < 2 or nj < 2:
                continue
            mi, mj = float(np.mean(yi)), float(np.mean(yj))
            si, sj = safe_std(yi, ddof=1), safe_std(yj, ddof=1)
            sei = si / math.sqrt(ni) if math.isfinite(si) else float("nan")
            sej = sj / math.sqrt(nj) if math.isfinite(sj) else float("nan")
            se_ij = math.hypot(sei, sej) if (math.isfinite(sei) and math.isfinite(sej)) else float("nan")
            diff_ij = mi - mj
            if math.isfinite(se_ij) and se_ij > 0.0:
                a_r = sei / se_ij
                b_r = sej / se_ij
                v_den = (a_r**4) / (ni - 1) + (b_r**4) / (nj - 1)
                df_ij = 1.0 / v_den if v_den > 0.0 else float("nan")
                t_ij = diff_ij / se_ij
            else:
                df_ij = float("nan")
                t_ij = float("nan")
            q_ij = abs(t_ij) * math.sqrt(2.0) if math.isfinite(t_ij) else float("nan")
            p_ij = (
                float(stats.studentized_range.sf(q_ij, kg, df_ij))
                if (math.isfinite(q_ij) and math.isfinite(df_ij))
                else float("nan")
            )
            g_rows.append(
                {
                    "contrast_a": lvls_g[i],
                    "contrast_b": lvls_g[j],
                    "estimate": diff_ij,
                    "se": se_ij,
                    "df": df_ij,
                    "t_ratio": t_ij,
                    "p_tukey": p_ij,
                }
            )
    if not g_rows:
        return None
    return {"var": gv, "kg": kg, "rows": g_rows}


def _finalize_games_ci(gh_base: dict[str, Any], ci_level: float) -> dict[str, Any]:
    kg = int(gh_base["kg"])
    out_rows: list[dict[str, Any]] = []
    for r in gh_base["rows"]:
        df_ij = float(r["df"])
        diff_ij = float(r["estimate"])
        se_ij = float(r["se"])
        q_cr = (
            float(stats.studentized_range.ppf(ci_level, kg, df_ij) / math.sqrt(2.0))
            if math.isfinite(df_ij)
            else float("nan")
        )
        out_rows.append(
            {
                **r,
                "ci_lo": diff_ij - q_cr * se_ij if math.isfinite(q_cr) else float("nan"),
                "ci_hi": diff_ij + q_cr * se_ij if math.isfinite(q_cr) else float("nan"),
            }
        )
    return {"var": gh_base["var"], "rows": out_rows}


@jasp.step(cache="auto")
def _anova_simple_effects_step(
    df: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    sum_of_squares: str,
    wls_col: str,
    full_ms: float,
    full_df: float,
    full_factor_levels: dict[str, list[str]],
    simple_factor: str,
    mod1: str,
    mod2: str,
) -> dict[str, Any]:
    mods = [mod1] + ([mod2] if mod2 else [])
    lvls_all = {m: full_factor_levels[m] for m in mods if m in full_factor_levels}
    expected_sf_k = len(full_factor_levels.get(simple_factor, []))
    red_terms = [t for t in term_comps if not any(c in mods for c in t)]
    if not red_terms:
        red_terms = [[simple_factor]]
    red_facs = [f for f in factor_cols if f not in mods]
    red_covs = [c for c in cov_cols if c not in mods]

    rows: list[dict[str, Any]] = []
    missing_cells = False
    for combo in itertools.product(*(lvls_all[m] for m in mods)):
        mask = pl.all_horizontal([pl.col(m).cast(pl.String) == lv for m, lv in zip(mods, combo)])
        sub_df = df.filter(mask)
        row_obj: dict[str, Any] = {"mod1": combo[0]}
        if len(mods) == 2:
            row_obj["mod2"] = combo[1]
        n_lvls = sub_df.get_column(simple_factor).cast(pl.String).n_unique() if sub_df.height else 0
        if sub_df.height < 2 or n_lvls < expected_sf_k or n_lvls < 2:
            missing_cells = True
            row_obj.update(
                {
                    "sum_sq": float("nan"),
                    "df": float("nan"),
                    "mean_sq": float("nan"),
                    "f_val": float("nan"),
                    "p": float("nan"),
                    "partial_eta": float("nan"),
                    "partial_omega": float("nan"),
                }
            )
        else:
            sfit = _fit_linear_model_and_ss(
                sub_df,
                dep_col,
                red_facs,
                red_covs,
                red_terms,
                sum_of_squares,
                wls_col=wls_col,
                allow_zero_df_res=True,
            )
            target_canon = term_key_canon([simple_factor])
            hit = next(
                (r for r in sfit["term_rows"] if term_key_canon(r["term"]) == target_canon),
                None,
            )
            if hit is None:
                missing_cells = True
                row_obj.update(
                    {
                        "sum_sq": float("nan"),
                        "df": float("nan"),
                        "mean_sq": float("nan"),
                        "f_val": float("nan"),
                        "p": float("nan"),
                        "partial_eta": float("nan"),
                        "partial_omega": float("nan"),
                    }
                )
            else:
                ss = float(hit["sum_sq"])
                d1 = float(hit["df"])
                ms = float(hit["mean_sq"])
                fv = ms / full_ms if full_ms > 0.0 else float("nan")
                pv = float(stats.f.sf(fv, d1, full_df)) if math.isfinite(fv) else float("nan")
                p_eta = (fv * d1) / (fv * d1 + full_df) if math.isfinite(fv) else float("nan")
                p_omg = (
                    max((d1 * (fv - 1.0)) / (d1 * (fv - 1.0) + full_df + d1 + 1.0), 0.0)
                    if math.isfinite(fv)
                    else float("nan")
                )
                row_obj.update(
                    {
                        "sum_sq": ss,
                        "df": d1,
                        "mean_sq": ms,
                        "f_val": fv,
                        "p": pv,
                        "partial_eta": p_eta,
                        "partial_omega": p_omg,
                    }
                )
        rows.append(row_obj)
    return {"rows": rows, "missing_cells": missing_cells, "full_df": float(full_df)}


def _finalize_simple_effects_ci(se_res: dict[str, Any], ci_level: float) -> list[dict[str, Any]]:
    full_df = float(se_res["full_df"])
    out: list[dict[str, Any]] = []
    for r in se_res["rows"]:
        fv = float(r["f_val"])
        d1 = float(r["df"])
        if math.isfinite(fv) and math.isfinite(d1):
            pe_lo, pe_hi = partial_eta_ci_from_f(fv, d1, full_df, ci_level)
            po_lo, po_hi = partial_omega_ci_from_f(fv, d1, full_df, ci_level)
        else:
            pe_lo = pe_hi = po_lo = po_hi = float("nan")
        out.append(
            {
                **r,
                "partial_eta_lo": pe_lo,
                "partial_eta_hi": pe_hi,
                "partial_omega_lo": po_lo,
                "partial_omega_hi": po_hi,
            }
        )
    return out


@jasp.step(cache="auto")
def _anova_kruskal_factor_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    fac: str,
) -> dict[str, Any] | None:
    """Kruskal-Wallis test for a single factor (independent of Dunn, CIs, and sibling factors)."""
    if fac not in df_sub.columns:
        return None
    y = np.asarray(df_sub.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    n = len(y)
    col_s = df_sub.get_column(fac)
    g_arr = col_s.cast(pl.String).to_numpy()
    lvls = jasp.factor_levels(col_s)
    k = len(lvls)
    if k < 2:
        return None
    groups = [y[g_arr == lv] for lv in lvls]
    res = stats.kruskal(*groups)
    H = float(res.statistic)
    df_k = k - 1
    eps_sq = H * (n + 1.0) / (n * n - 1.0) if n > 1 else float("nan")
    eta_sq = max((H - k + 1.0) / (n - k), 0.0) if n > k else float("nan")
    return {
        "factor": fac,
        "statistic": H,
        "df": df_k,
        "p": float(res.pvalue),
        "epsilon_sq": eps_sq,
        "eta_sq": eta_sq,
    }


@jasp.step(cache="always")
def _anova_kruskal_boot_draws_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    fac: str,
    n_boot: int = 1000,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded deterministic bootstrap draws for KW rank epsilon² & rank eta² (`cache="always"`)."""
    y = np.asarray(df_sub.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    n = len(y)
    col_s = df_sub.get_column(fac)
    g_arr = col_s.cast(pl.String).to_numpy()
    lvls = jasp.factor_levels(col_s)
    k = len(lvls)
    if n < 3 or k < 2:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    lv_map = {lv: i for i, lv in enumerate(lvls)}
    g_codes = np.array([lv_map[str(v)] for v in g_arr], dtype=np.int64)
    rng = np.random.default_rng(seed)
    epsi_draws = np.empty(n_boot, dtype=np.float64)
    eta_draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        _, epsi_b, eta_b = kruskal_wallis_stat(y[idx], g_codes[idx], k)
        epsi_draws[b] = epsi_b
        eta_draws[b] = eta_b
    return epsi_draws, eta_draws


@jasp.step(cache="auto")
def _anova_dunn_factor_step(
    df_sub: pl.DataFrame,
    dep_col: str,
    fac: str,
) -> dict[str, Any] | None:
    """Dunn's pairwise post-hoc comparisons for a single factor."""
    if fac not in df_sub.columns:
        return None
    y = np.asarray(df_sub.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
    n = len(y)
    col_s = df_sub.get_column(fac)
    g_arr = col_s.cast(pl.String).to_numpy()
    lvls = jasp.factor_levels(col_s)
    k = len(lvls)
    if k < 2:
        return None
    ranks = stats.rankdata(y, method="average")
    _, counts = np.unique(ranks, return_counts=True)
    tie_corr = float(np.sum(counts**3 - counts)) / (12.0 * max(n - 1, 1))
    base_var = n * (n + 1.0) / 12.0 - tie_corr
    ns_g = [int(np.sum(g_arr == lv)) for lv in lvls]
    rm_g = [float(np.mean(ranks[g_arr == lv])) for lv in lvls]
    pair_rows: list[dict[str, Any]] = []
    p_raw_list: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            se = math.sqrt(max(base_var * (1.0 / ns_g[i] + 1.0 / ns_g[j]), 0.0))
            z_val = (rm_g[i] - rm_g[j]) / se if se > 0.0 else float("nan")
            pv = float(2.0 * stats.norm.sf(abs(z_val))) if math.isfinite(z_val) else float("nan")
            rbs = mann_whitney_rank_biserial(y[g_arr == lvls[i]], y[g_arr == lvls[j]])
            p_raw_list.append(pv)
            pair_rows.append(
                {
                    "comparison": f"{lvls[i]} - {lvls[j]}",
                    "z": z_val,
                    "w_i": rm_g[i],
                    "w_j": rm_g[j],
                    "rbs": rbs,
                    "p": pv,
                }
            )
    p_arr = np.array(p_raw_list, dtype=np.float64)
    p_bonf = adjust_pvalues(p_arr, "bonferroni")
    p_holm = adjust_pvalues(p_arr, "holm")
    for idx, r in enumerate(pair_rows):
        r["p_bonf"] = float(p_bonf[idx])
        r["p_holm"] = float(p_holm[idx])
    return {"factor": fac, "rows": pair_rows}


# ── Shared ANOVA / ANCOVA Runner ─────────────────────────────────────────────


def _run_anova_ancova(
    data: jasp.Dataset, opts: _AnovaBaseOptions, *, is_ancova: bool
) -> jasp.Report:
    report = jasp.Report()
    label = "ANCOVA" if is_ancova else "ANOVA"
    covs = list(opts.covariates) if isinstance(opts, AncovaOptions) else []
    all_facs = list(dict.fromkeys([*opts.fixedFactors, *opts.randomFactors]))

    if not opts.dependent or (not all_facs and not covs):
        report.callout(
            "hint",
            f"Assign a Dependent Variable and at least one Fixed Factor to run {label}.",
            level="info",
            title=label,
        )
        return report

    terms_parsed = opts.modelTerms or default_model_terms(all_facs, covs)
    term_comps = sorted([t.components for t in terms_parsed], key=len)
    if not term_comps:
        raise ValueError("At least one model term is required.")

    dep_col = opts.dependent
    wls_col = opts.wlsWeights or ""
    req_cols = list(
        dict.fromkeys(
            [dep_col, *all_facs, *covs, *([wls_col] if wls_col else [])]
        )
    )
    display_map = build_display_map(data, req_cols)
    dep_disp = display_map.get(dep_col, jg.decode_label(dep_col))

    sub = data.select(req_cols)
    raw_df = sub.to_polars()
    raw_rids = sub.base_row_ids()
    if raw_rids is None or len(raw_rids) != raw_df.height:
        raw_rids = list(range(raw_df.height))

    # Build listwise validity mask matching Classic JASP
    valid_exprs: list[pl.Expr] = [
        pl.col(dep_col).cast(pl.Float64).is_finite()
    ]
    for cv in covs:
        valid_exprs.append(pl.col(cv).cast(pl.Float64).is_finite())
    if wls_col:
        w_e = pl.col(wls_col).cast(pl.Float64)
        valid_exprs.append(w_e.is_finite() & (w_e > 0.0))
    for fv in all_facs:
        valid_exprs.append(pl.col(fv).is_not_null())

    mask_series = raw_df.select(pl.all_horizontal(valid_exprs).alias("__ok")).get_column("__ok")
    ok_list = mask_series.to_list()
    df_clean = raw_df.filter(mask_series)
    rids_clean = [int(rid) for rid, ok in zip(raw_rids, ok_list) if ok]

    if df_clean.height < 3:
        raise ValueError("Not enough complete observations to fit the model.")

    for fv in all_facs:
        if df_clean.get_column(fv).cast(pl.String).n_unique() < 2:
            opt_name = "fixedFactors" if fv in opts.fixedFactors else "randomFactors"
            disp_fv = display_map.get(fv, fv)
            raise jasp.OptionValidationError(
                f"Factor '{disp_fv}' must have at least 2 observed levels.",
                option=opt_name,
                variable=disp_fv,
                code="min_levels",
            )

    want_brown = (not is_ancova) and opts.homogeneityCorrectionBrown
    want_welch = (not is_ancova) and opts.homogeneityCorrectionWelch
    want_none = opts.homogeneityCorrectionNone or (not want_brown and not want_welch)
    if (want_brown or want_welch) and len(term_comps) > 1:
        raise ValueError(
            "The Brown-Forsythe and Welch corrections are only available for one-way ANOVA."
        )

    core = _anova_core_step(
        df_clean,
        dep_col,
        opts.fixedFactors,
        opts.randomFactors,
        covs,
        term_comps,
        opts.sumOfSquares,
        wls_col,
    )
    anova_blocks: list[tuple[str, list[dict[str, Any]], float]] = []
    if want_none:
        anova_blocks.append(("None", core["term_rows"], float(core["df_res"])))
    welch_zero_var_factor: str | None = None
    welch_zero_var_levels: list[str] = []
    if (want_brown or want_welch) and len(term_comps) == 1 and len(term_comps[0]) == 1:
        f_col_ow = term_comps[0][0]
        if f_col_ow in all_facs:
            df_ow = df_clean.select([dep_col, f_col_ow])
            lvls_ow = core["factor_levels"][f_col_ow]
            base_row_ow = core["term_rows"][0]
            if want_brown:
                anova_blocks.append(
                    _anova_brown_forsythe_step(df_ow, dep_col, f_col_ow, lvls_ow, base_row_ow)
                )
            if want_welch:
                w_blk, welch_zero_var_factor, welch_zero_var_levels = _anova_welch_step(
                    df_ow, dep_col, f_col_ow, lvls_ow, base_row_ow
                )
                anova_blocks.append(w_blk)

    # ── 1. Main ANOVA / ANCOVA Table ────────────────────────────────────────
    show_corr = (not is_ancova) and (want_brown or want_welch)
    es_ci_lvl = opts.effectSizeCiLevel
    es_pct = int(round(es_ci_lvl * 100))

    cols: list[jasp.TableColumn] = []
    if show_corr:
        cols.append(
            jasp.TableColumn(
                key="correction", label="Homogeneity Correction", type="string", combineAbove=True
            )
        )
    cols.extend(
        [
            jasp.TableColumn(key="cases", label="Cases", type="string"),
            jasp.TableColumn(key="sum_sq", label="Sum of Squares", type="number"),
            jasp.TableColumn(
                key="df", label="df", type="number" if show_corr else "int"
            ),
            jasp.TableColumn(key="mean_sq", label="Mean Square", type="number"),
            jasp.TableColumn(key="f_val", label="F", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
    )
    if opts.vovkSellke:
        cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
    if opts.effectSizeEstimates:
        if opts.effectSizeEtaSquared:
            cols.append(jasp.TableColumn(key="eta", label="η²", type="number"))
            if opts.effectSizeCi:
                cols.extend(
                    [
                        jasp.TableColumn(
                            key="eta_lo", label=f"{es_pct}% CI Lower (η²)", type="number"
                        ),
                        jasp.TableColumn(
                            key="eta_hi", label=f"{es_pct}% CI Upper (η²)", type="number"
                        ),
                    ]
                )
        if opts.effectSizePartialEtaSquared:
            cols.append(jasp.TableColumn(key="partial_eta", label="η²ₚ", type="number"))
            if opts.effectSizeCi:
                cols.extend(
                    [
                        jasp.TableColumn(
                            key="partial_eta_lo",
                            label=f"{es_pct}% CI Lower (η²ₚ)",
                            type="number",
                        ),
                        jasp.TableColumn(
                            key="partial_eta_hi",
                            label=f"{es_pct}% CI Upper (η²ₚ)",
                            type="number",
                        ),
                    ]
                )
        if opts.effectSizeOmegaSquared:
            cols.append(jasp.TableColumn(key="omega", label="ω²", type="number"))
            if opts.effectSizeCi:
                cols.extend(
                    [
                        jasp.TableColumn(
                            key="omega_lo", label=f"{es_pct}% CI Lower (ω²)", type="number"
                        ),
                        jasp.TableColumn(
                            key="omega_hi", label=f"{es_pct}% CI Upper (ω²)", type="number"
                        ),
                    ]
                )
        if opts.effectSizePartialOmegaSquared:
            cols.append(
                jasp.TableColumn(key="partial_omega", label="ω²ₚ", type="number")
            )
            if opts.effectSizeCi:
                cols.extend(
                    [
                        jasp.TableColumn(
                            key="partial_omega_lo",
                            label=f"{es_pct}% CI Lower (ω²ₚ)",
                            type="number",
                        ),
                        jasp.TableColumn(
                            key="partial_omega_hi",
                            label=f"{es_pct}% CI Upper (ω²ₚ)",
                            type="number",
                        ),
                    ]
                )
        if opts.effectSizeGeneralEtaSquared:
            cols.append(jasp.TableColumn(key="gen_eta", label="η²G", type="number"))

    keep_keys = [c.key for c in cols]
    anova_rows: list[dict[str, Any]] = []
    for corr_name, block_rows, block_df_res in anova_blocks:
        enriched = _enrich_table_with_effect_sizes(
            block_rows,
            core["ss_res"],
            block_df_res,
            core["ms_res"],
            core["n_obs"],
            es_ci_lvl,
            compute_ci=opts.effectSizeEstimates and opts.effectSizeCi,
            ss_res_s=core.get("ss_res_s"),
            ms_res_s=core.get("ms_res_s"),
        )
        for idx, r in enumerate(enriched):
            row = {
                "correction": corr_name if idx == 0 else "",
                "cases": term_display_str(r["term"], display_map),
                **r,
            }
            anova_rows.append(sanitize_row({k: row.get(k) for k in keep_keys}))
        res_ms_b = (
            core["ss_res"] / block_df_res if block_df_res > 0.0 else float("nan")
        )
        res_row = {
            "correction": "",
            "cases": "Residuals",
            "sum_sq": core["ss_res"],
            "df": block_df_res if show_corr else int(round(block_df_res)),
            "mean_sq": res_ms_b,
            "f_val": None,
            "p": None,
            "mpr": None,
            "eta": None,
            "eta_lo": None,
            "eta_hi": None,
            "partial_eta": None,
            "partial_eta_lo": None,
            "partial_eta_hi": None,
            "omega": None,
            "omega_lo": None,
            "omega_hi": None,
            "partial_omega": None,
            "partial_omega_lo": None,
            "partial_omega_hi": None,
            "gen_eta": None,
        }
        anova_rows.append(sanitize_row({k: res_row.get(k) for k in keep_keys}))

    ss_roman = {"type1": "I", "type2": "II", "type3": "III"}[opts.sumOfSquares]
    anova_fns = [jasp.Footnote(id="fn_ss", text=f"Type {ss_roman} Sum of Squares")]
    if welch_zero_var_levels and welch_zero_var_factor is not None:
        wf_disp = display_map.get(
            welch_zero_var_factor, jg.decode_label(welch_zero_var_factor)
        )
        lv_str = ", ".join(welch_zero_var_levels)
        anova_fns.append(
            jasp.Footnote(
                id="fn_welch_zv",
                text=(
                    f"The Welch correction could not be computed because '{dep_disp}' "
                    f"has zero variance after grouping on the following level(s) of '{wf_disp}': {lv_str}"
                ),
            )
        )
    report.table(
        "anova",
        f"{label} - {dep_disp}",
        columns=cols,
        rows=anova_rows,
        footnotes=anova_fns,
    )

    # ── 2. Descriptives ─────────────────────────────────────────────────────
    if opts.descriptives and opts.fixedFactors:
        y_arr = np.asarray(
            df_clean.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64
        )
        d_raw = compute_grouped_descriptives(
            y_arr, df_clean, opts.fixedFactors, core["factor_levels"]
        )
        d_cols = [
            jasp.TableColumn(
                key=fn,
                label=display_map.get(fn, jg.decode_label(fn)),
                type="string",
                combineAbove=(i < len(opts.fixedFactors) - 1),
            )
            for i, fn in enumerate(opts.fixedFactors)
        ] + [
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="se", label="SE", type="number"),
            jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
        ]
        dk = [c.key for c in d_cols]
        report.table(
            "descriptives",
            f"Descriptives - {dep_disp}",
            columns=d_cols,
            rows=[sanitize_row({k: r.get(k) for k in dk}) for r in d_raw],
        )

    # ── 3. Assumptions: Levene's & Factor-Covariate Independence ────────────
    if opts.homogeneityTests and opts.fixedFactors:
        lv_res = _anova_levene_step(
            df_clean.select(list(opts.fixedFactors)),
            core["raw_residuals"],
            opts.fixedFactors,
        )
        if lv_res is not None:
            lv = dict(lv_res)
        lv_cols = [
            jasp.TableColumn(key="f_val", label="F", type="number"),
            jasp.TableColumn(key="df1", label="df1", type="number"),
            jasp.TableColumn(key="df2", label="df2", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
        if opts.vovkSellke:
            lv_cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
            lv["mpr"] = vovk_sellke_mpr(lv["p"])
        report.table(
            "assumptions/levene",
            "Test for Equality of Variances (Levene's)",
            columns=lv_cols,
            rows=[sanitize_row(lv)],
        )

    if (
        isinstance(opts, AncovaOptions)
        and opts.factorCovariateIndependenceCheck
        and covs
        and opts.fixedFactors
    ):
        for cv in covs:
            cv_disp = display_map.get(cv, jg.decode_label(cv))
            c_fit = _anova_independence_step(
                df_clean, cv, opts.fixedFactors, opts.sumOfSquares, wls_col
            )
            ind_cols = [
                jasp.TableColumn(key="cases", label="Cases", type="string"),
                jasp.TableColumn(key="sum_sq", label="Sum of Squares", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="mean_sq", label="Mean Square", type="number"),
                jasp.TableColumn(key="f_val", label="F", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
            ind_rows = [
                sanitize_row(
                    {
                        "cases": term_display_str(r["term"], display_map),
                        "sum_sq": r["sum_sq"],
                        "df": int(round(r["df"])),
                        "mean_sq": r["mean_sq"],
                        "f_val": r["f_val"],
                        "p": r["p"],
                    }
                )
                for r in c_fit["term_rows"]
            ]
            ind_rows.append(
                sanitize_row(
                    {
                        "cases": "Residuals",
                        "sum_sq": c_fit["ss_res"],
                        "df": int(round(c_fit["df_res"])),
                        "mean_sq": c_fit["ms_res"],
                        "f_val": None,
                        "p": None,
                    }
                )
            )
            report.table(
                f"assumptions/independence_{clean_slug(cv)}",
                f"Factor-Covariate Independence Check - {cv_disp}",
                columns=ind_cols,
                rows=ind_rows,
            )

    # ── 4. Contrasts ────────────────────────────────────────────────────────
    contrasts_spec = [
        {"variable": c.variable, "contrast": c.contrast}
        for c in opts.contrasts
        if c.variable and c.contrast != "none"
    ]
    if contrasts_spec:
        c_res: list[dict[str, Any]] = []
        for cs in contrasts_spec:
            vs_raw = cs["variable"]
            vs_c = [str(v) for v in vs_raw] if isinstance(vs_raw, (list, tuple)) else [str(vs_raw)]
            ct_c = str(cs["contrast"])
            matched_custom = (
                [
                    e
                    for e in opts.customContrasts
                    if len(coerce_components(e.get("value"))) == len(vs_c)
                    and set(coerce_components(e.get("value"))) == set(vs_c)
                ]
                if ct_c == "custom"
                else []
            )
            c_item = _anova_contrast_item_step(
                core,
                all_facs,
                covs,
                term_comps,
                vs_c,
                ct_c,
                matched_custom,
            )
            if c_item is not None:
                c_res.append(_finalize_anova_contrast_ci(c_item, opts.contrastCiLevel))
        cpct = int(round(opts.contrastCiLevel * 100))
        for item in c_res:
            vs = item["variables"]
            v_disp = term_display_str(vs, display_map)
            v_slug = "_".join(clean_slug(v) for v in vs)
            ct_name = item["contrast"][0].upper() + item["contrast"][1:]
            tbl_id = f"contrasts/{item['contrast']}_{v_slug}"
            if item.get("error"):
                report.callout(
                    f"{tbl_id}_error",
                    f"{ct_name} Contrast - {v_disp}: {item['error']}",
                    level="warning",
                )
                continue

            c_cols = [
                jasp.TableColumn(key="comparison", label="Comparison", type="string"),
                jasp.TableColumn(key="estimate", label="Estimate", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="df", label="df", type="number"),
                jasp.TableColumn(key="t_ratio", label="t", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
            if opts.contrastCi:
                c_cols.extend(
                    [
                        jasp.TableColumn(key="ci_lo", label=f"{cpct}% CI Lower", type="number"),
                        jasp.TableColumn(key="ci_hi", label=f"{cpct}% CI Upper", type="number"),
                    ]
                )
            if opts.contrastEffectSize:
                c_cols.append(jasp.TableColumn(key="cohen_d", label="Cohen's d", type="number"))
                if opts.contrastCi:
                    c_cols.extend(
                        [
                            jasp.TableColumn(
                                key="cohen_d_lo",
                                label=f"{cpct}% CI Lower (Cohen's d)",
                                type="number",
                            ),
                            jasp.TableColumn(
                                key="cohen_d_hi",
                                label=f"{cpct}% CI Upper (Cohen's d)",
                                type="number",
                            ),
                        ]
                    )
            ck = [c.key for c in c_cols]
            c_notes = (
                [
                    "Cohen's d is based on contrast weights rescaled so that the absolute weights sum to 2; "
                    "it is therefore not affected by the scale of the specified weights."
                ]
                if opts.contrastEffectSize
                else []
            )
            report.table(
                tbl_id,
                f"{ct_name} Contrast - {v_disp}",
                columns=c_cols,
                rows=[sanitize_row({k: r.get(k) for k in ck}) for r in item["rows"]],
                footnotes=make_footnotes(c_notes, f"fn_c_{clean_slug(tbl_id)}"),
            )
            if item.get("coef_rows"):
                coef_cols = [
                    jasp.TableColumn(
                        key=v,
                        label=display_map.get(v, jg.decode_label(v)),
                        type="string",
                        combineAbove=(vi < len(vs) - 1),
                    )
                    for vi, v in enumerate(vs)
                ] + [
                    jasp.TableColumn(
                        key=f"comp_{j + 1}",
                        label=f"Comparison {j + 1}",
                        type="number",
                    )
                    for j in range(item["n_comps"])
                ]
                report.table(
                    f"{tbl_id}_coefficients",
                    f"{ct_name} Contrast Coefficients - {v_disp}",
                    columns=coef_cols,
                    rows=[sanitize_row(cr) for cr in item["coef_rows"]],
                )

    # ── 5. Post Hoc Comparisons ─────────────────────────────────────────────
    if opts.postHocTerms:
        corr_specs = [
            (opts.postHocCorrectionTukey, "p_tukey", "p_tukey"),
            (opts.postHocCorrectionScheffe, "p_scheffe", "p_scheffe"),
            (opts.postHocCorrectionBonferroni, "p_bonf", "p_bonf"),
            (opts.postHocCorrectionHolm, "p_holm", "p_holm"),
            (opts.postHocCorrectionSidak, "p_sidak", "p_sidak"),
            (opts.postHocCorrectionFdr, "p_fdr", "p_fdr"),
        ]
        active_pkeys = [key for enabled, key, _ in corr_specs if enabled]
        primary_pkey = active_pkeys[0] if active_pkeys else "p_raw"
        any_corr_enabled = bool(active_pkeys)

        ph_boot_bundle: dict[str, Any] | None = None
        if opts.postHocTypeStandardBootstrap and opts.postHocTypeStandardBootstrapSamples >= 2:
            ph_boot_bundle = _anova_bootstrap_fits_step(
                df_clean,
                dep_col,
                all_facs,
                covs,
                term_comps,
                opts.sumOfSquares,
                wls_col,
                core["factor_levels"],
                opts.postHocTypeStandardBootstrapSamples,
            )

        ph_terms_out: list[dict[str, Any]] = []
        for vars_raw in opts.postHocTerms:
            ph_base = _anova_posthoc_term_step(
                core,
                all_facs,
                covs,
                term_comps,
                vars_raw,
            )
            if ph_base is None:
                continue
            cond_raw: list[dict[str, Any]] | None = None
            if opts.postHocConditionalTable and len(ph_base["vars"]) >= 2:
                cond_raw = _anova_posthoc_cond_term_step(
                    core,
                    all_facs,
                    covs,
                    term_comps,
                    vars_raw,
                )
            ph_terms_out.append(
                _finalize_anova_posthoc_term(
                    ph_base,
                    opts.postHocCiLevel,
                    primary_pkey,
                    any_corr_enabled,
                    boot_bundle=ph_boot_bundle,
                    cond_raw=cond_raw,
                )
            )

        flat_ph_vars = list(
            dict.fromkeys(
                v for t in opts.postHocTerms for v in t if v in core["factor_levels"]
            )
        )
        dunnet_tables: list[dict[str, Any]] = []
        if opts.postHocTypeDunnet:
            for dv in flat_ph_vars:
                dn_base = _anova_dunnett_factor_step(df_clean.select([dep_col, dv]), dep_col, dv)
                if dn_base is not None:
                    dunnet_tables.append(_finalize_dunnett_ci(dn_base, opts.postHocCiLevel))

        games_tables: list[dict[str, Any]] = []
        if opts.postHocTypeGames:
            for gv in flat_ph_vars:
                gh_base = _anova_games_factor_step(df_clean.select([dep_col, gv]), dep_col, gv)
                if gh_base is not None:
                    games_tables.append(_finalize_games_ci(gh_base, opts.postHocCiLevel))

        ph_res = {"terms": ph_terms_out, "dunnet": dunnet_tables, "games": games_tables}
        ph_pct = int(round(opts.postHocCiLevel * 100))

        def _sig_flag(p_val: float) -> str:
            if not math.isfinite(p_val):
                return ""
            if p_val < 0.001:
                return "***"
            if p_val < 0.01:
                return "**"
            if p_val < 0.05:
                return "*"
            return ""

        is_boot_ph = bool(opts.postHocTypeStandardBootstrap)
        for item in ph_res["terms"]:
            vs = item["vars"]
            t_lbl = term_display_str(vs, display_map)
            t_id = "_".join(clean_slug(v) for v in vs)

            if opts.postHocTypeStandard:
                p_cols = [
                    jasp.TableColumn(key="contrast_a", label="", type="string", combineAbove=True),
                    jasp.TableColumn(key="contrast_b", label="", type="string"),
                    jasp.TableColumn(key="estimate", label="Mean Difference", type="number"),
                ]
                if opts.postHocCi or is_boot_ph:
                    ci_lbl = f"{ph_pct}% bca\u2020 CI" if is_boot_ph else f"{ph_pct}% CI"
                    p_cols.extend(
                        [
                            jasp.TableColumn(key="ci_lo", label=f"{ci_lbl} Lower", type="number"),
                            jasp.TableColumn(key="ci_hi", label=f"{ci_lbl} Upper", type="number"),
                        ]
                    )
                p_cols.append(jasp.TableColumn(key="se", label="SE", type="number"))
                p_cols.append(jasp.TableColumn(key="df", label="df", type="number"))
                if is_boot_ph:
                    p_cols.append(jasp.TableColumn(key="bias", label="bias", type="number"))
                p_cols.append(jasp.TableColumn(key="t_ratio", label="t", type="number"))
                if opts.postHocTypeStandardEffectSize:
                    p_cols.append(jasp.TableColumn(key="cohen_d", label="Cohen's d", type="number"))
                    if opts.postHocCi or is_boot_ph:
                        p_cols.extend(
                            [
                                jasp.TableColumn(
                                    key="cohen_d_lo",
                                    label=f"{ph_pct}% CI Lower (Cohen's d)",
                                    type="number",
                                ),
                                jasp.TableColumn(
                                    key="cohen_d_hi",
                                    label=f"{ph_pct}% CI Upper (Cohen's d)",
                                    type="number",
                                ),
                            ]
                        )
                for enabled, key, lbl in corr_specs:
                    if enabled:
                        p_cols.append(jasp.TableColumn(key=key, label=lbl, type="pvalue"))
                if opts.postHocSignificanceFlag and active_pkeys:
                    p_cols.append(jasp.TableColumn(key="sig", label="", type="string"))

                pk = [c.key for c in p_cols]
                ph_rows_out = []
                for r in item["standard"]:
                    row = dict(r)
                    if opts.postHocSignificanceFlag and active_pkeys:
                        row["sig"] = _sig_flag(float(r.get(primary_pkey, r["p_raw"])))
                    ph_rows_out.append(sanitize_row({k: row.get(k) for k in pk}))

                ph_notes: list[str] = []
                if is_boot_ph:
                    est_lbl = (
                        "Mean Difference and Cohen's d estimates"
                        if opts.postHocTypeStandardEffectSize
                        else "Mean Difference estimates"
                    )
                    ph_notes.append(
                        f"Bootstrapping based on {opts.postHocTypeStandardBootstrapSamples} replicates. "
                        f"{est_lbl} are based on the median of the bootstrap distribution."
                    )
                    ph_notes.append("\u2020 Bias corrected accelerated.")

                ph_title = (
                    f"Bootstrapped Post Hoc Comparisons - {t_lbl}"
                    if is_boot_ph
                    else f"Post Hoc Comparisons - {t_lbl}"
                )
                report.table(
                    f"posthoc/{t_id}",
                    ph_title,
                    columns=p_cols,
                    rows=ph_rows_out,
                    footnotes=make_footnotes(ph_notes, f"fn_ph_{t_id}"),
                )

                if opts.postHocConditionalTable and item["conditional"]:
                    for c_blk in item["conditional"]:
                        fv = c_blk["focus_var"]
                        fv_disp = display_map.get(fv, jg.decode_label(fv))
                        c_cols = [
                            jasp.TableColumn(key="condition", label="Condition", type="string", combineAbove=True),
                            *p_cols,
                        ]
                        ck = [c.key for c in c_cols]
                        c_rows_out = []
                        for r in c_blk["rows"]:
                            row = dict(r)
                            if opts.postHocSignificanceFlag and active_pkeys:
                                row["sig"] = _sig_flag(float(r.get(primary_pkey, float("nan"))))
                            c_rows_out.append(sanitize_row({k: row.get(k) for k in ck}))
                        report.table(
                            f"posthoc/cond_{t_id}_{clean_slug(fv)}",
                            f"Conditional Post Hoc Comparisons - {fv_disp}",
                            columns=c_cols,
                            rows=c_rows_out,
                            footnotes=make_footnotes(ph_notes, f"fn_phc_{t_id}_{clean_slug(fv)}"),
                        )

                if opts.postHocLetterTable:
                    p_vec = np.array(
                        [float(r.get(primary_pkey, r["p_raw"])) for r in item["standard"]],
                        dtype=np.float64,
                    )
                    cld_rows = compact_letter_display(
                        item["levels"], item["pairs"], p_vec, alpha=opts.postHocLetterAlpha
                    )
                    report.table(
                        f"posthoc/cld_{t_id}",
                        f"Compact Letter Display - {t_lbl}",
                        columns=[
                            jasp.TableColumn(key="level", label=t_lbl, type="string"),
                            jasp.TableColumn(key="letter", label="Group", type="string"),
                        ],
                        rows=cld_rows,
                    )

        for dn in ph_res["dunnet"]:
            dv = dn["var"]
            dv_lbl = display_map.get(dv, jg.decode_label(dv))
            dv_id = clean_slug(dv)
            dn_cols = [
                jasp.TableColumn(key="comparison", label="Comparison", type="string"),
                jasp.TableColumn(key="estimate", label="Mean Difference", type="number"),
            ]
            if opts.postHocCi:
                dn_cols.extend(
                    [
                        jasp.TableColumn(key="ci_lo", label=f"{ph_pct}% CI Lower", type="number"),
                        jasp.TableColumn(key="ci_hi", label=f"{ph_pct}% CI Upper", type="number"),
                    ]
                )
            dn_cols.extend(
                [
                    jasp.TableColumn(key="se", label="SE", type="number"),
                    jasp.TableColumn(key="t_ratio", label="t", type="number"),
                    jasp.TableColumn(key="p_dunnet", label="p_dunnett", type="pvalue"),
                ]
            )
            if opts.postHocSignificanceFlag:
                dn_cols.append(jasp.TableColumn(key="sig", label="", type="string"))
            dk = [c.key for c in dn_cols]
            dn_rows_out = []
            for r in dn["rows"]:
                row = dict(r)
                if opts.postHocSignificanceFlag:
                    row["sig"] = _sig_flag(float(r["p_dunnet"]))
                dn_rows_out.append(sanitize_row({k: row.get(k) for k in dk}))
            report.table(
                f"posthoc/dunnett_{dv_id}",
                f"Dunnett Post Hoc Comparisons - {dv_lbl}",
                columns=dn_cols,
                rows=dn_rows_out,
                footnotes=make_footnotes(["Results based on uncorrected means."], f"fn_dn_{dv_id}"),
            )

        for gh in ph_res["games"]:
            gv = gh["var"]
            gv_lbl = display_map.get(gv, jg.decode_label(gv))
            gv_id = clean_slug(gv)
            gh_cols = [
                jasp.TableColumn(key="contrast_a", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="contrast_b", label="", type="string"),
                jasp.TableColumn(key="estimate", label="Mean Difference", type="number"),
            ]
            if opts.postHocCi:
                gh_cols.extend(
                    [
                        jasp.TableColumn(key="ci_lo", label=f"{ph_pct}% CI Lower", type="number"),
                        jasp.TableColumn(key="ci_hi", label=f"{ph_pct}% CI Upper", type="number"),
                    ]
                )
            gh_cols.extend(
                [
                    jasp.TableColumn(key="se", label="SE", type="number"),
                    jasp.TableColumn(key="df", label="df", type="number"),
                    jasp.TableColumn(key="t_ratio", label="t", type="number"),
                    jasp.TableColumn(key="p_tukey", label="p_tukey", type="pvalue"),
                ]
            )
            if opts.postHocSignificanceFlag:
                gh_cols.append(jasp.TableColumn(key="sig", label="", type="string"))
            gk = [c.key for c in gh_cols]
            gh_rows_out = []
            for r in gh["rows"]:
                row = dict(r)
                if opts.postHocSignificanceFlag:
                    row["sig"] = _sig_flag(float(r["p_tukey"]))
                gh_rows_out.append(sanitize_row({k: row.get(k) for k in gk}))
            report.table(
                f"posthoc/games_howell_{gv_id}",
                f"Games-Howell Post Hoc Comparisons - {gv_lbl}",
                columns=gh_cols,
                rows=gh_rows_out,
                footnotes=make_footnotes(["Results based on uncorrected means."], f"fn_gh_{gv_id}"),
            )

    # ── 6. Marginal Means ───────────────────────────────────────────────────
    if opts.marginalMeanTerms:
        is_boot_mm = bool(opts.marginalMeanBootstrap)
        mm_boot_bundle: dict[str, Any] | None = None
        if is_boot_mm and opts.marginalMeanBootstrapSamples >= 2:
            mm_boot_bundle = _anova_bootstrap_fits_step(
                df_clean,
                dep_col,
                all_facs,
                covs,
                term_comps,
                opts.sumOfSquares,
                wls_col,
                core["factor_levels"],
                opts.marginalMeanBootstrapSamples,
            )
        mm_res: list[dict[str, Any]] = []
        for vars_raw in opts.marginalMeanTerms:
            mm_base = _anova_mm_term_step(
                core,
                all_facs,
                covs,
                term_comps,
                vars_raw,
            )
            if mm_base is not None:
                mm_res.append(
                    _finalize_anova_mm_term(
                        mm_base,
                        opts.marginalMeanCiCorrection,
                        0.95,
                        boot_bundle=mm_boot_bundle,
                    )
                )
        for item in mm_res:
            vs = item["vars"]
            t_lbl = term_display_str(vs, display_map)
            t_id = "_".join(clean_slug(v) for v in vs)
            m_cols = [
                jasp.TableColumn(
                    key=v,
                    label=display_map.get(v, jg.decode_label(v)),
                    type="string",
                    combineAbove=(i < len(vs) - 1),
                )
                for i, v in enumerate(vs)
            ] + [jasp.TableColumn(key="lsmean", label="Marginal Mean", type="number")]
            if is_boot_mm:
                m_cols.append(jasp.TableColumn(key="bias", label="bias", type="number"))
            ci_title = "95% bca\u2020 CI" if is_boot_mm else "95% CI"
            m_cols.extend(
                [
                    jasp.TableColumn(key="ci_lo", label=f"{ci_title} Lower", type="number"),
                    jasp.TableColumn(key="ci_hi", label=f"{ci_title} Upper", type="number"),
                    jasp.TableColumn(key="se", label="SE", type="number"),
                ]
            )
            if opts.marginalMeanComparedToZero:
                m_cols.extend(
                    [
                        jasp.TableColumn(key="t_ratio", label="t", type="number"),
                        jasp.TableColumn(key="df", label="df", type="number"),
                        jasp.TableColumn(key="p", label="p", type="pvalue"),
                    ]
                )
            mk = [c.key for c in m_cols]
            mm_notes: list[str] = []
            if is_boot_mm:
                mm_notes.append("Marginal Means estimate is based on the median of the bootstrap distribution.")
                mm_notes.append("\u2020 Bias corrected accelerated.")
            else:
                if opts.marginalMeanCiCorrection == "bonferroni":
                    mm_notes.append("Bonferroni CI adjustment")
                elif opts.marginalMeanCiCorrection == "sidak":
                    mm_notes.append("Sidak CI adjustment")
            report.table(
                f"marginal_means/{t_id}",
                f"Bootstrapped Marginal Means - {t_lbl}" if is_boot_mm else f"Marginal Means - {t_lbl}",
                columns=m_cols,
                rows=[sanitize_row({k: r.get(k) for k in mk}) for r in item["rows"]],
                footnotes=make_footnotes(mm_notes, f"fn_mm_{t_id}"),
            )

    # ── 7. Simple Main Effects ──────────────────────────────────────────────
    sf = opts.simpleMainEffectFactor
    m1 = opts.simpleMainEffectModeratorFactorOne
    m2 = opts.simpleMainEffectModeratorFactorTwo
    if sf and m1 and sf in df_clean.columns and m1 in df_clean.columns:
        use_m2 = m2 if (m2 and m2 in df_clean.columns and m2 != m1) else ""
        se_raw = _anova_simple_effects_step(
            df_clean,
            dep_col,
            all_facs,
            covs,
            term_comps,
            opts.sumOfSquares,
            wls_col,
            core["ms_res"],
            core["df_res"],
            core["factor_levels"],
            sf,
            m1,
            use_m2,
        )
        se_res = {
            "rows": _finalize_simple_effects_ci(se_raw, opts.simpleEffectSizeCiLevel),
            "missing_cells": se_raw["missing_cells"],
        }
        se_cols = [
            jasp.TableColumn(
                key="mod1",
                label=f"Level of {display_map.get(m1, jg.decode_label(m1))}",
                type="string",
                combineAbove=bool(use_m2),
            )
        ]
        if use_m2:
            se_cols.append(
                jasp.TableColumn(
                    key="mod2",
                    label=f"Level of {display_map.get(use_m2, jg.decode_label(use_m2))}",
                    type="string",
                )
            )
        se_cols.extend(
            [
                jasp.TableColumn(key="sum_sq", label="Sum of Squares", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="mean_sq", label="Mean Square", type="number"),
                jasp.TableColumn(key="f_val", label="F", type="number"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
        )
        se_pct = int(round(opts.simpleEffectSizeCiLevel * 100))
        if opts.simpleEffectSizeEstimates:
            if opts.simpleEffectSizePartialEtaSquared:
                se_cols.append(jasp.TableColumn(key="partial_eta", label="η²ₚ", type="number"))
                if opts.simpleEffectSizeCi:
                    se_cols.extend(
                        [
                            jasp.TableColumn(key="partial_eta_lo", label=f"{se_pct}% CI Lower (η²ₚ)", type="number"),
                            jasp.TableColumn(key="partial_eta_hi", label=f"{se_pct}% CI Upper (η²ₚ)", type="number"),
                        ]
                    )
            if opts.simpleEffectSizePartialOmegaSquared:
                se_cols.append(jasp.TableColumn(key="partial_omega", label="ω²ₚ", type="number"))
                if opts.simpleEffectSizeCi:
                    se_cols.extend(
                        [
                            jasp.TableColumn(key="partial_omega_lo", label=f"{se_pct}% CI Lower (ω²ₚ)", type="number"),
                            jasp.TableColumn(key="partial_omega_hi", label=f"{se_pct}% CI Upper (ω²ₚ)", type="number"),
                        ]
                    )
        sk = [c.key for c in se_cols]
        out_se = []
        for r in se_res["rows"]:
            row = dict(r)
            if math.isfinite(float(row.get("df", float("nan")))):
                row["df"] = int(round(float(row["df"])))
            out_se.append(sanitize_row({k: row.get(k) for k in sk}))
        se_notes = (
            [
                "Not all combinations of the simple main effect factor and moderator factor(s) "
                "have observations; missing cells could not be estimated."
            ]
            if se_res["missing_cells"]
            else []
        )
        report.table(
            "simple_effects",
            f"Simple Main Effects - {display_map.get(sf, jg.decode_label(sf))}",
            columns=se_cols,
            rows=out_se,
            footnotes=make_footnotes(se_notes, "fn_se"),
        )

    # ── 8. Kruskal-Wallis & Dunn Nonparametric ──────────────────────────────
    if opts.kruskalWallisFactors:
        kw_rows_out: list[dict[str, Any]] = []
        dunn_tables_out: list[dict[str, Any]] = []
        q_lo = (1.0 - float(opts.kruskalCiLevel)) / 2.0
        q_hi = 1.0 - q_lo
        for fac in opts.kruskalWallisFactors:
            if fac not in df_clean.columns:
                continue
            df_kw = df_clean.select([dep_col, fac])
            kw_item = _anova_kruskal_factor_step(df_kw, dep_col, fac)
            if kw_item is None:
                continue
            row_kw = dict(kw_item)
            if opts.kruskalEffectSizeEstimates:
                epsi_draws, eta_draws = _anova_kruskal_boot_draws_step(
                    df_kw, dep_col, fac, n_boot=1000, seed=1
                )
                ev = epsi_draws[np.isfinite(epsi_draws)]
                tv = eta_draws[np.isfinite(eta_draws)]
                row_kw["lowerEpsiCI"] = float(np.quantile(ev, q_lo)) if len(ev) > 0 else float("nan")
                row_kw["upperEpsiCI"] = float(np.quantile(ev, q_hi)) if len(ev) > 0 else float("nan")
                row_kw["lowerEtaCI"] = float(np.quantile(tv, q_lo)) if len(tv) > 0 else float("nan")
                row_kw["upperEtaCI"] = float(np.quantile(tv, q_hi)) if len(tv) > 0 else float("nan")
            else:
                row_kw["lowerEpsiCI"] = float("nan")
                row_kw["upperEpsiCI"] = float("nan")
                row_kw["lowerEtaCI"] = float("nan")
                row_kw["upperEtaCI"] = float("nan")
            kw_rows_out.append(row_kw)
            if opts.postHocTypeDunn:
                dt_item = _anova_dunn_factor_step(df_kw, dep_col, fac)
                if dt_item is not None:
                    dunn_tables_out.append(dt_item)
        kw_res = {"kw": kw_rows_out, "dunn": dunn_tables_out}
        kw_ignored = (
            len(set([*all_facs, *covs, *opts.kruskalWallisFactors])) >= 2
        )
        ignored_note = (
            ["Tests are conducted separately for each factor, without accounting for the other factors or covariates."]
            if kw_ignored
            else []
        )
        if kw_res["kw"]:
            kw_pct = int(round(opts.kruskalCiLevel * 100))
            kw_cols = [
                jasp.TableColumn(key="factor", label="Factor", type="string"),
                jasp.TableColumn(key="statistic", label="Statistic", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
            if opts.kruskalEffectSizeEstimates:
                if opts.kruskalEpsilon:
                    kw_cols.extend(
                        [
                            jasp.TableColumn(key="epsilon_sq", label="Rank ε²", type="number"),
                            jasp.TableColumn(
                                key="lowerEpsiCI",
                                label="Lower",
                                overtitle=f"{kw_pct}% CI for Rank ε²",
                                type="number",
                            ),
                            jasp.TableColumn(
                                key="upperEpsiCI",
                                label="Upper",
                                overtitle=f"{kw_pct}% CI for Rank ε²",
                                type="number",
                            ),
                        ]
                    )
                if opts.kruskalEta:
                    kw_cols.extend(
                        [
                            jasp.TableColumn(key="eta_sq", label="Rank η²", type="number"),
                            jasp.TableColumn(
                                key="lowerEtaCI",
                                label="Lower",
                                overtitle=f"{kw_pct}% CI for Rank η²",
                                type="number",
                            ),
                            jasp.TableColumn(
                                key="upperEtaCI",
                                label="Upper",
                                overtitle=f"{kw_pct}% CI for Rank η²",
                                type="number",
                            ),
                        ]
                    )
            kk = [c.key for c in kw_cols]
            kw_out = []
            for r in kw_res["kw"]:
                row = dict(r)
                row["factor"] = display_map.get(r["factor"], jg.decode_label(r["factor"]))
                kw_out.append(sanitize_row({k: row.get(k) for k in kk}))
            report.table(
                "kruskal",
                "Kruskal-Wallis Test",
                columns=kw_cols,
                rows=kw_out,
                footnotes=make_footnotes(ignored_note, "fn_kw"),
            )

            def _dunn_sig(pv: float) -> str:
                if not math.isfinite(pv):
                    return ""
                if pv < 0.001:
                    return "***"
                if pv < 0.01:
                    return "**"
                if pv < 0.05:
                    return "*"
                return ""

            for dt in kw_res["dunn"]:
                f_disp = display_map.get(dt["factor"], jg.decode_label(dt["factor"]))
                d_cols = [
                    jasp.TableColumn(key="comparison", label="Comparison", type="string"),
                    jasp.TableColumn(key="z", label="z", type="number"),
                    jasp.TableColumn(key="w_i", label="Wᵢ", type="number"),
                    jasp.TableColumn(key="w_j", label="Wⱼ", type="number"),
                    jasp.TableColumn(key="rbs", label="r_rb", type="number"),
                    jasp.TableColumn(key="p", label="p", type="pvalue"),
                    jasp.TableColumn(key="p_bonf", label="p_bonf", type="pvalue"),
                    jasp.TableColumn(key="p_holm", label="p_holm", type="pvalue"),
                ]
                if opts.postHocSignificanceFlag:
                    d_cols.append(jasp.TableColumn(key="sig", label="", type="string"))
                dk_cols = [c.key for c in d_cols]
                d_rows_out = []
                for r in dt["rows"]:
                    row = dict(r)
                    if opts.postHocSignificanceFlag:
                        row["sig"] = _dunn_sig(float(r["p"]))
                    d_rows_out.append(sanitize_row({k: row.get(k) for k in dk_cols}))
                d_notes = [
                    "Rank-biserial correlation based on individual Mann-Whitney tests.",
                    *ignored_note,
                ]
                report.table(
                    f"dunn/{clean_slug(dt['factor'])}",
                    f"Dunn's Post Hoc Comparisons - {f_disp}",
                    columns=d_cols,
                    rows=d_rows_out,
                    footnotes=make_footnotes(d_notes, f"fn_dunn_{clean_slug(dt['factor'])}"),
                )

    # ── 9. Order Restricted Hypotheses ──────────────────────────────────────
    has_active_or = any(
        isinstance(m, dict) and str(m.get("syntax", "")).strip()
        for m in (opts.restrictedModels or [])
    )
    if has_active_or or opts.restrictedAvailableCoefficients:
        wls_arr = (
            np.asarray(df_clean.get_column(wls_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
            if (wls_col and wls_col in df_clean.columns)
            else None
        )
        or_mm_terms = coerce_term_list(opts.restrictedMarginalMeanTerms)
        or_res = run_anova_order_restrictions_step(
            df_clean,
            dep_col,
            all_facs,
            core["factor_levels"],
            covs,
            term_comps,
            wls_arr,
            opts.restrictedInterceptInclusion,
            opts.restrictedHeterogeneityCorrection,
            list(opts.restrictedModels or []),
            opts.restrictedModelComparison,
            opts.restrictedModelComparisonReference,
            opts.restrictedBootstrap,
            opts.restrictedBootstrapSamples,
            opts.restrictedBootstrapCiLevel,
            or_mm_terms,
            opts.restrictedModelSummaryForAllModels,
            opts.restrictedInformedHypothesisTestForAllModels,
            opts.restrictedMarginalMeanForAllModels,
        )
        emit_order_restrictions_report(
            or_res,
            is_rm=False,
            show_available_coefs=opts.restrictedAvailableCoefficients,
            model_comparison=opts.restrictedModelComparison,
            show_weights=opts.restrictedModelComparisonWeights,
            reference_model=opts.restrictedModelComparisonReference,
            show_matrix=opts.restrictedModelComparisonMatrix,
            show_coefs_comparison=opts.restrictedModelComparisonCoefficients,
            highlight_coefs=opts.restrictedModelComparisonCoefficientsHighlight,
            bootstrap_ci_level=opts.restrictedBootstrapCiLevel,
            report=report,
        )

    # ── 10. Export Residuals / Predictions Columns ──────────────────────────
    if opts.residualsSavedToData and opts.residualsSavedToDataColumn:
        rvec = {
            "standard": core["std_residuals"],
            "student": core["stud_residuals"],
            "raw": core["raw_residuals"],
        }[opts.residualsSavedToDataType]
        full_vec: list[float | None] = [None] * raw_df.height
        # Map back to original raw_df row positions
        clean_pos = 0
        for row_i, ok in enumerate(ok_list):
            if ok:
                val = float(rvec[clean_pos])
                full_vec[row_i] = val if math.isfinite(val) else None
                clean_pos += 1
        report.output_column(
            key="residuals",
            name=opts.residualsSavedToDataColumn,
            values=full_vec,
            target=data.dataset_id,
            column_type="scale",
            row_ids=raw_rids,
        )

    if opts.predictionsSavedToData and opts.predictionsSavedToDataColumn:
        fvec = core["fitted"]
        full_pred: list[float | None] = [None] * raw_df.height
        clean_pos = 0
        for row_i, ok in enumerate(ok_list):
            if ok:
                val = float(fvec[clean_pos])
                full_pred[row_i] = val if math.isfinite(val) else None
                clean_pos += 1
        report.output_column(
            key="predictions",
            name=opts.predictionsSavedToDataColumn,
            values=full_pred,
            target=data.dataset_id,
            column_type="scale",
            row_ids=raw_rids,
        )

    # ── 10. Plots ───────────────────────────────────────────────────────────
    y_arr = np.asarray(
        df_clean.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64
    )
    fac_df = df_clean.select(all_facs) if all_facs else pl.DataFrame()
    emit_anova_common_plots(
        report,
        y_arr,
        fac_df,
        core["factor_levels"],
        rids_clean,
        dep_disp,
        display_map,
        desc_x=opts.descriptivePlotHorizontalAxis,
        desc_lines=opts.descriptivePlotSeparateLines,
        desc_sep=opts.descriptivePlotSeparatePlot,
        desc_ci=opts.descriptivePlotErrorBar,
        desc_err_type=opts.descriptivePlotErrorBarType,
        desc_ci_lvl=opts.descriptivePlotCiLevel,
        bar_x=opts.barPlotHorizontalAxis,
        bar_sep=opts.barPlotSeparatePlots,
        bar_err=opts.barPlotErrorBars,
        bar_err_type=opts.barPlotErrorBarType,
        bar_ci_lvl=opts.barPlotCiInterval,
        bar_zero=opts.barPlotHorizontalZeroFix,
        rc_x=opts.rainCloudHorizontalAxis,
        rc_sep=opts.rainCloudSeparatePlots,
        rc_horiz=opts.rainCloudHorizontalDisplay,
        rc_y_label=opts.rainCloudYAxisLabel,
        qq_plot=opts.qqPlot,
        resid_vec=core["std_residuals"],
        qq_ci_lvl=opts.qqPlotCiLevel if opts.qqPlotCi else None,
    )

    return report


@jasp.analysis("Anova", options_model=AnovaOptions)
def anova(data: jasp.Dataset, opts: AnovaOptions) -> jasp.Report:
    """Classical ANOVA powered by pure NumPy/SciPy/Polars and jasp-graphs."""
    return _run_anova_ancova(data, opts, is_ancova=False)


@jasp.analysis("Ancova", options_model=AncovaOptions)
def ancova(data: jasp.Dataset, opts: AncovaOptions) -> jasp.Report:
    """Classical ANCOVA powered by pure NumPy/SciPy/Polars and jasp-graphs."""
    return _run_anova_ancova(data, opts, is_ancova=True)
