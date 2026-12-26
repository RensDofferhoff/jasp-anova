"""Classical Repeated Measures ANOVA powered by `jasp-sdk` + `jasp-graphs` + NumPy/SciPy/Polars."""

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
    RMFactorSpec,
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
    coerce_rm_cells,
    coerce_rm_factors,
    coerce_single_str,
    coerce_str_list,
    coerce_term_list,
    compact_letter_display,
    default_model_terms,
    eff_size_cohen_d_and_ci,
    emit_anova_common_plots,
    factor_level_orders,
    helmert_contrast_matrix,
    make_footnotes,
    normalize_ci_level,
    orth_basis,
    parse_custom_contrasts,
    partial_eta_ci_from_f,
    partial_omega_ci_from_f,
    proj_ss_and_rank,
    safe_std,
    sanitize_row,
    term_display_str,
    term_key_canon,
    vovk_sellke_mpr,
)
from .order_restrictions import (
    emit_order_restrictions_report,
    run_rm_order_restrictions_step,
)


class AnovaRepeatedMeasuresOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    repeatedMeasuresFactors: list[RMFactorSpec] = Field(default_factory=list)
    repeatedMeasuresCells: list[str] = Field(default_factory=list)
    betweenSubjectFactors: list[str] = jasp.Vars(min_levels=2)
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)
    withinModelTerms: list[TermSpec] = Field(default_factory=list)
    betweenModelTerms: list[TermSpec] = Field(default_factory=list)
    withinComponents: list[Any] = Field(default_factory=list)
    betweenComponents: list[Any] = Field(default_factory=list)
    sumOfSquares: Literal["type1", "type2", "type3"] = "type3"
    poolErrorTermFollowup: bool = False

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

    # Assumptions & Sphericity
    sphericityTests: bool = False
    sphericityCorrectionNone: bool = True
    sphericityCorrectionGreenhouseGeisser: bool = False
    sphericityCorrectionHuynhFeldt: bool = False
    homogeneityTests: bool = False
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
    postHocCorrectionTukey: bool = False
    postHocCorrectionScheffe: bool = False
    postHocCorrectionBonferroni: bool = False
    postHocCorrectionHolm: bool = True
    postHocCorrectionFdr: bool = False
    postHocEffectSize: bool = False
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
    simpleMainEffectErrorTermPooled: bool = False
    simpleEffectSizeEstimates: bool = False
    simpleEffectSizePartialEtaSquared: bool = False
    simpleEffectSizePartialOmegaSquared: bool = True
    simpleEffectSizeCi: bool = False
    simpleEffectSizeCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)

    # Nonparametrics (Friedman & Conover)
    friedmanAvailableFactors: list[Any] = Field(default_factory=list)
    friedmanWithinFactor: list[str] = Field(default_factory=list)
    conoverTest: bool = False

    # Plots
    descriptivePlotAvailableFactors: list[Any] = Field(default_factory=list)
    descriptivePlotHorizontalAxis: str = ""
    descriptivePlotSeparateLines: str = ""
    descriptivePlotSeparatePlot: str = ""
    descriptivePlotErrorBar: bool = True
    descriptivePlotErrorBarType: Literal["ci", "se"] = "ci"
    descriptivePlotCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    descriptivePlotErrorBarPooled: bool = False
    descriptivePlotYAxisLabel: str = ""
    normalizeErrorBarsDescriptives: bool = True

    barPlotVariables: list[Any] = Field(default_factory=list)
    barPlotHorizontalAxis: str = ""
    barPlotSeparatePlots: str = ""
    barPlotErrorBars: bool = False
    barPlotErrorBarType: Literal["ci", "se"] = "ci"
    barPlotCiInterval: float = Field(default=0.95, gt=0.0, lt=1.0)
    barPlotHorizontalZeroFix: bool = True
    normalizeErrorBarsBarplot: bool = True
    labelYAxisTwo: str = ""
    usePooledStandErrorCITwo: bool = False

    rainCloudAvailableFactors: list[Any] = Field(default_factory=list)
    rainCloudHorizontalAxis: str = ""
    rainCloudSeparatePlots: str = ""
    rainCloudHorizontalDisplay: bool = False
    rainCloudYAxisLabel: str = ""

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
        if "repeatedMeasuresFactors" in out:
            out["repeatedMeasuresFactors"] = coerce_rm_factors(out["repeatedMeasuresFactors"])
        if "repeatedMeasuresCells" in out:
            out["repeatedMeasuresCells"] = coerce_rm_cells(out["repeatedMeasuresCells"])
        for lk in ("betweenSubjectFactors", "covariates", "friedmanWithinFactor"):
            if lk in out:
                out[lk] = coerce_str_list(out[lk])
        for sk in (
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
        for mt_key in ("withinModelTerms", "betweenModelTerms"):
            if mt_key in out:
                out[mt_key] = coerce_model_terms(out[mt_key])
        for tl_key in ("postHocTerms", "marginalMeanTerms"):
            if tl_key in out:
                out[tl_key] = coerce_term_list(out[tl_key])
        if "contrasts" in out:
            out["contrasts"] = coerce_contrasts(out["contrasts"])
        for qml_list_key in (
            "restrictedMarginalMeanTerms",
            "restrictedModelTerms",
            "restrictedModels",
            "customContrasts",
            "rainCloudAvailableFactors",
            "withinComponents",
            "betweenComponents",
            "postHocAvailableTerms",
            "friedmanAvailableFactors",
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
            "descriptivePlotCiLevel",
            "barPlotCiInterval",
            "restrictedBootstrapCiLevel",
        ):
            if ck in out:
                out[ck] = normalize_ci_level(out[ck])
        return out


# ── Pure Computation Helpers ─────────────────────────────────────────────────


def _orthonormal_within_basis(
    rm_factors: list[RMFactorSpec], within_terms: list[list[str]]
) -> tuple[np.ndarray, list[tuple[list[str], np.ndarray]]]:
    """Build orthonormal within-subject contrast matrices `Q_0` (between) and `Q_S` per within stratum."""
    per_factor_q: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for f in rm_factors:
        k = len(f.levels)
        q0 = np.full((k, 1), 1.0 / math.sqrt(float(k)), dtype=np.float64)
        h = helmert_contrast_matrix(k)
        q_eff, _ = np.linalg.qr(h)
        per_factor_q[f.name] = (q0, q_eff)

    q_between = np.ones((1, 1), dtype=np.float64)
    for f in rm_factors:
        q_between = np.kron(q_between, per_factor_q[f.name][0])

    strata: list[tuple[list[str], np.ndarray]] = []
    for term in within_terms:
        tset = set(term)
        q_s = np.ones((1, 1), dtype=np.float64)
        for f in rm_factors:
            mat = per_factor_q[f.name][1] if f.name in tset else per_factor_q[f.name][0]
            q_s = np.kron(q_s, mat)
        strata.append((term, q_s))
    return q_between, strata


def _ssp_for_between_terms(
    X_B: np.ndarray,
    term_col_idxs: list[list[int]],
    between_terms: list[list[str]],
    Y: np.ndarray,
    sum_of_squares: str,
) -> tuple[np.ndarray, int, list[tuple[list[str], np.ndarray, int]], np.ndarray, int]:
    """Compute multivariate SSP matrices `(H_intercept, df_int, [(term, H_t, df_t)], SSPE, df_err)`."""
    n = Y.shape[0]
    col_scales = np.max(np.abs(X_B), axis=0) if X_B.size else np.ones(X_B.shape[1], dtype=np.float64)
    col_scales = np.where(col_scales > 0.0, col_scales, 1.0)
    X_Bs = X_B / col_scales[None, :]
    U, s, Vt = np.linalg.svd(X_Bs, full_matrices=False)
    tol = max(X_Bs.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)
    rank = int(np.sum(s > tol)) if s.size else 0
    if sum_of_squares == "type3" and rank < X_Bs.shape[1]:
        raise ValueError(
            "Your design contains empty cells. Please try a different type of sum of squares or remove an interaction effect from the model."
        )
    df_err = max(n - rank, 0)
    if df_err <= 0:
        raise ValueError("Not enough complete subjects to estimate between-subjects error.")

    Q_full = U[:, :rank]
    Y_hat_full = Q_full @ (Q_full.T @ Y)
    E = Y - Y_hat_full
    SSPE = E.T @ E
    SSP_full = Y_hat_full.T @ Y_hat_full

    def _proj_ssp(X_sub: np.ndarray) -> tuple[np.ndarray, int]:
        Qb = orth_basis(X_sub)
        if Qb.shape[1] == 0:
            return np.zeros((Y.shape[1], Y.shape[1]), dtype=np.float64), 0
        Yh = Qb @ (Qb.T @ Y)
        return Yh.T @ Yh, int(Qb.shape[1])

    # Intercept SSP (used for pure within-subject terms)
    if sum_of_squares == "type1" or X_B.shape[1] == 1:
        H_int, df_int = _proj_ssp(X_B[:, :1])
    elif sum_of_squares == "type2":
        if not between_terms:
            H_int, df_int = _proj_ssp(X_B[:, :1])
        else:
            # Type II intercept adjusts for no higher-order terms -> same as drop-one when balanced,
            # or marginal unweighted intercept via full minus no-intercept when contr.sum is used
            ssp_no0, rk_no0 = _proj_ssp(X_B[:, 1:])
            H_int = SSP_full - ssp_no0
            df_int = max(rank - rk_no0, 1)
    else:
        ssp_no0, rk_no0 = _proj_ssp(X_B[:, 1:])
        H_int = SSP_full - ssp_no0
        df_int = max(rank - rk_no0, 1)

    term_ssps: list[tuple[list[str], np.ndarray, int]] = []
    if not between_terms:
        return H_int, df_int, term_ssps, SSPE, df_err

    if sum_of_squares == "type1":
        prev_ssp, prev_rk = _proj_ssp(X_B[:, :1])
        for t, idxs in zip(between_terms, term_col_idxs):
            end_col = (idxs[-1] + 1) if idxs else 1
            cur_ssp, cur_rk = _proj_ssp(X_B[:, :end_col])
            df_t = max(cur_rk - prev_rk, 0)
            if df_t > 0:
                term_ssps.append((t, cur_ssp - prev_ssp, df_t))
            prev_ssp, prev_rk = cur_ssp, cur_rk
    elif sum_of_squares == "type2":
        term_sets = [set(t) for t in between_terms]
        for j, (t, idxs) in enumerate(zip(between_terms, term_col_idxs)):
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
            ssp_0, rk_0 = _proj_ssp(X_B[:, keep_no_rel])
            ssp_1, rk_1 = _proj_ssp(X_B[:, keep_with_t])
            df_t = max(rk_1 - rk_0, 0)
            if df_t > 0:
                term_ssps.append((t, ssp_1 - ssp_0, df_t))
    else:  # type3
        all_mask = np.ones(X_B.shape[1], dtype=bool)
        for t, idxs in zip(between_terms, term_col_idxs):
            if not idxs:
                continue
            mask = all_mask.copy()
            mask[idxs] = False
            ssp_red, rk_red = _proj_ssp(X_B[:, mask])
            df_t = max(rank - rk_red, 0)
            if df_t > 0:
                term_ssps.append((t, SSP_full - ssp_red, df_t))

    return H_int, df_int, term_ssps, SSPE, df_err


def _rm_anova_core_impl(
    wide_df: pl.DataFrame,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    within_terms: list[list[str]],
    between_terms: list[list[str]],
    sum_of_squares: str,
) -> dict[str, Any]:
    Y = np.column_stack(
        [
            np.asarray(wide_df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for c in rm_cells
        ]
    )
    n, m = Y.shape
    factor_levels = factor_level_orders(wide_df, between_factors)
    if between_terms:
        X_B, b_col_idxs, factor_levels = build_design_matrix(
            wide_df,
            between_factors,
            covariates,
            between_terms,
            factor_levels=factor_levels,
            include_intercept=True,
        )
    else:
        X_B = np.ones((n, 1), dtype=np.float64)
        b_col_idxs = []

    # Scale Y to O(1) and column-normalize X_B so SSP/Mauchly/SE never overflow (1e200) or underflow (1e-200)
    y_scale = float(np.max(np.abs(Y))) if Y.size else 1.0
    if not (math.isfinite(y_scale) and y_scale > 0.0):
        y_scale = 1.0
    Y_s = Y / y_scale
    with np.errstate(over="ignore"):
        y_scale_sq = np.float64(y_scale) ** 2

    H_int, df_int, b_ssps, SSPE, df_err_b = _ssp_for_between_terms(
        X_B, b_col_idxs, between_terms, Y_s, sum_of_squares
    )
    q_between, strata = _orthonormal_within_basis(rm_factors, within_terms)

    # Pre-fit B, cov_B = (X_B^T X_B)^+, Sigma_s = SSPE / df_err_b for emmeans / residuals
    col_scales_b = np.max(np.abs(X_B), axis=0) if X_B.size else np.ones(X_B.shape[1], dtype=np.float64)
    col_scales_b = np.where(col_scales_b > 0.0, col_scales_b, 1.0)
    X_Bs = X_B / col_scales_b[None, :]
    U_b, s_b, Vt_b = np.linalg.svd(X_Bs, full_matrices=False)
    tol_b = max(X_Bs.shape) * np.finfo(np.float64).eps * (s_b[0] if s_b.size else 1.0)
    rk_b = int(np.sum(s_b > tol_b))
    B_hat_s = Vt_b[:rk_b].T @ ((U_b[:, :rk_b].T @ Y_s) / s_b[:rk_b, None])
    B_hat = (B_hat_s * y_scale) / col_scales_b[:, None]
    G_b_s = (Vt_b[:rk_b].T / (s_b[:rk_b] ** 2)) @ Vt_b[:rk_b]
    G_b = (G_b_s / col_scales_b[:, None]) / col_scales_b[None, :]
    Sigma_s = SSPE / float(df_err_b)
    with np.errstate(over="ignore"):
        Sigma = Sigma_s * y_scale_sq
    n_m = float(df_err_b)
    E_mat_s = Y_s - X_Bs @ B_hat_s
    E_mat = E_mat_s * y_scale
    h_B = np.sum(U_b[:, :rk_b] ** 2, axis=1)
    jack_B: np.ndarray | None = None
    if rk_b > 0 and n_m > 1:
        good_h = (1.0 - h_B) > 1e-10
        denom_h = np.where(good_h, 1.0 - h_B, 1.0)
        # (X_Bs^T X_Bs)^+ X_Bs^T = V_b S_b^-1 U_b^T -> (p_b x n)
        pinv_T = (Vt_b[:rk_b].T / s_b[:rk_b]) @ U_b[:, :rk_b].T
        scaled_E_s = E_mat_s / denom_h[:, None]
        jack_B_s = np.where(
            good_h[:, None, None],
            B_hat_s[None, :, :] - pinv_T.T[:, :, None] * scaled_E_s[:, None, :],
            np.nan,
        )
        jack_B = (jack_B_s * y_scale) / col_scales_b[None, :, None]
    e_sd = safe_std(E_mat_s.ravel(), ddof=1)
    resid_std = (
        (E_mat_s - float(np.mean(E_mat_s))) / e_sd
        if (math.isfinite(e_sd) and e_sd > 0.0)
        else E_mat_s
    ).ravel(order="F")

    # Compute raw SS, df, F, sphericity per within stratum (all in scaled O(1) units)
    within_strata_raw: list[dict[str, Any]] = []
    sph_rows: list[dict[str, Any]] = []
    total_all_ss_s = 0.0
    total_err_ss_s = 0.0

    for w_term, Q_S in strata:
        C_err = Q_S.T @ SSPE @ Q_S
        p_s = Q_S.shape[1]
        err_ss_s = max(float(np.trace(C_err)), 0.0)
        err_df_s = float(df_err_b * p_s)
        ms_err_s = err_ss_s / err_df_s if err_df_s > 0.0 else float("nan")
        total_all_ss_s += err_ss_s
        total_err_ss_s += err_ss_s

        # Sphericity (Mauchly + 2nd-order Box chi-square correction matching stats:::mauchly.test.SSD + GG + HF + LB)
        # Normalize C_err by (tr_c / p_s) first so det and trace(C^2) never overflow or underflow.
        gg_eps = 1.0
        hf_eps = 1.0
        if p_s >= 2:
            tr_c = float(np.trace(C_err))
            if tr_c > 0.0 and math.isfinite(tr_c):
                C_norm = C_err / (tr_c / float(p_s))
                W = max(float(np.linalg.det(C_norm)), 0.0)
                tr_cn2 = float(np.trace(C_norm @ C_norm))
                gg_eps = min(float(p_s) / tr_cn2, 1.0) if tr_cn2 > 0.0 else 1.0
            else:
                W = float("nan")
                gg_eps = 1.0
            hf_denom = float(p_s) * (float(df_err_b) - float(p_s) * gg_eps)
            if hf_denom > 0.0:
                hf_raw = ((float(df_err_b) + 1.0) * float(p_s) * gg_eps - 2.0) / hf_denom
                hf_eps = min(max(hf_raw, 1.0 / float(p_s)), 1.0)
            else:
                hf_eps = 1.0
            rho = 1.0 - (2.0 * p_s * p_s + p_s + 2.0) / (6.0 * float(p_s) * float(df_err_b))
            approx_chi = (
                -float(df_err_b) * rho * math.log(W)
                if (math.isfinite(W) and W > 0.0)
                else float("nan")
            )
            df_sph = p_s * (p_s + 1) // 2 - 1
            if math.isfinite(approx_chi):
                w2_num = (
                    float(p_s + 2)
                    * float(p_s - 1)
                    * float(p_s - 2)
                    * (2.0 * float(p_s ** 3) + 6.0 * float(p_s ** 2) + 3.0 * float(m) + 2.0)
                )
                w2_den = 288.0 * ((float(df_err_b) * float(p_s) * rho) ** 2)
                w2 = w2_num / w2_den if w2_den > 0.0 else 0.0
                pr1 = float(stats.chi2.sf(approx_chi, df_sph))
                pr2 = float(stats.chi2.sf(approx_chi, df_sph + 4))
                p_sph = min(max(pr1 + w2 * (pr2 - pr1), 0.0), 1.0)
            else:
                p_sph = float("nan")
            sph_rows.append(
                {
                    "term": w_term,
                    "mauchly_w": W,
                    "approx_chi": approx_chi,
                    "df_sphericity": int(df_sph),
                    "p": p_sph,
                    "gg_eps": gg_eps,
                    "hf_eps": hf_eps,
                    "lb_eps": 1.0 / float(p_s),
                }
            )

        terms_in_s: list[dict[str, Any]] = []
        ss_pure_s = max(float(np.trace(Q_S.T @ H_int @ Q_S)), 0.0)
        df_pure = float(p_s)
        ms_pure_s = ss_pure_s / df_pure
        f_pure = ms_pure_s / ms_err_s if ms_err_s > 0.0 else float("nan")
        total_all_ss_s += ss_pure_s
        with np.errstate(over="ignore"):
            ss_pure = float(np.float64(ss_pure_s) * y_scale_sq)
        terms_in_s.append(
            {
                "term": w_term,
                "sum_sq": ss_pure,
                "sum_sq_s": ss_pure_s,
                "df": df_pure,
                "f_val": f_pure,
            }
        )
        for b_term, H_b, df_b in b_ssps:
            ss_wb_s = max(float(np.trace(Q_S.T @ H_b @ Q_S)), 0.0)
            df_wb = float(p_s * df_b)
            ms_wb_s = ss_wb_s / df_wb if df_wb > 0.0 else float("nan")
            f_wb = ms_wb_s / ms_err_s if ms_err_s > 0.0 else float("nan")
            total_all_ss_s += ss_wb_s
            with np.errstate(over="ignore"):
                ss_wb = float(np.float64(ss_wb_s) * y_scale_sq)
            terms_in_s.append(
                {
                    "term": [*w_term, *b_term],
                    "sum_sq": ss_wb,
                    "sum_sq_s": ss_wb_s,
                    "df": df_wb,
                    "f_val": f_wb,
                }
            )

        with np.errstate(over="ignore"):
            err_ss = float(np.float64(err_ss_s) * y_scale_sq)
            ms_err = float(np.float64(ms_err_s) * y_scale_sq)
        within_strata_raw.append(
            {
                "w_term": w_term,
                "q_mat": Q_S,
                "terms": terms_in_s,
                "err_ss": err_ss,
                "err_ss_s": err_ss_s,
                "err_df": err_df_s,
                "ms_err": ms_err,
                "ms_err_s": ms_err_s,
                "gg_eps": gg_eps,
                "hf_eps": hf_eps,
            }
        )

    # Between-subjects stratum (projected onto q_between = 1/sqrt(m) * 1)
    between_err_ss_s = max(float((q_between.T @ SSPE @ q_between)[0, 0]), 0.0)
    between_err_df = float(df_err_b)
    ms_err_b_s = between_err_ss_s / between_err_df if between_err_df > 0.0 else float("nan")
    total_all_ss_s += between_err_ss_s
    total_err_ss_s += between_err_ss_s

    between_raw: list[dict[str, Any]] = []
    for b_term, H_b, df_b in b_ssps:
        ss_b_s = max(float((q_between.T @ H_b @ q_between)[0, 0]), 0.0)
        ms_b_s = ss_b_s / float(df_b)
        f_b = ms_b_s / ms_err_b_s if ms_err_b_s > 0.0 else float("nan")
        p_b = float(stats.f.sf(f_b, df_b, between_err_df)) if math.isfinite(f_b) else float("nan")
        total_all_ss_s += ss_b_s
        with np.errstate(over="ignore"):
            ss_b = float(np.float64(ss_b_s) * y_scale_sq)
            ms_b = float(np.float64(ms_b_s) * y_scale_sq)
        between_raw.append(
            {
                "term": b_term,
                "sum_sq": ss_b,
                "sum_sq_s": ss_b_s,
                "df": float(df_b),
                "mean_sq": ms_b,
                "f_val": f_b,
                "p": p_b,
            }
        )

    with np.errstate(over="ignore"):
        between_err_ss = float(np.float64(between_err_ss_s) * y_scale_sq)
        ms_err_b = float(np.float64(ms_err_b_s) * y_scale_sq)
        total_all_ss = float(np.float64(total_all_ss_s) * y_scale_sq)
        total_err_ss = float(np.float64(total_err_ss_s) * y_scale_sq)

    return {
        "within_strata": within_strata_raw,
        "between_terms": between_raw,
        "between_err_ss": between_err_ss,
        "between_err_ss_s": between_err_ss_s,
        "between_err_df": between_err_df,
        "ms_err_b": ms_err_b,
        "ms_err_b_s": ms_err_b_s,
        "total_all_ss": total_all_ss,
        "total_all_ss_s": total_all_ss_s,
        "total_err_ss": total_err_ss,
        "total_err_ss_s": total_err_ss_s,
        "y_scale": y_scale,
        "col_scales_b": col_scales_b,
        "sph_rows": sph_rows,
        "resid_std": resid_std,
        "B_hat": B_hat,
        "G_b": G_b,
        "G_b_s": G_b_s,
        "Sigma": Sigma,
        "Sigma_s": Sigma_s,
        "q_between": q_between,
        "jack_B": jack_B,
        "df_err_b": float(df_err_b),
        "factor_levels": factor_levels,
        "cov_means": {
            c: float(wide_df.get_column(c).cast(pl.Float64).mean()) for c in covariates
        },
        "n_subjects": n,
        "n_cells": m,
    }


@jasp.step(cache="auto")
def _rm_anova_core_step(
    wide_df: pl.DataFrame,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    within_terms: list[list[str]],
    between_terms: list[list[str]],
    sum_of_squares: str,
) -> dict[str, Any]:
    return _rm_anova_core_impl(
        wide_df,
        rm_factors,
        rm_cells,
        between_factors,
        covariates,
        within_terms,
        between_terms,
        sum_of_squares,
    )


@jasp.step(cache="auto")
def _rm_levene_step(
    wide_df: pl.DataFrame,
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    factor_levels: dict[str, list[str]],
) -> list[dict[str, Any]]:
    if not between_factors:
        return []
    n = wide_df.height
    levene_rows: list[dict[str, Any]] = []
    cell_keys = wide_df.select(
        pl.concat_str([pl.col(c).cast(pl.String) for c in between_factors], separator="\x1f").alias("__cell")
    ).get_column("__cell")
    # Regress each cell on between_factors interaction + covariates, test |resid| across between_factors
    lv_terms = [list(between_factors), *([[c] for c in covariates])]
    X_lv, _, _ = build_design_matrix(
        wide_df,
        between_factors,
        covariates,
        lv_terms,
        factor_levels=factor_levels,
        include_intercept=True,
    )
    Q_lv = orth_basis(X_lv)
    for c in rm_cells:
        yc = np.asarray(wide_df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        res_c = yc - Q_lv @ (Q_lv.T @ yc)
        abs_raw = np.abs(res_c)
        r_sc = float(np.max(abs_raw)) if abs_raw.size else 0.0
        abs_r = abs_raw / r_sc if (math.isfinite(r_sc) and r_sc > 0.0) else abs_raw
        lv_df = pl.DataFrame({"__y": abs_r, "__cell": cell_keys})
        agg = lv_df.group_by("__cell", maintain_order=False).agg(
            n=pl.len(), mean=pl.col("__y").mean(), ss=((pl.col("__y") - pl.col("__y").mean()) ** 2).sum()
        )
        k_c = agg.height
        if k_c >= 2 and n > k_c:
            grand = float(np.mean(abs_r))
            ss_b_l = float(
                sum(float(r["n"]) * (float(r["mean"]) - grand) ** 2 for r in agg.iter_rows(named=True))
            )
            ss_w_l = float(sum(float(r["ss"]) for r in agg.iter_rows(named=True)))
            d1, d2 = k_c - 1, n - k_c
            fl = (ss_b_l / float(d1)) / (ss_w_l / float(d2)) if ss_w_l > 0.0 else float("nan")
            plv = float(stats.f.sf(fl, d1, d2)) if math.isfinite(fl) else float("nan")
            levene_rows.append({"cell": c, "f_val": fl, "df1": d1, "df2": d2, "p": plv})
    return levene_rows


def _rm_cell_weights_and_labels(
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
    between_terms: list[list[str]],
    factor_levels_b: dict[str, list[str]],
    cov_means: dict[str, float],
    target_vars: list[str],
    wide_df: pl.DataFrame,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[str, ...]]]:
    """Return `(ell_B_list, w_W_list, combos)` for any combination of RM and between factors."""
    rm_names = [f.name for f in rm_factors]
    rm_combos = list(itertools.product(*(f.levels for f in rm_factors)))
    n_cells = len(rm_combos)

    # Between-subjects grid
    if between_factors:
        b_combos = list(itertools.product(*(factor_levels_b[f] for f in between_factors)))
        b_grid: dict[str, Any] = {
            f: [c[i] for c in b_combos] for i, f in enumerate(between_factors)
        }
        for c in covariates:
            b_grid[c] = [cov_means[c]] * len(b_combos)
        grid_df = pl.DataFrame(b_grid)
        X_bg, _, _ = build_design_matrix(
            grid_df,
            between_factors,
            covariates,
            between_terms,
            factor_levels=factor_levels_b,
            include_intercept=True,
        )
    else:
        b_combos = [()]
        if covariates:
            grid_df = pl.DataFrame({c: [cov_means[c]] for c in covariates})
            X_bg, _, _ = build_design_matrix(
                grid_df, [], covariates, between_terms, factor_levels={}, include_intercept=True
            )
        else:
            X_bg = np.ones((1, 1), dtype=np.float64)

    all_levels: dict[str, list[str]] = {
        **{f.name: list(f.levels) for f in rm_factors},
        **factor_levels_b,
    }
    # R expand.grid / emmeans ordering varies the FIRST variable fastest
    rev_combos = list(itertools.product(*(all_levels[v] for v in reversed(target_vars))))
    target_combos = [tuple(reversed(c)) for c in rev_combos]

    ell_B_list: list[np.ndarray] = []
    w_W_list: list[np.ndarray] = []

    b_targets = [(i, v) for i, v in enumerate(target_vars) if v in between_factors]
    w_targets = [(i, v) for i, v in enumerate(target_vars) if v in rm_names]

    for tc in target_combos:
        if b_targets:
            b_idxs = [
                r_idx
                for r_idx, bc in enumerate(b_combos)
                if all(bc[between_factors.index(v)] == tc[t_pos] for t_pos, v in b_targets)
            ]
            ell_B = np.mean(X_bg[b_idxs], axis=0)
        else:
            ell_B = np.mean(X_bg, axis=0)

        w_W = np.zeros(n_cells, dtype=np.float64)
        matching_cells = [
            c_idx
            for c_idx, rc in enumerate(rm_combos)
            if all(rc[rm_names.index(v)] == tc[t_pos] for t_pos, v in w_targets)
        ]
        if matching_cells:
            w_W[matching_cells] = 1.0 / float(len(matching_cells))
        ell_B_list.append(ell_B)
        w_W_list.append(w_W)

    return ell_B_list, w_W_list, target_combos


def _rm_contrast_est_se_df(
    B_hat: np.ndarray,
    G_b: np.ndarray,
    Sigma: np.ndarray,
    df_err_b: float,
    ell_B_list: list[np.ndarray],
    w_W_list: list[np.ndarray],
    weights: np.ndarray,
    *,
    pool_followup: bool,
    q_between: np.ndarray,
    ms_err_b: float,
    within_strata: list[dict[str, Any]],
    y_scale: float = 1.0,
    col_scales_b: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Evaluate linear contrast `sum_k weights[k] * ell_B[k]^T B_hat w_W[k]`, SE, and Satterthwaite df."""
    est = 0.0
    nz = [idx for idx, w in enumerate(weights) if abs(float(w)) > 0.0]
    if not nz:
        return 0.0, 0.0, df_err_b
    for idx in nz:
        est += float(weights[idx]) * float(ell_B_list[idx] @ B_hat @ w_W_list[idx])

    C_B = np.column_stack([float(weights[i]) * ell_B_list[i] for i in nz])  # (p_B x r)
    if col_scales_b is not None:
        C_B = C_B / col_scales_b[:, None]
    C_W = np.column_stack([w_W_list[i] for i in nz])  # (m x r)
    M_B = C_B.T @ G_b @ C_B  # (r x r)

    if not pool_followup:
        var_s = max(float(np.sum(M_B * (C_W.T @ Sigma @ C_W))), 0.0)
        return est, math.sqrt(var_s) * y_scale, df_err_b

    # Exact univariate mixed-model stratum covariance decomposition + Satterthwaite df
    strata_comps: list[tuple[float, float]] = []
    # 1. Between stratum: q_between (m x 1)
    cw_b = q_between.T @ C_W  # (1 x r)
    v_b = max(float(ms_err_b) * float(np.sum(M_B * (cw_b.T @ cw_b))), 0.0)
    if v_b > 0.0 and df_err_b > 0.0:
        strata_comps.append((v_b, df_err_b))
    # 2. Within strata: Q_S (m x p_S)
    for st in within_strata:
        Q_S = st["q_mat"]
        ms_s = float(st.get("ms_err_s", st["ms_err"]))
        df_s = float(st["err_df"])
        cw_s = Q_S.T @ C_W  # (p_s x r)
        v_s = max(ms_s * float(np.sum(M_B * (cw_s.T @ cw_s))), 0.0)
        if v_s > 0.0 and df_s > 0.0:
            strata_comps.append((v_s, df_s))

    var_s = sum(v for v, _ in strata_comps)
    if var_s <= 0.0 or not strata_comps:
        return est, 0.0, df_err_b
    denom = sum((v * v) / d for v, d in strata_comps)
    df_satt = (var_s * var_s) / denom if denom > 0.0 else df_err_b
    return est, math.sqrt(var_s) * y_scale, df_satt


def _rm_single_cell_df(
    G_b: np.ndarray,
    Sigma: np.ndarray,
    df_err_b: float,
    ell_B: np.ndarray,
    w_W: np.ndarray,
    *,
    pool_followup: bool,
    q_between: np.ndarray,
    ms_err_b: float,
    within_strata: list[dict[str, Any]],
) -> float:
    """Satterthwaite df of a single EMM grid cell for `emmeans::eff_size` CI."""
    if not pool_followup:
        return df_err_b
    _, _, df_c = _rm_contrast_est_se_df(
        np.zeros((len(ell_B), len(w_W))),
        G_b,
        Sigma,
        df_err_b,
        [ell_B],
        [w_W],
        np.array([1.0]),
        pool_followup=True,
        q_between=q_between,
        ms_err_b=ms_err_b,
        within_strata=within_strata,
    )
    return df_c


@jasp.step(cache="always")
def _rm_mm_bootstrap_step(
    wide_df: pl.DataFrame,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    within_terms: list[list[str]],
    between_terms: list[list[str]],
    sum_of_squares: str,
    factor_levels_b: dict[str, list[str]],
    mm_bootstrap_samples: int,
) -> list[np.ndarray]:
    """Seeded nonparametric bootstrap draws for RM ANOVA marginal means (`cache="always"`)."""
    rng = np.random.default_rng(1)
    n_sub = wide_df.height
    boot_cores_mm: list[np.ndarray] = []
    for b in range(mm_bootstrap_samples):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx_b = rng.integers(0, n_sub, size=n_sub)
        df_b = wide_df[idx_b]
        # Validate all between factor levels present in resample
        if between_factors and any(
            df_b.get_column(bf).cast(pl.String).n_unique() < len(factor_levels_b[bf])
            for bf in between_factors
        ):
            continue
        try:
            c_b = _rm_anova_core_impl(
                df_b,
                rm_factors,
                rm_cells,
                between_factors,
                covariates,
                within_terms,
                between_terms,
                sum_of_squares,
            )
            boot_cores_mm.append(c_b["B_hat"])
        except Exception:
            continue
    return boot_cores_mm


@jasp.step(cache="auto")
def _rm_mm_term_step(
    core: dict[str, Any],
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
    between_terms: list[list[str]],
    pool_followup: bool,
    vars_raw: list[str],
    boot_cores_mm: list[np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Compute marginal means for one term (independent of CI adjustment and sibling terms)."""
    B_hat = core["B_hat"]
    G_b = core.get("G_b_s", core["G_b"])
    Sigma = core.get("Sigma_s", core["Sigma"])
    y_scale = float(core.get("y_scale", 1.0))
    col_scales_b = core.get("col_scales_b")
    df_err_b = core["df_err_b"]
    q_between = core["q_between"]
    ms_err_b = float(core.get("ms_err_b_s", core["ms_err_b"]))
    within_strata = core["within_strata"]
    jack_B = core["jack_B"]
    factor_levels_b = core["factor_levels"]
    cov_means = core["cov_means"]
    rm_names = [f.name for f in rm_factors]
    all_valid_vars = set(rm_names) | set(between_factors)

    vs = [v for v in vars_raw if v in all_valid_vars]
    if not vs:
        return None
    ell_B_list, w_W_list, combos = _rm_cell_weights_and_labels(
        rm_factors,
        between_factors,
        covariates,
        between_terms,
        factor_levels_b,
        cov_means,
        vs,
        pl.DataFrame(),
    )
    m_c = len(combos)

    ests_raw = np.empty(m_c, dtype=np.float64)
    ses_raw = np.empty(m_c, dtype=np.float64)
    dfs_raw = np.empty(m_c, dtype=np.float64)
    for idx in range(m_c):
        w_vec = np.zeros(m_c, dtype=np.float64)
        w_vec[idx] = 1.0
        ests_raw[idx], ses_raw[idx], dfs_raw[idx] = _rm_contrast_est_se_df(
            B_hat,
            G_b,
            Sigma,
            df_err_b,
            ell_B_list,
            w_W_list,
            w_vec,
            pool_followup=pool_followup,
            q_between=q_between,
            ms_err_b=ms_err_b,
            within_strata=within_strata,
            y_scale=y_scale,
            col_scales_b=col_scales_b,
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        t_raw = np.where(ses_raw > 0.0, ests_raw / ses_raw, np.nan)
    p_raw_arr = np.where(
        np.isfinite(t_raw) & (dfs_raw > 0.0),
        2.0 * stats.t.sf(np.abs(t_raw), df=dfs_raw),
        np.nan,
    )

    # Boot & Jackknife arrays when bootstrap enabled
    boot_mat: np.ndarray | None = None
    jack_mat: np.ndarray | None = None
    if boot_cores_mm:
        boot_mat = np.array(
            [
                [float(ell_B_list[k_i] @ Bh @ w_W_list[k_i]) for k_i in range(m_c)]
                for Bh in boot_cores_mm
            ],
            dtype=np.float64,
        )
        if jack_B is not None:
            jack_mat = np.array(
                [
                    [float(ell_B_list[k_i] @ jack_B[s_i] @ w_W_list[k_i]) for k_i in range(m_c)]
                    for s_i in range(jack_B.shape[0])
                ],
                dtype=np.float64,
            )

    rows: list[dict[str, Any]] = []
    for idx, combo in enumerate(combos):
        est_hat = float(ests_raw[idx])
        se_hat = float(ses_raw[idx])
        df_use = float(dfs_raw[idx])
        bias_val: float | None = None
        if boot_mat is not None and boot_mat.shape[0] >= 2:
            est, bias_v, se, ci_lo, ci_hi = bca_ci_summary(
                est_hat,
                boot_mat[:, idx],
                jack_mat[:, idx] if jack_mat is not None else None,
                conf=0.95,
            )
            bias_val = bias_v
            has_boot_ci = True
        else:
            est = est_hat
            se = se_hat
            ci_lo = float("nan")
            ci_hi = float("nan")
            has_boot_ci = False
        ro: dict[str, Any] = {v: val for v, val in zip(vs, combo)}
        ro.update(
            {
                "lsmean": est,
                "bias": bias_val,
                "se": se,
                "df": df_use,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "has_boot_ci": has_boot_ci,
                "t_ratio": float(t_raw[idx]),
                "p_raw": float(p_raw_arr[idx]),
            }
        )
        rows.append(ro)
    return {"vars": vs, "rows": rows}


def _finalize_rm_mm_adj(item: dict[str, Any], adj_method: str) -> dict[str, Any]:
    """Apply CI correction and p-value adjustment outside the cached MM step."""
    rows_in = item["rows"]
    m_c = len(rows_in)
    p_raw_arr = np.array([float(r["p_raw"]) for r in rows_in], dtype=np.float64)
    p_adj_arr = adjust_pvalues(
        p_raw_arr, adj_method if adj_method in ("bonferroni", "sidak") else "none"
    )
    out_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(rows_in):
        nr = dict(r)
        if not nr.get("has_boot_ci"):
            df_use = float(nr["df"])
            if adj_method == "bonferroni":
                t_crit = float(stats.t.ppf(1.0 - 0.05 / (2.0 * m_c), df=df_use))
            elif adj_method == "sidak":
                t_crit = float(stats.t.ppf(0.5 + 0.5 * (0.95 ** (1.0 / m_c)), df=df_use))
            else:
                t_crit = float(stats.t.ppf(0.975, df=df_use))
            est_hat = float(nr["lsmean"])
            se_hat = float(nr["se"])
            nr["ci_lo"] = est_hat - t_crit * se_hat
            nr["ci_hi"] = est_hat + t_crit * se_hat
        nr["p"] = float(p_adj_arr[idx])
        out_rows.append(nr)
    return {"vars": item["vars"], "rows": out_rows}


@jasp.step(cache="auto")
def _rm_posthoc_base_step(
    core: dict[str, Any],
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
    between_terms: list[list[str]],
    pool_followup: bool,
    vars_raw: list[str],
) -> dict[str, Any] | None:
    """Compute pairwise RM post-hoc statistics for one term (independent of CI level / conditional flag)."""
    B_hat = core["B_hat"]
    G_b = core.get("G_b_s", core["G_b"])
    Sigma = core.get("Sigma_s", core["Sigma"])
    y_scale = float(core.get("y_scale", 1.0))
    col_scales_b = core.get("col_scales_b")
    df_err_b = core["df_err_b"]
    q_between = core["q_between"]
    ms_err_b = float(core.get("ms_err_b_s", core["ms_err_b"]))
    within_strata = core["within_strata"]
    factor_levels_b = core["factor_levels"]
    cov_means = core["cov_means"]
    rm_names = [f.name for f in rm_factors]
    all_valid_vars = set(rm_names) | set(between_factors)
    sigma_d = math.sqrt(max(float(np.mean(np.diag(Sigma))), 0.0)) * y_scale

    vs = [v for v in vars_raw if v in all_valid_vars]
    if not vs:
        return None
    ell_B_list, w_W_list, combos = _rm_cell_weights_and_labels(
        rm_factors,
        between_factors,
        covariates,
        between_terms,
        factor_levels_b,
        cov_means,
        vs,
        pl.DataFrame(),
    )
    k = len(combos)
    if k < 2:
        return None
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    jasp.check_limit(
        "pairwise comparisons",
        len(pairs),
        500,
        step_id="rm_posthoc",
        title="Post Hoc Comparisons",
    )
    is_within = any(v in rm_names for v in vs)
    lbls = [", ".join(c) for c in combos]
    mu_vec = np.array([float(ell_B_list[idx] @ B_hat @ w_W_list[idx]) for idx in range(k)], dtype=np.float64)
    df_cell = _rm_single_cell_df(
        G_b,
        Sigma,
        df_err_b,
        ell_B_list[0],
        w_W_list[0],
        pool_followup=pool_followup,
        q_between=q_between,
        ms_err_b=ms_err_b,
        within_strata=within_strata,
    )

    ests = np.empty(len(pairs), dtype=np.float64)
    ses = np.empty(len(pairs), dtype=np.float64)
    dfs = np.empty(len(pairs), dtype=np.float64)
    cds = np.empty(len(pairs), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        w_vec = np.zeros(k, dtype=np.float64)
        w_vec[i] = 1.0
        w_vec[j] = -1.0
        est_p, se_p, df_p = _rm_contrast_est_se_df(
            B_hat,
            G_b,
            Sigma,
            df_err_b,
            ell_B_list,
            w_W_list,
            w_vec,
            pool_followup=pool_followup,
            q_between=q_between,
            ms_err_b=ms_err_b,
            within_strata=within_strata,
            y_scale=y_scale,
            col_scales_b=col_scales_b,
        )
        ests[p_idx], ses[p_idx], dfs[p_idx] = est_p, se_p, df_p
        dv, _, _, _ = eff_size_cohen_d_and_ci(
            est_p,
            se_p,
            sigma_d,
            df_err_b,
            w_vec,
            mu_vec,
            df_cell,
            0.95,
            rescale_weights=False,
        )
        cds[p_idx] = dv

    with np.errstate(divide="ignore", invalid="ignore"):
        ts = np.where(ses > 0.0, ests / ses, np.nan)
    p_raw = np.where(np.isfinite(ts) & (dfs > 0.0), 2.0 * stats.t.sf(np.abs(ts), df=dfs), np.nan)
    if is_within:
        p_tukey = np.full(len(pairs), np.nan)
        p_scheffe = np.full(len(pairs), np.nan)
    else:
        p_tukey = np.where(
            np.isfinite(ts),
            stats.studentized_range.sf(np.abs(ts) * math.sqrt(2.0), k, dfs),
            np.nan,
        )
        p_scheffe = np.where(
            np.isfinite(ts),
            stats.f.sf((ts * ts) / max(k - 1, 1), max(k - 1, 1), dfs),
            np.nan,
        )
    p_bonf = adjust_pvalues(p_raw, "bonferroni")
    p_holm = adjust_pvalues(p_raw, "holm")
    p_fdr = adjust_pvalues(p_raw, "fdr")

    std_rows: list[dict[str, Any]] = []
    for idx, (i, j) in enumerate(pairs):
        std_rows.append(
            {
                "i": i,
                "j": j,
                "contrast_a": lbls[i],
                "contrast_b": lbls[j],
                "estimate": float(ests[idx]),
                "se": float(ses[idx]),
                "df": float(dfs[idx]),
                "t_ratio": float(ts[idx]),
                "cohen_d": float(cds[idx]),
                "p_raw": float(p_raw[idx]),
                "p_tukey": None if is_within else float(p_tukey[idx]),
                "p_scheffe": None if is_within else float(p_scheffe[idx]),
                "p_bonf": float(p_bonf[idx]),
                "p_holm": float(p_holm[idx]),
                "p_fdr": float(p_fdr[idx]),
            }
        )

    avgd_over = [
        nm
        for nm in [*rm_names, *between_factors]
        if nm not in vs and (nm in rm_names or any(nm in t for t in between_terms))
    ]
    return {
        "vars": vs,
        "combos": combos,
        "levels": lbls,
        "pairs": pairs,
        "is_within": is_within,
        "n_fam": k,
        "avgd_over": avgd_over,
        "standard": std_rows,
        "sigma_d": sigma_d,
        "df_err_b": df_err_b,
        "df_cell": df_cell,
        "mu_vec": mu_vec,
    }


def _finalize_rm_posthoc_ci(ph_base: dict[str, Any], ph_ci_lvl: float) -> list[dict[str, Any]]:
    k = int(ph_base["n_fam"])
    pairs = ph_base["pairs"]
    sigma_d = float(ph_base["sigma_d"])
    df_err_b = float(ph_base["df_err_b"])
    df_cell = float(ph_base["df_cell"])
    mu_vec = ph_base["mu_vec"]
    d_ci_lvl = bonferroni_confidence_level(ph_ci_lvl, k)
    out: list[dict[str, Any]] = []
    for r in ph_base["standard"]:
        nr = dict(r)
        i, j = int(r["i"]), int(r["j"])
        est = float(r["estimate"])
        se = float(r["se"])
        df_u = float(r["df"])
        tc_b = float(stats.t.ppf(1.0 - (1.0 - ph_ci_lvl) / (2.0 * len(pairs)), df=df_u))
        w_vec = np.zeros(k, dtype=np.float64)
        w_vec[i] = 1.0
        w_vec[j] = -1.0
        _, _, dlo, dhi = eff_size_cohen_d_and_ci(
            est, se, sigma_d, df_err_b, w_vec, mu_vec, df_cell, d_ci_lvl, rescale_weights=False
        )
        nr["ci_lo"] = est - tc_b * se
        nr["ci_hi"] = est + tc_b * se
        nr["cohen_d_lo"] = float(dlo)
        nr["cohen_d_hi"] = float(dhi)
        out.append(nr)
    return out


@jasp.step(cache="auto")
def _rm_posthoc_cond_step(
    core: dict[str, Any],
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
    between_terms: list[list[str]],
    pool_followup: bool,
    vars_raw: list[str],
) -> list[dict[str, Any]]:
    """Compute conditional post-hoc blocks for one interaction term (independent of CI level)."""
    B_hat = core["B_hat"]
    G_b = core.get("G_b_s", core["G_b"])
    Sigma = core.get("Sigma_s", core["Sigma"])
    y_scale = float(core.get("y_scale", 1.0))
    col_scales_b = core.get("col_scales_b")
    df_err_b = core["df_err_b"]
    q_between = core["q_between"]
    ms_err_b = float(core.get("ms_err_b_s", core["ms_err_b"]))
    within_strata = core["within_strata"]
    factor_levels_b = core["factor_levels"]
    cov_means = core["cov_means"]
    rm_names = [f.name for f in rm_factors]
    all_valid_vars = set(rm_names) | set(between_factors)
    sigma_d = math.sqrt(max(float(np.mean(np.diag(Sigma))), 0.0)) * y_scale

    vs = [v for v in vars_raw if v in all_valid_vars]
    if len(vs) < 2:
        return []
    ell_B_list, w_W_list, combos = _rm_cell_weights_and_labels(
        rm_factors,
        between_factors,
        covariates,
        between_terms,
        factor_levels_b,
        cov_means,
        vs,
        pl.DataFrame(),
    )
    k = len(combos)
    if k < 2:
        return []
    is_within = any(v in rm_names for v in vs)
    mu_vec = np.array([float(ell_B_list[idx] @ B_hat @ w_W_list[idx]) for idx in range(k)], dtype=np.float64)
    df_cell = _rm_single_cell_df(
        G_b,
        Sigma,
        df_err_b,
        ell_B_list[0],
        w_W_list[0],
        pool_followup=pool_followup,
        q_between=q_between,
        ms_err_b=ms_err_b,
        within_strata=within_strata,
    )

    cond_blocks: list[dict[str, Any]] = []
    for focus_pos, focus_var in enumerate(vs):
        other_positions = [p for p in range(len(vs)) if p != focus_pos]
        other_combos = list(
            dict.fromkeys(
                tuple(combos[idx][p] for p in other_positions) for idx in range(k)
            )
        )
        c_rows: list[dict[str, Any]] = []
        for oc in other_combos:
            sub_idxs = [
                idx for idx in range(k)
                if tuple(combos[idx][p] for p in other_positions) == oc
            ]
            sub_k = len(sub_idxs)
            if sub_k < 2:
                continue
            sub_pairs = [(a, b) for ii, a in enumerate(sub_idxs) for b in sub_idxs[ii + 1 :]]
            s_est = np.empty(len(sub_pairs), dtype=np.float64)
            s_se = np.empty(len(sub_pairs), dtype=np.float64)
            s_df = np.empty(len(sub_pairs), dtype=np.float64)
            s_cd = np.empty(len(sub_pairs), dtype=np.float64)
            for r_i, (a, b) in enumerate(sub_pairs):
                w_vec = np.zeros(k, dtype=np.float64)
                w_vec[a] = 1.0
                w_vec[b] = -1.0
                ep, sp, dfp = _rm_contrast_est_se_df(
                    B_hat,
                    G_b,
                    Sigma,
                    df_err_b,
                    ell_B_list,
                    w_W_list,
                    w_vec,
                    pool_followup=pool_followup,
                    q_between=q_between,
                    ms_err_b=ms_err_b,
                    within_strata=within_strata,
                    y_scale=y_scale,
                    col_scales_b=col_scales_b,
                )
                s_est[r_i], s_se[r_i], s_df[r_i] = ep, sp, dfp
                dv, _, _, _ = eff_size_cohen_d_and_ci(
                    ep,
                    sp,
                    sigma_d,
                    df_err_b,
                    w_vec,
                    mu_vec,
                    df_cell,
                    0.95,
                    rescale_weights=False,
                )
                s_cd[r_i] = dv
            with np.errstate(divide="ignore", invalid="ignore"):
                s_t = np.where(s_se > 0.0, s_est / s_se, np.nan)
            s_pr = np.where(np.isfinite(s_t) & (s_df > 0.0), 2.0 * stats.t.sf(np.abs(s_t), df=s_df), np.nan)
            if is_within:
                s_ptuk = np.full(len(sub_pairs), np.nan)
                s_psch = np.full(len(sub_pairs), np.nan)
            else:
                s_ptuk = np.where(
                    np.isfinite(s_t),
                    stats.studentized_range.sf(np.abs(s_t) * math.sqrt(2.0), sub_k, s_df),
                    np.nan,
                )
                s_psch = np.where(
                    np.isfinite(s_t),
                    stats.f.sf((s_t * s_t) / max(sub_k - 1, 1), max(sub_k - 1, 1), s_df),
                    np.nan,
                )
            s_pbonf = adjust_pvalues(s_pr, "bonferroni")
            s_pholm = adjust_pvalues(s_pr, "holm")
            s_pfdr = adjust_pvalues(s_pr, "fdr")
            cond_lbl = ", ".join(oc)
            for r_i, (a, b) in enumerate(sub_pairs):
                c_rows.append(
                    {
                        "a": a,
                        "b": b,
                        "n_pairs": len(sub_pairs),
                        "sub_k": sub_k,
                        "condition": cond_lbl,
                        "contrast_a": combos[a][focus_pos],
                        "contrast_b": combos[b][focus_pos],
                        "estimate": float(s_est[r_i]),
                        "se": float(s_se[r_i]),
                        "df": float(s_df[r_i]),
                        "t_ratio": float(s_t[r_i]),
                        "cohen_d": float(s_cd[r_i]),
                        "p_tukey": None if is_within else float(s_ptuk[r_i]),
                        "p_scheffe": None if is_within else float(s_psch[r_i]),
                        "p_bonf": float(s_pbonf[r_i]),
                        "p_holm": float(s_pholm[r_i]),
                        "p_fdr": float(s_pfdr[r_i]),
                    }
                )
        if c_rows:
            cond_blocks.append({"focus_var": focus_var, "rows": c_rows})
    return cond_blocks


def _finalize_rm_posthoc_cond_ci(
    cond_blocks: list[dict[str, Any]],
    ph_base: dict[str, Any],
    ph_ci_lvl: float,
) -> list[dict[str, Any]]:
    k = int(ph_base["n_fam"])
    sigma_d = float(ph_base["sigma_d"])
    df_err_b = float(ph_base["df_err_b"])
    df_cell = float(ph_base["df_cell"])
    mu_vec = ph_base["mu_vec"]
    out_blocks: list[dict[str, Any]] = []
    for cb in cond_blocks:
        new_rows: list[dict[str, Any]] = []
        for r in cb["rows"]:
            nr = dict(r)
            est_v = float(r["estimate"])
            se_v = float(r["se"])
            df_v = float(r["df"])
            n_pairs = int(r["n_pairs"])
            sub_k = int(r["sub_k"])
            s_tc = float(stats.t.ppf(1.0 - (1.0 - ph_ci_lvl) / (2.0 * n_pairs), df=df_v))
            w_vec = np.zeros(k, dtype=np.float64)
            w_vec[int(r["a"])] = 1.0
            w_vec[int(r["b"])] = -1.0
            sub_d_ci_lvl = bonferroni_confidence_level(ph_ci_lvl, sub_k)
            _, _, dlo, dhi = eff_size_cohen_d_and_ci(
                est_v, se_v, sigma_d, df_err_b, w_vec, mu_vec, df_cell, sub_d_ci_lvl, rescale_weights=False
            )
            nr["ci_lo"] = est_v - s_tc * se_v
            nr["ci_hi"] = est_v + s_tc * se_v
            nr["cohen_d_lo"] = float(dlo)
            nr["cohen_d_hi"] = float(dhi)
            new_rows.append(nr)
        out_blocks.append({"focus_var": cb["focus_var"], "rows": new_rows})
    return out_blocks


@jasp.step(cache="auto")
def _rm_contrast_item_step(
    core: dict[str, Any],
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
    between_terms: list[list[str]],
    pool_followup: bool,
    vs: list[str],
    ct: str,
    custom_contrasts_item: list[Any],
) -> dict[str, Any] | None:
    """Compute one RM contrast item (independent of sibling contrasts and CI level)."""
    B_hat = core["B_hat"]
    G_b = core.get("G_b_s", core["G_b"])
    Sigma = core.get("Sigma_s", core["Sigma"])
    y_scale = float(core.get("y_scale", 1.0))
    col_scales_b = core.get("col_scales_b")
    df_err_b = core["df_err_b"]
    q_between = core["q_between"]
    ms_err_b = float(core.get("ms_err_b_s", core["ms_err_b"]))
    within_strata = core["within_strata"]
    factor_levels_b = core["factor_levels"]
    cov_means = core["cov_means"]
    rm_names = [f.name for f in rm_factors]
    all_valid_vars = set(rm_names) | set(between_factors)
    sigma_d = math.sqrt(max(float(np.mean(np.diag(Sigma))), 0.0)) * y_scale

    if not vs or not all(v in all_valid_vars for v in vs):
        return None
    ell_B_list, w_W_list, combos = _rm_cell_weights_and_labels(
        rm_factors,
        between_factors,
        covariates,
        between_terms,
        factor_levels_b,
        cov_means,
        vs,
        pl.DataFrame(),
    )
    lvls = [", ".join(c) for c in combos] if len(vs) > 1 else [c[0] for c in combos]

    if ct == "custom":
        W, c_names, err_msg = parse_custom_contrasts(custom_contrasts_item, vs, lvls)
        if err_msg is not None:
            return {"variables": vs, "contrast": ct, "error": err_msg, "rows": [], "coef_rows": []}
    else:
        built = build_contrast_matrix(lvls, ct)
        if built is None:
            return None
        W, c_names = built

    mu_vec = np.array(
        [float(ell_B_list[idx] @ B_hat @ w_W_list[idx]) for idx in range(len(combos))],
        dtype=np.float64,
    )
    df_cell = _rm_single_cell_df(
        G_b,
        Sigma,
        df_err_b,
        ell_B_list[0],
        w_W_list[0],
        pool_followup=pool_followup,
        q_between=q_between,
        ms_err_b=ms_err_b,
        within_strata=within_strata,
    )
    show_custom_table = (ct == "custom") or (len(vs) > 1)
    rows = []
    for j, cname in enumerate(c_names):
        w_j = W[:, j]
        est, se, df_c = _rm_contrast_est_se_df(
            B_hat,
            G_b,
            Sigma,
            df_err_b,
            ell_B_list,
            w_W_list,
            w_j,
            pool_followup=pool_followup,
            q_between=q_between,
            ms_err_b=ms_err_b,
            within_strata=within_strata,
            y_scale=y_scale,
            col_scales_b=col_scales_b,
        )
        t_val = est / se if se > 0.0 else float("nan")
        p_val = (
            float(2.0 * stats.t.sf(abs(t_val), df=df_c))
            if (math.isfinite(t_val) and df_c > 0.0)
            else float("nan")
        )
        d_val, _, _, _ = eff_size_cohen_d_and_ci(
            est,
            se,
            sigma_d,
            df_err_b,
            w_j,
            mu_vec,
            df_cell,
            0.95,
            rescale_weights=True,
        )
        rows.append(
            {
                "comparison": str(j + 1) if show_custom_table else cname,
                "w_j": w_j.tolist(),
                "estimate": est,
                "se": se,
                "df": df_c,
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
        "sigma_d": sigma_d,
        "df_err_b": df_err_b,
        "df_cell": df_cell,
        "mu_vec": mu_vec,
    }


def _finalize_rm_contrast_ci(item: dict[str, Any], c_ci_lvl: float) -> dict[str, Any]:
    if item.get("error"):
        return item
    sigma_d = float(item["sigma_d"])
    df_err_b = float(item["df_err_b"])
    df_cell = float(item["df_cell"])
    mu_vec = item["mu_vec"]
    out_rows: list[dict[str, Any]] = []
    for r in item["rows"]:
        nr = dict(r)
        est = float(r["estimate"])
        se = float(r["se"])
        df_c = float(r["df"])
        w_j = np.asarray(r["w_j"], dtype=np.float64)
        t_crit = float(stats.t.ppf(0.5 + 0.5 * c_ci_lvl, df=df_c))
        _, _, d_lo, d_hi = eff_size_cohen_d_and_ci(
            est, se, sigma_d, df_err_b, w_j, mu_vec, df_cell, c_ci_lvl, rescale_weights=True
        )
        nr["ci_lo"] = est - t_crit * se
        nr["ci_hi"] = est + t_crit * se
        nr["cohen_d_lo"] = float(d_lo)
        nr["cohen_d_hi"] = float(d_hi)
        out_rows.append(nr)
    return {**item, "rows": out_rows}


@jasp.step(cache="auto")
def _rm_simple_effects_step(
    wide_df: pl.DataFrame,
    full_core: dict[str, Any],
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    within_terms: list[list[str]],
    between_terms: list[list[str]],
    sum_of_squares: str,
    pooled_error: bool,
    simple_factor: str,
    mod1: str,
    mod2: str,
) -> dict[str, Any]:
    rm_names = [f.name for f in rm_factors]
    active_model_vars = {c for t in [*within_terms, *between_terms] for c in t}
    if simple_factor not in active_model_vars:
        return {
            "error": "Moderator factors must also appear in the model terms!",
            "rows": [],
            "empty_cases": [],
        }

    mods = [mod1] + ([mod2] if mod2 else [])
    all_levels: dict[str, list[str]] = {
        **{f.name: list(f.levels) for f in rm_factors},
        **full_core["factor_levels"],
    }

    # Howell (2002) / R `.rmAnovaPooledSimpleEffectError` stratum pooling
    def _pooled_error_terms() -> tuple[float, float]:
        mod_w = [m for m in mods if m in rm_names]
        sf_base = {simple_factor} if simple_factor in rm_names else set()
        parts: list[tuple[float, float]] = []
        for r_sz in range(len(mod_w) + 1):
            for sub_m in itertools.combinations(mod_w, r_sz):
                t_set = sf_base | set(sub_m)
                if not t_set:
                    parts.append((float(full_core["between_err_ss"]), float(full_core["between_err_df"])))
                else:
                    st_hit = next(
                        (s for s in full_core["within_strata"] if set(s["w_term"]) == t_set),
                        None,
                    )
                    if st_hit is not None:
                        parts.append((float(st_hit["err_ss"]), float(st_hit["err_df"])))
        if not parts:
            return float("nan"), float("nan")
        sum_ss = sum(p_ss for p_ss, _ in parts)
        sum_df = sum(p_df for _, p_df in parts)
        satt_den = sum((p_ss * p_ss) / p_df for p_ss, p_df in parts if p_df > 0.0)
        return (
            sum_ss / sum_df if sum_df > 0.0 else float("nan"),
            (sum_ss * sum_ss) / satt_den if satt_den > 0.0 else float("nan"),
        )

    pooled_ms_err, pooled_df_err = _pooled_error_terms() if pooled_error else (float("nan"), float("nan"))

    rm_combos = list(itertools.product(*(f.levels for f in rm_factors)))
    rows: list[dict[str, Any]] = []
    empty_cases: list[str] = []

    for combo in itertools.product(*(all_levels[m] for m in mods)):
        row_obj: dict[str, Any] = {"mod1": combo[0]}
        if len(mods) == 2:
            row_obj["mod2"] = combo[1]

        sub_df = wide_df
        for m, lv in zip(mods, combo):
            if m in between_factors:
                sub_df = sub_df.filter(pl.col(m).cast(pl.String) == lv)

        w_mods = [(m, lv) for m, lv in zip(mods, combo) if m in rm_names]
        keep_cell_idxs = [
            idx
            for idx, rc in enumerate(rm_combos)
            if all(rc[rm_names.index(m)] == lv for m, lv in w_mods)
        ]
        sub_rm_factors = [f for f in rm_factors if f.name not in mods]
        sub_rm_cells = [rm_cells[i] for i in keep_cell_idxs]
        sub_b_facs = [f for f in between_factors if f not in mods]

        missing_level = (
            simple_factor in between_factors
            and (
                sub_df.height < 2
                or sub_df.get_column(simple_factor).cast(pl.String).n_unique()
                < len(all_levels[simple_factor])
            )
        )
        if sub_df.height < 2 or missing_level:
            empty_cases.append(", ".join(combo))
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
            rows.append(row_obj)
            continue

        if simple_factor in rm_names:
            sub_w_terms = [
                t for t in within_terms if not any(m in t for m in mods)
            ] or [[simple_factor]]
            if [simple_factor] not in sub_w_terms:
                sub_w_terms = [[simple_factor], *sub_w_terms]
            sub_b_terms = [
                t for t in between_terms if not any(m in t for m in mods)
            ]
            sub_core = _rm_anova_core_impl(
                sub_df,
                sub_rm_factors,
                sub_rm_cells,
                sub_b_facs,
                covariates,
                sub_w_terms,
                sub_b_terms,
                sum_of_squares,
            )
            st = next(
                (
                    s
                    for s in sub_core["within_strata"]
                    if term_key_canon(s["terms"][0]["term"]) == term_key_canon([simple_factor])
                ),
                sub_core["within_strata"][0],
            )
            t_hit = st["terms"][0]
            ss = float(t_hit["sum_sq"])
            d1 = float(t_hit["df"])
            ms = ss / d1 if d1 > 0.0 else float("nan")
            if pooled_error:
                ms_err, d2 = pooled_ms_err, pooled_df_err
            else:
                ms_err, d2 = float(st["ms_err"]), float(st["err_df"])
        else:
            rem_w_terms = [t for t in within_terms if not any(m in t for m in mods)]
            sub_b_terms = [
                t for t in between_terms if not any(m in t for m in mods)
            ] or [[simple_factor]]
            if sub_rm_factors and rem_w_terms:
                sub_core = _rm_anova_core_impl(
                    sub_df,
                    sub_rm_factors,
                    sub_rm_cells,
                    sub_b_facs,
                    covariates,
                    rem_w_terms,
                    sub_b_terms,
                    sum_of_squares,
                )
                hit_b = next(
                    (b for b in sub_core["between_terms"] if term_key_canon(b["term"]) == term_key_canon([simple_factor])),
                    None,
                )
                if hit_b is None:
                    ss = d1 = ms = ms_err = d2 = float("nan")
                else:
                    ss = float(hit_b["sum_sq"])
                    d1 = float(hit_b["df"])
                    ms = float(hit_b["mean_sq"])
                    if pooled_error:
                        ms_err, d2 = pooled_ms_err, pooled_df_err
                    else:
                        ms_err = float(sub_core["ms_err_b"])
                        d2 = float(sub_core["between_err_df"])
            else:
                # Stack sub_rm_cells in long format matching R performBetweenAnova
                sub_stacked = pl.concat([sub_df for _ in sub_rm_cells]) if len(sub_rm_cells) > 1 else sub_df
                y_long = np.concatenate(
                    [
                        np.asarray(sub_df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
                        for c in sub_rm_cells
                    ]
                )
                X_s, idxs_s, _ = build_design_matrix(
                    sub_stacked,
                    sub_b_facs,
                    covariates,
                    sub_b_terms,
                    factor_levels={bf: all_levels[bf] for bf in sub_b_facs},
                    include_intercept=True,
                )
                _, _, b_list, sspe_s, d2_s = _ssp_for_between_terms(
                    X_s, idxs_s, sub_b_terms, y_long[:, None], sum_of_squares
                )
                hit_b = next(
                    (item for item in b_list if term_key_canon(item[0]) == term_key_canon([simple_factor])),
                    None,
                )
                if hit_b is None:
                    ss = d1 = ms = ms_err = d2 = float("nan")
                else:
                    ss = float(hit_b[1][0, 0])
                    d1 = float(hit_b[2])
                    ms = ss / d1 if d1 > 0.0 else float("nan")
                    if pooled_error:
                        ms_err, d2 = pooled_ms_err, pooled_df_err
                    else:
                        ms_err = float(sspe_s[0, 0]) / float(d2_s) if d2_s > 0 else float("nan")
                        d2 = float(d2_s)

        fv = ms / ms_err if (math.isfinite(ms) and math.isfinite(ms_err) and ms_err > 0.0) else float("nan")
        pv = float(stats.f.sf(fv, d1, d2)) if (math.isfinite(fv) and math.isfinite(d2) and d2 > 0.0) else float("nan")
        p_eta = (fv * d1) / (fv * d1 + d2) if math.isfinite(fv) else float("nan")
        p_omg = (
            max((d1 * (fv - 1.0)) / (d1 * (fv - 1.0) + d2 + d1 + 1.0), 0.0)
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
    return {"error": None, "rows": rows, "empty_cases": empty_cases}


@jasp.step(cache="auto")
def _rm_friedman_step(
    wide_df: pl.DataFrame,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    within_var: str,
    want_conover: bool,
) -> dict[str, Any]:
    if len(rm_factors) > 1:
        return {
            "error": (
                "Not an unreplicated complete block design. "
                "The Friedman test is only available as an alternative to one-way RM ANOVA."
            ),
            "chi_sq": float("nan"),
            "df": 0,
            "p": float("nan"),
            "kendall_w": float("nan"),
            "conover": None,
        }

    lvls = list(rm_factors[0].levels)
    y_mat = np.column_stack(
        [
            np.asarray(wide_df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
            for c in rm_cells
        ]
    )
    n, k = y_mat.shape
    rmat = np.apply_along_axis(stats.rankdata, 1, y_mat)
    R_sum = np.sum(rmat, axis=0)
    ties_term = 0.0
    for i_r in range(n):
        _, cnts = np.unique(rmat[i_r], return_counts=True)
        ties_term += float(np.sum(cnts ** 3 - cnts))
    ss_cols = float(np.sum((R_sum - float(n) * float(k + 1) / 2.0) ** 2))
    denom_f = float(n * k * (k + 1)) - ties_term / float(max(k - 1, 1))
    chi_sq = (12.0 * ss_cols / denom_f) if (denom_f > 0.0 and k >= 2) else float("nan")
    df_f = k - 1
    p_f = float(stats.chi2.sf(chi_sq, df_f)) if math.isfinite(chi_sq) else float("nan")
    kendall_w = chi_sq / float(n * (k - 1)) if (math.isfinite(chi_sq) and n > 0 and k > 1) else float("nan")

    conover_rows: list[dict[str, Any]] | None = None
    if want_conover and k >= 2:
        A = float(np.sum(rmat * rmat))
        B = float(np.sum(R_sum * R_sum)) / float(n)
        df_c = (n - 1) * (k - 1)
        se_c = math.sqrt(max((2.0 * n * (A - B)) / float(df_c), 0.0)) if df_c > 0 else 0.0
        conover_rows = []
        p_raw: list[float] = []
        for i in range(k):
            y1 = y_mat[:, i]
            for j in range(i + 1, k):
                y2 = y_mat[:, j]
                t_val = abs(float(R_sum[i] - R_sum[j])) / se_c if se_c > 0.0 else float("nan")
                pv = (
                    float(2.0 * stats.t.sf(t_val, df=df_c))
                    if (math.isfinite(t_val) and df_c > 0)
                    else float("nan")
                )
                diff_d = y1 - y2
                nz = diff_d != 0.0
                d_nz = diff_d[nz]
                nd = len(d_nz)
                if nd > 0:
                    abs_rk = stats.rankdata(np.abs(d_nz), method="average")
                    w_plus = float(np.sum(abs_rk[d_nz > 0.0]))
                    max_w = float(nd * (nd + 1)) / 2.0
                    rbs = float((w_plus / max_w) * 2.0 - 1.0)
                else:
                    rbs = 0.0
                p_raw.append(pv)
                conover_rows.append(
                    {
                        "group_a": lvls[i],
                        "group_b": lvls[j],
                        "t_stat": t_val,
                        "df": int(df_c),
                        "w_i": float(R_sum[i]),
                        "w_j": float(R_sum[j]),
                        "rbs": rbs,
                        "p": pv,
                    }
                )
        p_arr = np.array(p_raw, dtype=np.float64)
        p_bonf = adjust_pvalues(p_arr, "bonferroni")
        p_holm = adjust_pvalues(p_arr, "holm")
        for idx, r in enumerate(conover_rows):
            r["p_bonf"] = float(p_bonf[idx])
            r["p_holm"] = float(p_holm[idx])

    return {
        "error": None,
        "chi_sq": chi_sq,
        "df": int(df_f),
        "p": p_f,
        "kendall_w": kendall_w,
        "conover": conover_rows,
    }


# ── Analysis Entry Point ─────────────────────────────────────────────────────


@jasp.analysis("AnovaRepeatedMeasures", options_model=AnovaRepeatedMeasuresOptions)
def anova_repeated_measures(
    data: jasp.Dataset, opts: AnovaRepeatedMeasuresOptions
) -> jasp.Report:
    """Classical Repeated Measures ANOVA powered by NumPy/SciPy/Polars and jasp-graphs."""
    report = jasp.Report()

    n_expected = 1
    for f in opts.repeatedMeasuresFactors:
        n_expected *= max(len(f.levels), 0)
    ready = (
        len(opts.repeatedMeasuresFactors) >= 1
        and n_expected >= 2
        and len(opts.repeatedMeasuresCells) == n_expected
        and all(bool(c) for c in opts.repeatedMeasuresCells)
    )
    if not ready:
        report.callout(
            "hint",
            "Define Repeated Measures Factors and assign all Repeated Measures Cells to run Repeated Measures ANOVA.",
            level="info",
            title="Repeated Measures ANOVA",
        )
        return report

    for f in opts.repeatedMeasuresFactors:
        if len(f.levels) < 2:
            raise ValueError(f"Repeated measures factor '{f.name}' must have at least 2 levels.")
    if len(set(opts.repeatedMeasuresCells)) != len(opts.repeatedMeasuresCells):
        raise ValueError("Duplicate variables cannot be assigned to repeated measures cells.")

    req_cols = list(
        dict.fromkeys(
            [*opts.repeatedMeasuresCells, *opts.betweenSubjectFactors, *opts.covariates]
        )
    )
    display_map = build_display_map(data, req_cols)
    for f in opts.repeatedMeasuresFactors:
        display_map[f.name] = f.name

    sub = data.select(req_cols)
    raw_df = sub.to_polars()
    raw_rids = sub.base_row_ids()
    if raw_rids is None or len(raw_rids) != raw_df.height:
        raw_rids = list(range(raw_df.height))

    valid_exprs: list[pl.Expr] = [
        pl.col(c).cast(pl.Float64).is_finite()
        for c in [*opts.repeatedMeasuresCells, *opts.covariates]
    ] + [pl.col(bf).is_not_null() for bf in opts.betweenSubjectFactors]
    mask_series = raw_df.select(pl.all_horizontal(valid_exprs).alias("__ok")).get_column("__ok")
    ok_list = mask_series.to_list()
    wide_df = raw_df.filter(mask_series)
    rids_clean = [int(rid) for rid, ok in zip(raw_rids, ok_list) if ok]

    if wide_df.height < 3:
        raise ValueError("Not enough complete subjects for Repeated Measures ANOVA.")

    rm_names = [f.name for f in opts.repeatedMeasuresFactors]
    w_terms = [
        t.components
        for t in (opts.withinModelTerms or default_model_terms(rm_names))
    ]
    b_terms = (
        [
            t.components
            for t in (
                opts.betweenModelTerms
                or default_model_terms(opts.betweenSubjectFactors, opts.covariates)
            )
        ]
        if (opts.betweenSubjectFactors or opts.covariates)
        else []
    )

    core = _rm_anova_core_step(
        wide_df,
        opts.repeatedMeasuresFactors,
        opts.repeatedMeasuresCells,
        opts.betweenSubjectFactors,
        opts.covariates,
        w_terms,
        b_terms,
        opts.sumOfSquares,
    )

    want_gg = opts.sphericityCorrectionGreenhouseGeisser
    want_hf = opts.sphericityCorrectionHuynhFeldt
    want_none = opts.sphericityCorrectionNone or (not want_gg and not want_hf)
    corrs = [
        c
        for flag, c in (
            (want_none, "None"),
            (want_gg, "Greenhouse-Geisser"),
            (want_hf, "Huynh-Feldt"),
        )
        if flag
    ]
    show_sph_col = want_gg or want_hf
    es_ci_lvl = opts.effectSizeCiLevel
    es_pct = int(round(es_ci_lvl * 100))
    ss_roman = {"type1": "I", "type2": "II", "type3": "III"}[opts.sumOfSquares]
    ss_total_s = float(core.get("total_all_ss_s", core["total_all_ss"]))
    ss_err_all_s = float(core.get("total_err_ss_s", core["total_err_ss"]))
    ms_eb = core["ms_err_b"]
    ms_eb_s = float(core.get("ms_err_b_s", ms_eb))
    n_subj = core["n_subjects"]

    # ── 1. Within Subjects Effects Table ────────────────────────────────────
    # Match Classic JASP / afex::aov_car(observed = NULL): continuous covariates are
    # nuisance terms rather than observed factors in generalized eta-squared (η²G).
    b_err_ss = float(core["between_err_ss"])
    b_err_ss_s = float(core.get("between_err_ss_s", b_err_ss))
    b_err_df = float(core["between_err_df"])

    w_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="cases", label="Cases", type="string")]
    if show_sph_col:
        w_cols.append(
            jasp.TableColumn(key="correction", label="Sphericity Correction", type="string")
        )
    w_cols.extend(
        [
            jasp.TableColumn(key="sum_sq", label="Sum of Squares", type="number"),
            jasp.TableColumn(key="df", label="df", type="number" if show_sph_col else "int"),
            jasp.TableColumn(key="mean_sq", label="Mean Square", type="number"),
            jasp.TableColumn(key="f_val", label="F", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
    )
    if opts.vovkSellke:
        w_cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
    if opts.effectSizeEstimates:
        if opts.effectSizeEtaSquared:
            w_cols.append(jasp.TableColumn(key="eta", label="η²", type="number"))
        if opts.effectSizePartialEtaSquared:
            w_cols.append(jasp.TableColumn(key="partial_eta", label="η²ₚ", type="number"))
        if opts.effectSizeGeneralEtaSquared:
            w_cols.append(jasp.TableColumn(key="gen_eta", label="η²G", type="number"))
        if opts.effectSizeOmegaSquared:
            w_cols.append(jasp.TableColumn(key="omega", label="ω²", type="number"))
        if opts.effectSizePartialOmegaSquared:
            w_cols.append(jasp.TableColumn(key="partial_omega", label="ω²ₚ", type="number"))

    wk = [c.key for c in w_cols]
    w_rows_out: list[dict[str, Any]] = []
    for st in core["within_strata"]:
        err_ss = float(st["err_ss"])
        err_ss_s = float(st.get("err_ss_s", err_ss))
        err_df = float(st["err_df"])
        ms_err = float(st["ms_err"])
        ms_err_s = float(st.get("ms_err_s", ms_err))
        for t in st["terms"]:
            ss_t = float(t["sum_sq"])
            ss_t_s = float(t.get("sum_sq_s", ss_t))
            ndf = float(t["df"])
            f_val = float(t["f_val"])
            eta = ss_t_s / ss_total_s if ss_total_s > 0.0 else float("nan")
            p_eta = ss_t_s / (ss_t_s + err_ss_s) if (ss_t_s + err_ss_s) > 0.0 else float("nan")
            g_denom = ss_t_s + ss_err_all_s
            g_eta = ss_t_s / g_denom if g_denom > 0.0 else float("nan")
            omg_raw = (ss_t_s - ndf * ms_err_s) / (ss_total_s + ms_eb_s) if (ss_total_s + ms_eb_s) > 0.0 else float("nan")
            omg = max(omg_raw, 0.0) if math.isfinite(omg_raw) else float("nan")
            denom_po = ss_t_s + err_ss_s + b_err_ss_s + ms_eb_s
            pomg_raw = (ss_t_s - ndf * ms_err_s) / denom_po if denom_po > 0.0 else float("nan")
            pomg = max(pomg_raw, 0.0) if math.isfinite(pomg_raw) else float("nan")
            for cc in corrs:
                eps = (
                    st["gg_eps"]
                    if cc == "Greenhouse-Geisser"
                    else (st["hf_eps"] if cc == "Huynh-Feldt" else 1.0)
                )
                ndf_c = ndf if cc == "None" else ndf * eps
                ddf_c = err_df if cc == "None" else err_df * eps
                ms_c = ss_t / ndf_c if ndf_c > 0.0 else float("nan")
                p_c = (
                    float(stats.f.sf(f_val, ndf_c, ddf_c))
                    if (math.isfinite(f_val) and ndf_c > 0.0 and ddf_c > 0.0)
                    else float("nan")
                )
                row = {
                    "cases": term_display_str(t["term"], display_map),
                    "correction": cc,
                    "sum_sq": ss_t,
                    "df": ndf_c if show_sph_col else int(round(ndf_c)),
                    "mean_sq": ms_c,
                    "f_val": f_val,
                    "p": p_c,
                    "mpr": vovk_sellke_mpr(p_c),
                    "eta": eta,
                    "partial_eta": p_eta,
                    "gen_eta": g_eta,
                    "omega": omg,
                    "partial_omega": pomg,
                }
                w_rows_out.append(sanitize_row({k: row.get(k) for k in wk}))
        for cc in corrs:
            eps = (
                st["gg_eps"]
                if cc == "Greenhouse-Geisser"
                else (st["hf_eps"] if cc == "Huynh-Feldt" else 1.0)
            )
            df_r = err_df if cc == "None" else err_df * eps
            ms_r = err_ss / df_r if df_r > 0.0 else float("nan")
            r_row = {
                "cases": "Residuals",
                "correction": cc,
                "sum_sq": err_ss,
                "df": df_r if show_sph_col else int(round(df_r)),
                "mean_sq": ms_r,
                "f_val": None,
                "p": None,
                "mpr": None,
                "eta": None,
                "partial_eta": None,
                "gen_eta": None,
                "omega": None,
                "partial_omega": None,
            }
            w_rows_out.append(sanitize_row({k: r_row.get(k) for k in wk}))

    report.table(
        "within",
        "Within Subjects Effects",
        columns=w_cols,
        rows=w_rows_out,
        footnotes=[jasp.Footnote(id="fn_wss", text=f"Type {ss_roman} Sum of Squares")],
    )

    # ── 2. Between Subjects Effects Table ───────────────────────────────────
    b_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="cases", label="Cases", type="string"),
        jasp.TableColumn(key="sum_sq", label="Sum of Squares", type="number"),
        jasp.TableColumn(key="df", label="df", type="int"),
        jasp.TableColumn(key="mean_sq", label="Mean Square", type="number"),
        jasp.TableColumn(key="f_val", label="F", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    has_between_facs = bool(opts.betweenSubjectFactors)
    if opts.vovkSellke and has_between_facs:
        b_cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
    if opts.effectSizeEstimates and has_between_facs:
        if opts.effectSizeEtaSquared:
            b_cols.append(jasp.TableColumn(key="eta", label="η²", type="number"))
        if opts.effectSizePartialEtaSquared:
            b_cols.append(jasp.TableColumn(key="partial_eta", label="η²ₚ", type="number"))
        if opts.effectSizeGeneralEtaSquared:
            b_cols.append(jasp.TableColumn(key="gen_eta", label="η²G", type="number"))
        if opts.effectSizeOmegaSquared:
            b_cols.append(jasp.TableColumn(key="omega", label="ω²", type="number"))
        if opts.effectSizePartialOmegaSquared:
            b_cols.append(jasp.TableColumn(key="partial_omega", label="ω²ₚ", type="number"))

    bk = [c.key for c in b_cols]
    b_rows_out: list[dict[str, Any]] = []
    for bt in core["between_terms"]:
        ss_b = float(bt["sum_sq"])
        ss_b_s = float(bt.get("sum_sq_s", ss_b))
        ndf = float(bt["df"])
        p_b = float(bt["p"])
        eta = ss_b_s / ss_total_s if ss_total_s > 0.0 else float("nan")
        p_eta = ss_b_s / (ss_b_s + b_err_ss_s) if (ss_b_s + b_err_ss_s) > 0.0 else float("nan")
        g_denom = ss_b_s + ss_err_all_s
        g_eta = ss_b_s / g_denom if g_denom > 0.0 else float("nan")
        omg_raw = (ss_b_s - ndf * ms_eb_s) / (ss_total_s + ms_eb_s) if (ss_total_s + ms_eb_s) > 0.0 else float("nan")
        omg = max(omg_raw, 0.0) if math.isfinite(omg_raw) else float("nan")
        denom_po_b = ss_b_s + b_err_ss_s + ms_eb_s
        pomg_raw = (ss_b_s - ndf * ms_eb_s) / denom_po_b if denom_po_b > 0.0 else float("nan")
        pomg = max(pomg_raw, 0.0) if math.isfinite(pomg_raw) else float("nan")
        row = {
            "cases": term_display_str(bt["term"], display_map),
            "sum_sq": ss_b,
            "df": int(round(ndf)),
            "mean_sq": bt["mean_sq"],
            "f_val": bt["f_val"],
            "p": p_b,
            "mpr": vovk_sellke_mpr(p_b),
            "eta": eta,
            "partial_eta": p_eta,
            "gen_eta": g_eta,
            "omega": omg,
            "partial_omega": pomg,
        }
        b_rows_out.append(sanitize_row({k: row.get(k) for k in bk}))
    b_res_row = {
        "cases": "Residuals",
        "sum_sq": b_err_ss,
        "df": int(round(b_err_df)),
        "mean_sq": ms_eb,
        "f_val": None,
        "p": None,
        "mpr": None,
        "eta": None,
        "partial_eta": None,
        "gen_eta": None,
        "omega": None,
        "partial_omega": None,
    }
    b_rows_out.append(sanitize_row({k: b_res_row.get(k) for k in bk}))
    report.table(
        "between",
        "Between Subjects Effects",
        columns=b_cols,
        rows=b_rows_out,
        footnotes=[jasp.Footnote(id="fn_bss", text=f"Type {ss_roman} Sum of Squares")],
    )

    # ── 3. Sphericity & Levene's Tests ──────────────────────────────────────
    if opts.sphericityTests and core["sph_rows"]:
        s_cols = [
            jasp.TableColumn(key="cases", label="Within Subjects Effect", type="string"),
            jasp.TableColumn(key="mauchly_w", label="Mauchly's W", type="number"),
            jasp.TableColumn(key="approx_chi", label="Approx. χ²", type="number"),
            jasp.TableColumn(key="df_sphericity", label="df", type="int"),
            jasp.TableColumn(key="p", label="p-value", type="pvalue"),
            jasp.TableColumn(key="gg_eps", label="Greenhouse-Geisser ε", type="number"),
            jasp.TableColumn(key="hf_eps", label="Huynh-Feldt ε", type="number"),
            jasp.TableColumn(key="lb_eps", label="Lower Bound ε", type="number"),
        ]
        s_rows = [
            sanitize_row(
                {
                    "cases": term_display_str(r["term"], display_map),
                    "mauchly_w": r["mauchly_w"],
                    "approx_chi": r["approx_chi"],
                    "df_sphericity": r["df_sphericity"],
                    "p": r["p"],
                    "gg_eps": r["gg_eps"],
                    "hf_eps": r["hf_eps"],
                    "lb_eps": r["lb_eps"],
                }
            )
            for r in core["sph_rows"]
        ]
        report.table(
            "assumptions/sphericity", "Test of Sphericity", columns=s_cols, rows=s_rows
        )

    if opts.homogeneityTests and opts.betweenSubjectFactors:
        levene_rows = _rm_levene_step(
            wide_df,
            opts.repeatedMeasuresCells,
            opts.betweenSubjectFactors,
            opts.covariates,
            core["factor_levels"],
        )
        if levene_rows:
            lv_cols = [
                jasp.TableColumn(key="cell", label="", type="string"),
                jasp.TableColumn(key="f_val", label="F", type="number"),
                jasp.TableColumn(key="df1", label="df1", type="int"),
                jasp.TableColumn(key="df2", label="df2", type="int"),
                jasp.TableColumn(key="p", label="p", type="pvalue"),
            ]
            if opts.vovkSellke:
                lv_cols.append(jasp.TableColumn(key="mpr", label="VS-MPR", type="number"))
            lk = [c.key for c in lv_cols]
            lv_out = []
            for r in levene_rows:
                row = {
                    **r,
                    "cell": display_map.get(r["cell"], jg.decode_label(r["cell"])),
                    "mpr": vovk_sellke_mpr(r["p"]),
                }
                lv_out.append(sanitize_row({k: row.get(k) for k in lk}))
            report.table(
                "assumptions/levene",
                "Test for Equality of Variances (Levene's)",
                columns=lv_cols,
                rows=lv_out,
            )

    # ── 4. Descriptives Table (O(1) cell summary from wide_df) ──────────────
    # Build long cell summary once if needed by descriptives or plots
    need_long_summary = (
        opts.descriptives
        or bool(opts.descriptivePlotHorizontalAxis)
        or bool(opts.barPlotHorizontalAxis)
    )
    all_fac_cols = [*rm_names, *opts.betweenSubjectFactors]
    all_fac_levels: dict[str, list[str]] = {
        **{f.name: list(f.levels) for f in opts.repeatedMeasuresFactors},
        **core["factor_levels"],
    }

    def _build_long_for_plots() -> tuple[np.ndarray, pl.DataFrame, list[int]]:
        rm_combos = list(itertools.product(*(f.levels for f in opts.repeatedMeasuresFactors)))
        y_parts: list[np.ndarray] = []
        fac_cols_data: dict[str, list[str]] = {c: [] for c in all_fac_cols}
        rids_long: list[int] = []
        bt_vals = {
            bf: wide_df.get_column(bf).cast(pl.String).to_list()
            for bf in opts.betweenSubjectFactors
        }
        n_s = wide_df.height
        for c_col, tup in zip(opts.repeatedMeasuresCells, rm_combos):
            y_parts.append(
                np.asarray(wide_df.get_column(c_col).cast(pl.Float64).to_numpy(), dtype=np.float64)
            )
            rids_long.extend(rids_clean)
            for f_name, lv in zip(rm_names, tup):
                fac_cols_data[f_name].extend([lv] * n_s)
            for bf in opts.betweenSubjectFactors:
                fac_cols_data[bf].extend(bt_vals[bf])
        return np.concatenate(y_parts), pl.DataFrame(fac_cols_data), rids_long

    if opts.descriptives:
        # Compute directly from wide cell summaries without duplicating big tables
        rm_combos = list(itertools.product(*(f.levels for f in opts.repeatedMeasuresFactors)))
        d_rows: list[dict[str, Any]] = []
        if opts.betweenSubjectFactors:
            b_combos = list(
                itertools.product(*(core["factor_levels"][bf] for bf in opts.betweenSubjectFactors))
            )
            for rc, c_col in zip(rm_combos, opts.repeatedMeasuresCells):
                for bc in b_combos:
                    mask = pl.all_horizontal(
                        [
                            pl.col(bf).cast(pl.String) == lv
                            for bf, lv in zip(opts.betweenSubjectFactors, bc)
                        ]
                    )
                    arr = np.asarray(
                        wide_df.filter(mask).get_column(c_col).cast(pl.Float64).to_numpy(),
                        dtype=np.float64,
                    )
                    if len(arr) == 0:
                        continue
                    mean = float(np.mean(arr))
                    sd = safe_std(arr, ddof=1) if len(arr) > 1 else float("nan")
                    se = sd / math.sqrt(len(arr)) if math.isfinite(sd) else float("nan")
                    row = {fn: lv for fn, lv in zip(rm_names, rc)}
                    row.update({bf: lv for bf, lv in zip(opts.betweenSubjectFactors, bc)})
                    row.update(
                        {
                            "n": int(len(arr)),
                            "mean": mean,
                            "sd": sd,
                            "se": se,
                            "cv": sd / mean if (math.isfinite(sd) and mean != 0.0) else float("nan"),
                        }
                    )
                    d_rows.append(sanitize_row(row))
        else:
            for rc, c_col in zip(rm_combos, opts.repeatedMeasuresCells):
                arr = np.asarray(
                    wide_df.get_column(c_col).cast(pl.Float64).to_numpy(), dtype=np.float64
                )
                mean = float(np.mean(arr))
                sd = safe_std(arr, ddof=1) if len(arr) > 1 else float("nan")
                se = sd / math.sqrt(len(arr)) if math.isfinite(sd) else float("nan")
                row = {fn: lv for fn, lv in zip(rm_names, rc)}
                row.update(
                    {
                        "n": int(len(arr)),
                        "mean": mean,
                        "sd": sd,
                        "se": se,
                        "cv": sd / mean if (math.isfinite(sd) and mean != 0.0) else float("nan"),
                    }
                )
                d_rows.append(sanitize_row(row))
        d_cols = [
            jasp.TableColumn(
                key=fn,
                label=display_map.get(fn, jg.decode_label(fn)),
                type="string",
                combineAbove=(i < len(all_fac_cols) - 1),
            )
            for i, fn in enumerate(all_fac_cols)
        ] + [
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="se", label="SE", type="number"),
            jasp.TableColumn(key="cv", label="Coefficient of variation", type="number"),
        ]
        report.table("descriptives", "Descriptives", columns=d_cols, rows=d_rows)

    # ── 5. Follow-up Marginal Means, Post Hoc, Contrasts (looped outside per item) ──
    contrasts_spec = [
        {"variable": c.variable, "contrast": c.contrast}
        for c in opts.contrasts
        if c.variable and c.contrast != "none"
    ]
    if opts.marginalMeanTerms or opts.postHocTerms or contrasts_spec:
        is_boot_mm = bool(opts.marginalMeanBootstrap)
        boot_cores_mm: list[np.ndarray] | None = None
        if opts.marginalMeanTerms and is_boot_mm and opts.marginalMeanBootstrapSamples >= 2:
            boot_cores_mm = _rm_mm_bootstrap_step(
                wide_df,
                opts.repeatedMeasuresFactors,
                opts.repeatedMeasuresCells,
                opts.betweenSubjectFactors,
                opts.covariates,
                w_terms,
                b_terms,
                opts.sumOfSquares,
                core["factor_levels"],
                opts.marginalMeanBootstrapSamples,
            )

        mm_items: list[dict[str, Any]] = []
        for vars_raw in opts.marginalMeanTerms:
            mm_raw = _rm_mm_term_step(
                core,
                opts.repeatedMeasuresFactors,
                opts.betweenSubjectFactors,
                opts.covariates,
                b_terms,
                opts.poolErrorTermFollowup,
                vars_raw,
                boot_cores_mm,
            )
            if mm_raw is not None:
                mm_items.append(_finalize_rm_mm_adj(mm_raw, opts.marginalMeanCiCorrection))

        ph_items: list[dict[str, Any]] = []
        for vars_raw in opts.postHocTerms:
            ph_base = _rm_posthoc_base_step(
                core,
                opts.repeatedMeasuresFactors,
                opts.betweenSubjectFactors,
                opts.covariates,
                b_terms,
                opts.poolErrorTermFollowup,
                vars_raw,
            )
            if ph_base is None:
                continue
            std_rows = _finalize_rm_posthoc_ci(ph_base, opts.postHocCiLevel)
            cond_blocks: list[dict[str, Any]] = []
            if opts.postHocConditionalTable and len(ph_base["vars"]) >= 2:
                cond_raw = _rm_posthoc_cond_step(
                    core,
                    opts.repeatedMeasuresFactors,
                    opts.betweenSubjectFactors,
                    opts.covariates,
                    b_terms,
                    opts.poolErrorTermFollowup,
                    vars_raw,
                )
                cond_blocks = _finalize_rm_posthoc_cond_ci(
                    cond_raw, ph_base, opts.postHocCiLevel
                )
            ph_items.append(
                {
                    "vars": ph_base["vars"],
                    "levels": ph_base["levels"],
                    "pairs": ph_base["pairs"],
                    "is_within": ph_base["is_within"],
                    "n_fam": ph_base["n_fam"],
                    "avgd_over": ph_base["avgd_over"],
                    "standard": std_rows,
                    "conditional": cond_blocks,
                }
            )

        c_items: list[dict[str, Any]] = []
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
            c_raw = _rm_contrast_item_step(
                core,
                opts.repeatedMeasuresFactors,
                opts.betweenSubjectFactors,
                opts.covariates,
                b_terms,
                opts.poolErrorTermFollowup,
                vs_c,
                ct_c,
                matched_custom,
            )
            if c_raw is not None:
                c_items.append(_finalize_rm_contrast_ci(c_raw, opts.contrastCiLevel))

        fu = {"mm": mm_items, "ph": ph_items, "contrasts": c_items}
        for item in fu["mm"]:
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

        ph_pct = int(round(opts.postHocCiLevel * 100))

        def _sig(pv: float | None) -> str:
            if pv is None or not math.isfinite(pv):
                return ""
            if pv < 0.001:
                return "***"
            if pv < 0.01:
                return "**"
            if pv < 0.05:
                return "*"
            return ""

        for item in fu["ph"]:
            vs = item["vars"]
            t_lbl = term_display_str(vs, display_map)
            t_id = "_".join(clean_slug(v) for v in vs)
            is_w_ph = bool(item.get("is_within"))
            p_cols = [
                jasp.TableColumn(key="contrast_a", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="contrast_b", label="", type="string"),
                jasp.TableColumn(key="estimate", label="Mean Difference", type="number"),
            ]
            if opts.postHocCi:
                p_cols.extend(
                    [
                        jasp.TableColumn(key="ci_lo", label=f"{ph_pct}% CI Lower", type="number"),
                        jasp.TableColumn(key="ci_hi", label=f"{ph_pct}% CI Upper", type="number"),
                    ]
                )
            p_cols.extend(
                [
                    jasp.TableColumn(key="se", label="SE", type="number"),
                    jasp.TableColumn(key="df", label="df", type="number"),
                    jasp.TableColumn(key="t_ratio", label="t", type="number"),
                ]
            )
            if opts.postHocEffectSize:
                p_cols.append(jasp.TableColumn(key="cohen_d", label="Cohen's d", type="number"))
                if opts.postHocCi:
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
            corr_specs = [
                (opts.postHocCorrectionTukey, "p_tukey", "p_tukey"),
                (opts.postHocCorrectionScheffe, "p_scheffe", "p_scheffe"),
                (opts.postHocCorrectionBonferroni, "p_bonf", "p_bonf"),
                (opts.postHocCorrectionHolm, "p_holm", "p_holm"),
                (opts.postHocCorrectionFdr, "p_fdr", "p_fdr"),
            ]
            active_pkeys = [
                key
                for enabled, key, _ in corr_specs
                if enabled and not (is_w_ph and key in ("p_tukey", "p_scheffe"))
            ]
            for enabled, key, lbl in corr_specs:
                if enabled:
                    p_cols.append(jasp.TableColumn(key=key, label=lbl, type="pvalue"))
            if opts.postHocSignificanceFlag and active_pkeys:
                p_cols.append(jasp.TableColumn(key="sig", label="", type="string"))
            pk = [c.key for c in p_cols]
            primary_pkey = active_pkeys[0] if active_pkeys else "p_raw"
            ph_rows_out = []
            for r in item["standard"]:
                row = dict(r)
                if opts.postHocSignificanceFlag and active_pkeys:
                    row["sig"] = _sig(row.get(primary_pkey, r["p_raw"]))
                ph_rows_out.append(sanitize_row({k: row.get(k) for k in pk}))

            ph_notes: list[str] = []
            if is_w_ph and (opts.postHocCorrectionTukey or opts.postHocCorrectionScheffe):
                bad = [nm for flag, nm in ((opts.postHocCorrectionTukey, "Tukey"), (opts.postHocCorrectionScheffe, "Scheffe")) if flag]
                ph_notes.append(
                    f"{' and '.join(bad)} corrected p-values are not appropriate for repeated measures post-hoc tests (Maxwell, 1980; Field, 2012)."
                )
            if item.get("avgd_over"):
                avg_disp = [display_map.get(v, jg.decode_label(v)) for v in item["avgd_over"]]
                ph_notes.append(f"Results are averaged over the levels of: {', '.join(avg_disp)}")

            report.table(
                f"posthoc/{t_id}",
                f"Post Hoc Comparisons - {t_lbl}",
                columns=p_cols,
                rows=ph_rows_out,
                footnotes=make_footnotes(ph_notes, f"fn_ph_{t_id}"),
            )

            if opts.postHocConditionalTable and item["conditional"]:
                for cb in item["conditional"]:
                    fv = cb["focus_var"]
                    fv_disp = display_map.get(fv, jg.decode_label(fv))
                    c_cols = [
                        jasp.TableColumn(key="condition", label="Condition", type="string", combineAbove=True),
                        *p_cols,
                    ]
                    ck = [c.key for c in c_cols]
                    c_out = []
                    for r in cb["rows"]:
                        row = dict(r)
                        if opts.postHocSignificanceFlag and active_pkeys:
                            row["sig"] = _sig(row.get(primary_pkey))
                        c_out.append(sanitize_row({k: row.get(k) for k in ck}))
                    report.table(
                        f"posthoc/cond_{t_id}_{clean_slug(fv)}",
                        f"Conditional Post Hoc Comparisons - {fv_disp}",
                        columns=c_cols,
                        rows=c_out,
                        footnotes=make_footnotes(ph_notes, f"fn_phc_{t_id}_{clean_slug(fv)}"),
                    )

            if opts.postHocLetterTable:
                p_vec = np.array(
                    [float(r.get(primary_pkey, r["p_raw"]) or 1.0) for r in item["standard"]],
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

        cpct = int(round(opts.contrastCiLevel * 100))
        for item in fu["contrasts"]:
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

    # ── 6. Simple Main Effects ──────────────────────────────────────────────
    sf = opts.simpleMainEffectFactor
    m1 = opts.simpleMainEffectModeratorFactorOne
    m2 = opts.simpleMainEffectModeratorFactorTwo
    if sf and m1 and sf in all_fac_cols and m1 in all_fac_cols:
        use_m2 = m2 if (m2 and m2 in all_fac_cols and m2 != m1) else ""
        se_res = _rm_simple_effects_step(
            wide_df,
            core,
            opts.repeatedMeasuresFactors,
            opts.repeatedMeasuresCells,
            opts.betweenSubjectFactors,
            opts.covariates,
            w_terms,
            b_terms,
            opts.sumOfSquares,
            opts.simpleMainEffectErrorTermPooled,
            sf,
            m1,
            use_m2,
        )
        if se_res.get("error"):
            report.callout("simple_effects_error", str(se_res["error"]), level="warning")
        else:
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
            # PR #600: simpleEffectSizeCi unconditionally suppressed in RM ANOVA
            if opts.simpleEffectSizeEstimates:
                if opts.simpleEffectSizePartialEtaSquared:
                    se_cols.append(jasp.TableColumn(key="partial_eta", label="η²ₚ", type="number"))
                if opts.simpleEffectSizePartialOmegaSquared:
                    se_cols.append(jasp.TableColumn(key="partial_omega", label="ω²ₚ", type="number"))
            sk = [c.key for c in se_cols]
            out_se = []
            for r in se_res["rows"]:
                row = dict(r)
                if math.isfinite(float(row.get("df", float("nan")))):
                    row["df"] = int(round(float(row["df"])))
                out_se.append(sanitize_row({k: row.get(k) for k in sk}))
            se_notes: list[str] = [f"Type {ss_roman} Sum of Squares"]
            if se_res.get("empty_cases"):
                se_notes.append(
                    f"Not enough observations in cells ({', '.join(se_res['empty_cases'])})."
                )
            report.table(
                "simple_effects",
                f"Simple Main Effects - {display_map.get(sf, jg.decode_label(sf))}",
                columns=se_cols,
                rows=out_se,
                footnotes=make_footnotes(se_notes, "fn_se"),
            )

    # ── 7. Friedman & Conover Nonparametric Tests ───────────────────────────
    if opts.friedmanWithinFactor:
        fw = opts.friedmanWithinFactor[0]
        if fw in rm_names:
            fr = _rm_friedman_step(
                wide_df,
                opts.repeatedMeasuresFactors,
                opts.repeatedMeasuresCells,
                fw,
                opts.conoverTest,
            )
            if fr.get("error"):
                report.callout("friedman_error", str(fr["error"]), level="warning")
                if opts.conoverTest:
                    report.callout("conover_error", str(fr["error"]), level="warning")
            else:
                ignored_note = (
                    [
                        "Tests are conducted over all subjects, without accounting for between subjects factors or covariates."
                    ]
                    if (opts.betweenSubjectFactors or opts.covariates)
                    else []
                )
                report.table(
                    "friedman",
                    "Friedman Test",
                    columns=[
                        jasp.TableColumn(key="factor", label="Factor", type="string"),
                        jasp.TableColumn(key="chi_sq", label="Chi-Squared", type="number"),
                        jasp.TableColumn(key="df", label="df", type="int"),
                        jasp.TableColumn(key="p", label="p", type="pvalue"),
                        jasp.TableColumn(key="kendall_w", label="Kendall's W", type="number"),
                    ],
                    rows=[
                        sanitize_row(
                            {
                                "factor": fw,
                                "chi_sq": fr["chi_sq"],
                                "df": fr["df"],
                                "p": fr["p"],
                                "kendall_w": fr["kendall_w"],
                            }
                        )
                    ],
                    footnotes=make_footnotes(["Grouped by subject.", *ignored_note], "fn_fr"),
                )
                if fr["conover"] is not None:
                    report.table(
                        "conover",
                        f"Conover's Post Hoc Comparisons - {fw}",
                        columns=[
                            jasp.TableColumn(key="group_a", label="", type="string", combineAbove=True),
                            jasp.TableColumn(key="group_b", label="", type="string"),
                            jasp.TableColumn(key="t_stat", label="T-Stat", type="number"),
                            jasp.TableColumn(key="df", label="df", type="int"),
                            jasp.TableColumn(key="w_i", label="Wᵢ", type="number"),
                            jasp.TableColumn(key="w_j", label="Wⱼ", type="number"),
                            jasp.TableColumn(key="rbs", label="r_rb", type="number"),
                            jasp.TableColumn(key="p", label="p", type="pvalue"),
                            jasp.TableColumn(key="p_bonf", label="p_bonf", type="pvalue"),
                            jasp.TableColumn(key="p_holm", label="p_holm", type="pvalue"),
                        ],
                        rows=[sanitize_row(r) for r in fr["conover"]],
                        footnotes=make_footnotes(
                            [
                                "Grouped by subject.",
                                "Rank-biserial correlation based on individual signed-rank tests.",
                                *ignored_note,
                            ],
                            "fn_con",
                        ),
                    )

    # ── 8. Order Restricted Hypotheses (GORICA) ─────────────────────────────
    has_active_or = any(
        isinstance(m, dict) and str(m.get("syntax", "")).strip()
        for m in (opts.restrictedModels or [])
    )
    if has_active_or or opts.restrictedAvailableCoefficients:
        or_mm_terms = coerce_term_list(opts.restrictedMarginalMeanTerms)
        or_res = run_rm_order_restrictions_step(
            wide_df,
            opts.repeatedMeasuresCells,
            [{"name": f.name, "levels": list(f.levels)} for f in opts.repeatedMeasuresFactors],
            opts.betweenSubjectFactors,
            core["factor_levels"],
            b_terms,
            opts.restrictedInterceptInclusion,
            list(opts.restrictedModels or []),
            opts.restrictedModelComparison,
            opts.restrictedModelComparisonReference,
            opts.restrictedBootstrap,
            opts.restrictedBootstrapSamples,
            opts.restrictedBootstrapCiLevel,
            or_mm_terms,
            opts.restrictedModelSummaryForAllModels,
            opts.restrictedMarginalMeanForAllModels,
        )
        emit_order_restrictions_report(
            or_res,
            is_rm=True,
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

    # ── 8. Plots ────────────────────────────────────────────────────────────
    need_plots = (
        bool(opts.descriptivePlotHorizontalAxis)
        or bool(opts.barPlotHorizontalAxis)
        or bool(opts.rainCloudHorizontalAxis)
        or opts.qqPlot
    )
    if need_plots:
        y_long, fac_df_long, rids_long = _build_long_for_plots()
        y_lbl = opts.descriptivePlotYAxisLabel or "Dependent"
        emit_anova_common_plots(
            report,
            y_long,
            fac_df_long,
            all_fac_levels,
            rids_long,
            y_lbl,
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
            bar_y_label=opts.labelYAxisTwo,
            rc_x=opts.rainCloudHorizontalAxis,
            rc_sep=opts.rainCloudSeparatePlots,
            rc_horiz=opts.rainCloudHorizontalDisplay,
            rc_y_label=opts.rainCloudYAxisLabel,
            qq_plot=opts.qqPlot,
            resid_vec=core["resid_std"],
            qq_ci_lvl=opts.qqPlotCiLevel if opts.qqPlotCi else None,
        )

    return report
