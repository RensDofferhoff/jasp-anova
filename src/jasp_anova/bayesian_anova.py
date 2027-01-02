"""Bayesian ANOVA and Bayesian ANCOVA powered by `jasp-sdk` + `jasp-graphs` + pure-Rust `jaspbayes_rs`."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator
from scipy import stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

from ._common import (
    INTERACTION_SEP,
    CustomPriorItem,
    TermSpec,
    build_design_matrix,
    build_display_map,
    clean_slug,
    coerce_custom_prior_spec,
    coerce_model_terms,
    coerce_term_list,
    compute_grouped_descriptives,
    default_model_terms,
    emit_anova_common_plots,
    factor_level_orders,
    logsumexp,
    normalize_model_prior,
    qq_plot_with_cri,
    safe_exp,
    sanitize_row,
    select_bma_models,
    term_display_str,
    term_key,
    term_key_canon,
    weighted_empirical_kde,
    weighted_empirical_quantiles,
)


def _import_jaspbayes() -> Any:
    return jbayes.import_jaspbayes("Bayesian ANOVA / ANCOVA")


class _BayesianAnovaBaseOptions(jasp.OptionsModel):
    dependent: jasp.QmlVar = jasp.Var()
    fixedFactors: jasp.QmlVars = jasp.Vars(min_levels=2)
    randomFactors: jasp.QmlVars = jasp.Vars(min_levels=2)
    modelTerms: list[TermSpec] = Field(default_factory=list)
    components: list[Any] = Field(default_factory=list)
    components2: list[Any] = Field(default_factory=list)
    singleModelTerms: list[list[str]] = Field(default_factory=list)

    # DefaultOptions & BayesFactorOrder
    bayesFactorOrder: Literal["bestModelTop", "nullModelTop"] = "bestModelTop"
    bayesFactorType: jg.BFType = "BF10"
    modelsShown: Literal["limited", "unlimited"] = "limited"
    numModelsShown: jasp.QmlInt = Field(default=10, ge=1)
    effects: jasp.QmlBool = False
    effectsType: Literal["allModels", "matchedModels"] = "allModels"
    posteriorEstimates: jasp.QmlBool = False
    credibleInterval: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)
    criTable: jasp.QmlBool = False
    descriptives: jasp.QmlBool = False

    # Model-averaged plots
    modelAveragedPosteriorPlot: jasp.QmlBool = False
    groupPosterior: Literal["grouped", "individual"] = "grouped"
    qqPlot: jasp.QmlBool = False
    rsqPlot: jasp.QmlBool = False

    # Single model inference
    singleModelEstimates: jasp.QmlBool = False
    singleModelCriTable: jasp.QmlBool = False
    singleModelPosteriorPlot: jasp.QmlBool = False
    singleModelGroupPosterior: Literal["grouped", "individual"] = "grouped"
    singleModelQqPlot: jasp.QmlBool = False
    singleModelRsqPlot: jasp.QmlBool = False

    # Post Hoc
    postHocAvailableTerms: list[Any] = Field(default_factory=list)
    postHocTerms: list[list[str]] = Field(default_factory=list)
    postHocNullControl: jasp.QmlBool = True

    # Descriptives / Bar / Raincloud plots
    descriptivePlotAvailableFactors: list[Any] = Field(default_factory=list)
    descriptivePlotHorizontalAxis: jasp.QmlStr = ""
    descriptivePlotSeparateLines: jasp.QmlStr = ""
    descriptivePlotSeparatePlot: jasp.QmlStr = ""
    descriptivePlotCi: jasp.QmlBool = True
    descriptivePlotCiLevel: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)

    barPlotVariables: list[Any] = Field(default_factory=list)
    barPlotHorizontalAxis: jasp.QmlStr = ""
    barPlotSeparatePlots: jasp.QmlStr = ""
    barPlotErrorBars: jasp.QmlBool = False
    barPlotErrorBarType: Literal["ci", "se"] = "ci"
    barPlotCiInterval: jasp.QmlCI = Field(default=0.95, gt=0.0, lt=1.0)
    barPlotHorizontalZeroFix: jasp.QmlBool = True

    rainCloudAvailableFactors: list[Any] = Field(default_factory=list)
    rainCloudHorizontalAxis: jasp.QmlStr = ""
    rainCloudSeparatePlots: jasp.QmlStr = ""
    rainCloudHorizontalDisplay: jasp.QmlBool = False
    rainCloudYAxisLabel: jasp.QmlStr = ""

    # Priors & Additional options
    priorSpecificationMode: Literal["acrossParameters", "perTerm"] = "acrossParameters"
    cauchyPriorScaleFixedEffects: jasp.QmlFloat = Field(default=0.5, gt=0.0)
    cauchyPriorScaleRandomEffects: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    cauchyPriorScaleCovariates: jasp.QmlFloat = Field(default=0.354, gt=0.0)
    customPriorSpecification: list[CustomPriorItem] = Field(default_factory=list)

    modelPrior: Literal["uniform", "betaBinomial", "Wilson", "Castillo", "Bernoulli", "custom"] = "uniform"
    betaBinomialParameterA: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    betaBinomialParameterB: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    wilsonParameterLambda: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    castilloParameterU: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    bernoulliParameter: jasp.QmlFloat = Field(default=0.5, gt=0.0, lt=1.0)
    inclusionProbability: jasp.QmlFloat = 0.5
    scaleFixedEffects: jasp.QmlFloat = 0.5
    isNuisanceValue: jasp.QmlBool = False

    integrationMethod: Literal["automatic", "laplace"] = "automatic"
    samplingMethodNumericAccuracy: Literal["auto", "manual"] = "auto"
    samplesNumericAccuracy: jasp.QmlInt = Field(default=10000, ge=100)
    samplingMethodMCMC: Literal["auto", "manual"] = "auto"
    samplesMCMC: jasp.QmlInt = Field(default=1000, ge=100)

    legacyResults: jasp.QmlBool = False
    hideNuisanceParameters: jasp.QmlBool = True
    enforcePrincipleOfMarginalityFixedEffects: jasp.QmlBool = True
    enforcePrincipleOfMarginalityRandomSlopes: jasp.QmlBool = False
    setSeed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1

    # Invisible plot sizes
    plotWidth: jasp.QmlInt = 480
    plotHeight: jasp.QmlInt = 320

    @field_validator("modelTerms", mode="before")
    @classmethod
    def _v_model_terms(cls, v: Any) -> Any:
        return coerce_model_terms(v)

    @field_validator("singleModelTerms", "postHocTerms", mode="before")
    @classmethod
    def _v_term_lists(cls, v: Any) -> Any:
        return coerce_term_list(v)

    @field_validator("customPriorSpecification", mode="before")
    @classmethod
    def _v_custom_prior(cls, v: Any) -> Any:
        return coerce_custom_prior_spec(v)

    @field_validator("modelPrior", mode="before")
    @classmethod
    def _v_model_prior(cls, v: Any) -> Any:
        return normalize_model_prior(v)


class BayesianAnovaOptions(_BayesianAnovaBaseOptions):
    pass


class BayesianAncovaOptions(_BayesianAnovaBaseOptions):
    covariates: jasp.QmlVars = jasp.Vars(min_numeric_levels=2)


# ── Model Space & Prior Helpers ──────────────────────────────────────────────


def _enumerate_models(
    tested_terms: list[list[str]],
    nuisance_terms: list[list[str]],
    enforce_marginality: bool,
) -> list[list[list[str]]]:
    """Enumerate all valid subsets of `tested_terms` (respecting marginality if requested)."""
    nuis_sets = [set(t) for t in nuisance_terms]
    k = len(tested_terms)
    subsets: list[list[list[str]]] = []
    for mask in range(1 << k):
        chosen = [tested_terms[i] for i in range(k) if (mask & (1 << i))]
        if enforce_marginality:
            present = [set(t) for t in chosen] + nuis_sets
            valid = True
            for t in chosen:
                if len(t) <= 1:
                    continue
                ts = set(t)
                for other in tested_terms:
                    oset = set(other)
                    if oset < ts and oset not in present:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                continue
        subsets.append(chosen)
    return subsets


def _compute_prior_probs(
    subsets: list[list[list[str]]],
    tested_terms: list[list[str]],
    model_prior: str,
    alpha: float,
    beta: float,
    wilson_lambda: float,
    castillo_u: float,
    bernoulli_p: float,
    custom_priors: list[CustomPriorItem],
    safe_map: dict[str, str],
    enforce_marginality: bool = True,
) -> list[float]:
    incl_map = {
        term_key_canon([safe_map[c] for c in item.components if c in safe_map]): item.inclusionProbability
        for item in custom_priors
    }
    return jbayes.compute_model_prior_weights(
        [{term_key_canon(t) for t in chosen} for chosen in subsets],
        [(term_key_canon(tt), frozenset(tt)) for tt in tested_terms],
        model_prior=model_prior,
        alpha=alpha,
        beta=beta,
        wilson_lambda=wilson_lambda,
        castillo_u=castillo_u,
        bernoulli_p=bernoulli_p,
        custom_incl_probs=incl_map,
        enforce_marginality=enforce_marginality,
        normalize=True,
    )


# ── Per-Model & Posterior CAS-Cached Steps ───────────────────────────────────


def _det_safe_id(prefix: str, col: str, used: set[str]) -> str:
    digest = hashlib.blake2b(col.encode("utf-8"), digest_size=4).hexdigest()
    cand = f"{prefix}_{digest}"
    suffix = 1
    while cand in used:
        cand = f"{prefix}_{digest}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _canon_model_terms(terms: list[list[str]]) -> list[list[str]]:
    seen: set[tuple[str, ...]] = set()
    out: list[list[str]] = []
    for t in terms:
        ct = sorted(t)
        key = tuple(ct)
        if ct and key not in seen:
            seen.add(key)
            out.append(ct)
    out.sort(key=lambda c: (len(c), c))
    return out


def _slice_model_inputs(
    fixed_dict: dict[str, list[str]],
    random_dict: dict[str, list[str]],
    cov_dict: dict[str, list[float]],
    safe_factor_levels: dict[str, list[str]],
    terms: list[list[str]],
    rscale_fixed: float,
    rscale_random: float,
    rscale_cont: float,
    rscale_effects: dict[str, float] | None,
) -> tuple[
    list[list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[float]],
    dict[str, list[str]],
    float,
    float,
    float,
    dict[str, float] | None,
]:
    c_terms = _canon_model_terms(terms)
    used_vars = {c for t in c_terms for c in t}
    f_sub = {k: v for k, v in sorted(fixed_dict.items()) if k in used_vars}
    r_sub = {k: v for k, v in sorted(random_dict.items()) if k in used_vars}
    c_sub = {k: v for k, v in sorted(cov_dict.items()) if k in used_vars}
    lv_sub = {k: v for k, v in sorted(safe_factor_levels.items()) if k in used_vars}
    used_keys = {term_key(t) for t in c_terms}
    rs_eff_sub: dict[str, float] | None = None
    if rscale_effects is not None:
        rs_eff_sub = {k: v for k, v in sorted(rscale_effects.items()) if k in used_keys}
    eff_rf = float(rscale_fixed) if f_sub else 0.5
    eff_rr = float(rscale_random) if r_sub else 1.0
    eff_rc = float(rscale_cont) if c_sub else 0.354
    return c_terms, f_sub, r_sub, c_sub, lv_sub, eff_rf, eff_rr, eff_rc, rs_eff_sub


def _rescale_extreme_vec(v: np.ndarray) -> tuple[np.ndarray, float, float, bool]:
    """Normalize extreme-scale vectors (scale > 1e50 or < 1e-50) to O(1); no-op on normal scales."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return arr, 0.0, 1.0, False
    mu = float(np.mean(arr))
    d = arr - mu
    sc = float(np.max(np.abs(d)))
    if sc == 0.0 or not math.isfinite(sc):
        return arr, mu, 1.0, False
    if sc > 1e50 or sc < 1e-50:
        return d / sc, mu, sc, True
    return arr, 0.0, 1.0, False


def _rescale_extreme_covs(
    covariates: dict[str, list[float]],
) -> tuple[dict[str, list[float]], dict[str, tuple[float, float, bool]]]:
    out: dict[str, list[float]] = {}
    meta: dict[str, tuple[float, float, bool]] = {}
    for k, vals in covariates.items():
        v_s, mu, sc, changed = _rescale_extreme_vec(np.asarray(vals, dtype=np.float64))
        out[k] = v_s.tolist() if changed else vals
        meta[k] = (mu, sc, changed)
    return out, meta


@jasp.step(cache="always")
def _single_model_bf_step(
    y: np.ndarray,
    fixed_factors: dict[str, list[str]],
    random_factors: dict[str, list[str]],
    covariates: dict[str, list[float]],
    terms: list[list[str]],
    rscale_fixed: float,
    rscale_random: float,
    rscale_cont: float,
    rscale_effects: dict[str, float] | None,
    method: str,
    iterations: int,
    seed: int,
    factor_levels: dict[str, list[str]] | None = None,
) -> dict[str, float]:
    """Evaluate a single linear model Bayes factor via `jaspbayes_rs.lm_bf` (`cache="always"`)."""
    if not terms:
        return {"log_bf10": 0.0, "bf10": 1.0, "rel_error": 0.0}
    jb = _import_jaspbayes()
    y_s, _, _, _ = _rescale_extreme_vec(y)
    covs_s, _ = _rescale_extreme_covs(covariates)
    res = jb.lm_bf(
        y=y_s.tolist(),
        fixed_factors=fixed_factors,
        random_factors=random_factors,
        covariates=covs_s,
        terms=terms,
        rscale_fixed=rscale_fixed,
        rscale_random=rscale_random,
        rscale_cont=rscale_cont,
        rscale_effects=rscale_effects,
        method=method,
        iterations=iterations,
        seed=seed,
        factor_levels=factor_levels,
    )
    return {
        "log_bf10": float(res["log_bf10"]),
        "bf10": float(res["bf10"]),
        "rel_error": float(res["rel_error"]),
    }


@jasp.step(cache="always")
def _posterior_sample_step(
    y: np.ndarray,
    fixed_factors: dict[str, list[str]],
    random_factors: dict[str, list[str]],
    covariates: dict[str, list[float]],
    terms: list[list[str]],
    rscale_fixed: float,
    rscale_random: float,
    rscale_cont: float,
    rscale_effects: dict[str, float] | None,
    iterations: int,
    ci_level: float,
    seed: int,
    factor_levels: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Gibbs posterior sampling for a single JZS linear model via `jaspbayes_rs.sample_posterior` (`cache="always"`)."""
    jb = _import_jaspbayes()
    y_s, y_mu, y_sc, y_changed = _rescale_extreme_vec(y)
    covs_s, cov_meta = _rescale_extreme_covs(covariates)
    post = jb.sample_posterior(
        y=y_s.tolist(),
        fixed_factors=fixed_factors,
        random_factors=random_factors,
        covariates=covs_s,
        terms=terms,
        rscale_fixed=rscale_fixed,
        rscale_random=rscale_random,
        rscale_cont=rscale_cont,
        rscale_effects=rscale_effects,
        iterations=iterations,
        n_chains=4,
        ci_level=ci_level,
        seed=seed,
        factor_levels=factor_levels,
        return_samples=True,
    )
    r2_lo = float(post["r_squared_ci_lower"])
    r2_hi = float(post["r_squared_ci_upper"])
    r2_draws_raw = post.get("r_squared_draws")
    r2_draws = np.asarray(r2_draws_raw, dtype=np.float64) if r2_draws_raw is not None else None
    if "r_squared_sd" in post and math.isfinite(float(post["r_squared_sd"])):
        r2_sd = max(float(post["r_squared_sd"]), 0.0)
    elif r2_draws is not None and r2_draws.size > 1:
        r2_sd = float(np.std(r2_draws, ddof=1))
    else:
        z_crit = float(stats.norm.ppf(1.0 - (1.0 - ci_level) / 2.0))
        r2_sd = max((r2_hi - r2_lo) / (2.0 * z_crit), 0.0) if z_crit > 0.0 else 0.0
    sig2_mean_s = float(np.var(y_s, ddof=1)) if len(y_s) > 1 else 1.0
    for s in post["summaries"]:
        if str(s["name"]) == "sig2":
            sig2_mean_s = max(float(s["mean"]), 1e-12)
            break
    with np.errstate(over="ignore"):
        sig2_mean = float(np.float64(sig2_mean_s) * (np.float64(y_sc) ** 2)) if y_changed else sig2_mean_s
    raw_param_draws: dict[str, Any] = post.get("param_draws") or {}

    def _param_mult_shift(pname: str) -> tuple[float, float]:
        if not y_changed and not any(m[2] for m in cov_meta.values()):
            return 1.0, 0.0
        if pname == "mu":
            return y_sc, y_mu
        parts = pname.split(":")
        denom = 1.0
        for part in parts:
            if part in cov_meta and cov_meta[part][2]:
                denom *= cov_meta[part][1]
        return y_sc / denom, 0.0

    summaries = []
    param_draws: dict[str, np.ndarray] = {}
    for s in post["summaries"]:
        nm = str(s["name"])
        if nm == "sig2" or nm.startswith("g_"):
            continue
        mult, shift = _param_mult_shift(nm)
        summaries.append(
            {
                "name": nm,
                "mean": shift + mult * float(s["mean"]),
                "sd": abs(mult) * float(s["sd"]),
                "median": shift + mult * float(s["median"]),
                "ci_lower": shift + mult * float(s["ci_lower"]),
                "ci_upper": shift + mult * float(s["ci_upper"]),
            }
        )
        if nm in raw_param_draws:
            param_draws[nm] = shift + mult * np.asarray(raw_param_draws[nm], dtype=np.float64)
    return {
        "summaries": summaries,
        "sig2_mean": sig2_mean,
        "r_squared_mean": float(post["r_squared_mean"]),
        "r_squared_sd": r2_sd,
        "r_squared_ci_lower": r2_lo,
        "r_squared_ci_upper": r2_hi,
        "r_squared_draws": r2_draws,
        "param_draws": param_draws,
    }


@jasp.step(cache="auto")
def _bayes_posthoc_step(
    y: np.ndarray,
    factor_vals: list[str],
    null_control: bool,
    levels: list[str] | None = None,
) -> list[dict[str, Any]]:
    jb = _import_jaspbayes()
    y_s, _, _, _ = _rescale_extreme_vec(y)
    res = jb.post_hoc_comparisons(
        y=y_s.tolist(),
        factor_vals=factor_vals,
        paired=False,
        null_control=null_control,
        rscale=math.sqrt(2.0) / 2.0,
        levels=levels,
    )
    return [
        {
            "level_1": str(r["level_1"]),
            "level_2": str(r["level_2"]),
            "prior_odds": float(r["prior_odds"]),
            "post_odds": float(r["post_odds"]),
            "log_bf10_uncorrected": float(r["log_bf10_uncorrected"]),
            "bf10_uncorrected": float(r["bf10_uncorrected"]),
            "rel_error": float(r["rel_error"]),
        }
        for r in res
    ]


# ── BMA Mixing & Diagnostic Plots ────────────────────────────────────────────


def _mix_model_posteriors(
    per_model_posts: list[dict[str, Any]],
    weights: np.ndarray,
    ci_level: float,
    seed: int,
    *,
    omitted_mass: float = 0.0,
) -> dict[str, Any]:
    """Conditional BMA summaries using exact weighted empirical draws (zero normal approximation)."""
    all_param_order: list[str] = []
    seen: set[str] = set()
    by_model: list[dict[str, dict[str, Any]]] = []
    for p in per_model_posts:
        d = {s["name"]: s for s in p["summaries"]}
        for nm in d:
            if nm not in seen:
                seen.add(nm)
                all_param_order.append(nm)
        by_model.append(d)

    rng = np.random.default_rng(seed)
    n_mix = 12000
    alpha = 1.0 - ci_level

    summaries: list[dict[str, Any]] = []
    for nm in all_param_order:
        active_indices = [idx for idx, bm in enumerate(by_model) if nm in bm]
        if not active_indices:
            continue
        w_sub = np.array([max(float(weights[idx]), 0.0) for idx in active_indices], dtype=np.float64)
        w_sub_sum = float(np.sum(w_sub))
        w_cond = (w_sub / w_sub_sum) if w_sub_sum > 0.0 else np.full(len(active_indices), 1.0 / len(active_indices), dtype=np.float64)

        mix_mean = 0.0
        mix_second = 0.0
        components: list[tuple[float, float, float]] = []
        emp_arrays: list[np.ndarray] = []
        emp_weights: list[float] = []
        for loc_i, model_idx in enumerate(active_indices):
            w_k = float(w_cond[loc_i])
            s = by_model[model_idx][nm]
            mu_i = float(s["mean"])
            sd_i = max(float(s["sd"]), 0.0)
            mix_mean += w_k * mu_i
            mix_second += w_k * (sd_i * sd_i + mu_i * mu_i)
            components.append((w_k, mu_i, sd_i))
            pd_map = per_model_posts[model_idx].get("param_draws") or {}
            if nm in pd_map and len(pd_map[nm]) > 0:
                emp_arrays.append(np.asarray(pd_map[nm], dtype=np.float64))
                emp_weights.append(w_k)

        mix_sd = math.sqrt(max(mix_second - mix_mean * mix_mean, 0.0))
        if len(active_indices) == 1:
            only_s = by_model[active_indices[0]][nm]
            q_lo = float(only_s["ci_lower"])
            q_med = float(only_s["median"])
            q_hi = float(only_s["ci_upper"])
        elif len(emp_arrays) == len(active_indices):
            q_lo, q_med, q_hi = weighted_empirical_quantiles(
                emp_arrays, emp_weights, [alpha / 2.0, 0.5, 1.0 - alpha / 2.0]
            )
        else:
            # Fallback only for synthetic/legacy callers without raw draws
            counts_cond = rng.multinomial(n_mix, w_cond)
            chunks = [
                rng.normal(float(by_model[m_i][nm]["mean"]), max(float(by_model[m_i][nm]["sd"]), 0.0), size=int(cnt))
                for m_i, cnt in zip(active_indices, counts_cond)
                if int(cnt) > 0
            ]
            draws = np.concatenate(chunks) if chunks else np.array([mix_mean])
            q_lo, q_med, q_hi = [
                float(q) for q in np.quantile(draws, [alpha / 2.0, 0.5, 1.0 - alpha / 2.0])
            ]
        summaries.append(
            {
                "name": nm,
                "mean": mix_mean,
                "sd": mix_sd,
                "median": q_med,
                "ci_lower": q_lo,
                "ci_upper": q_hi,
                "components": components,
                "emp_draws": (emp_arrays, emp_weights) if len(emp_arrays) == len(active_indices) else None,
            }
        )

    r2_mean = 0.0
    r2_second = 0.0
    r2_components: list[tuple[float, float, float]] = []
    r2_emp_arrays: list[np.ndarray] = []
    r2_emp_weights: list[float] = []
    for idx, p in enumerate(per_model_posts):
        w_i = float(weights[idx])
        m_r2 = float(p["r_squared_mean"])
        sd_r2 = max(float(p["r_squared_sd"]), 0.0)
        r2_mean += w_i * m_r2
        r2_second += w_i * (sd_r2 * sd_r2 + m_r2 * m_r2)
        r2_components.append((w_i, m_r2, sd_r2))
        rd = p.get("r_squared_draws")
        if rd is not None and len(rd) > 0:
            r2_emp_arrays.append(np.asarray(rd, dtype=np.float64))
            r2_emp_weights.append(w_i)

    r2_sd = math.sqrt(max(r2_second - r2_mean * r2_mean, 0.0))
    if len(per_model_posts) == 1:
        r2_lo = float(per_model_posts[0]["r_squared_ci_lower"])
        r2_hi = float(per_model_posts[0]["r_squared_ci_upper"])
    elif len(r2_emp_arrays) == len(per_model_posts):
        r2_lo, r2_hi = weighted_empirical_quantiles(
            r2_emp_arrays, r2_emp_weights, [alpha / 2.0, 1.0 - alpha / 2.0]
        )
    else:
        counts = rng.multinomial(n_mix, weights)
        r2_chunks = [
            np.clip(rng.normal(float(p["r_squared_mean"]), max(float(p["r_squared_sd"]), 0.0), size=int(cnt)), 0.0, 1.0)
            for p, cnt in zip(per_model_posts, counts)
            if int(cnt) > 0
        ]
        r2_draws = np.concatenate(r2_chunks) if r2_chunks else np.array([r2_mean])
        r2_lo, r2_hi = [float(q) for q in np.quantile(r2_draws, [alpha / 2.0, 1.0 - alpha / 2.0])]

    return {
        "summaries": summaries,
        "r_squared_mean": r2_mean,
        "r_squared_sd": r2_sd,
        "r_squared_ci_lower": r2_lo,
        "r_squared_ci_upper": r2_hi,
        "r2_components": r2_components,
        "r2_emp_draws": (r2_emp_arrays, r2_emp_weights) if len(r2_emp_arrays) == len(per_model_posts) else None,
        "omitted_mass": float(omitted_mass),
    }


def _parse_safe_param_parts(
    name: str,
    var_order: dict[str, int] | None = None,
    term_comp_order: dict[frozenset[str], list[str]] | None = None,
) -> list[tuple[str, str]]:
    if name == "mu":
        return []
    parts: list[tuple[str, str]] = []
    for seg in name.split(":"):
        if "-" in seg:
            s_id, lv = seg.split("-", 1)
            parts.append((s_id, lv))
        else:
            parts.append((seg, ""))
    if len(parts) > 1:
        if term_comp_order is not None:
            preferred = term_comp_order.get(frozenset(p[0] for p in parts))
            if preferred is not None:
                pref_idx = {sid: i for i, sid in enumerate(preferred)}
                parts.sort(key=lambda p: pref_idx.get(p[0], 9999))
                return parts
        if var_order is not None:
            parts.sort(key=lambda p: var_order.get(p[0], 9999))
    return parts


def _order_summaries_for_display(
    summaries: list[dict[str, Any]],
    var_order: dict[str, int],
    safe_factor_levels: dict[str, list[str]],
    term_comp_order: dict[frozenset[str], list[str]] | None = None,
) -> list[dict[str, Any]]:
    lvl_idx_map = {
        sid: {lv: i for i, lv in enumerate(lvls)}
        for sid, lvls in safe_factor_levels.items()
    }

    def _key(item: tuple[int, dict[str, Any]]) -> tuple[Any, ...]:
        orig_idx, s = item
        nm = str(s.get("name", ""))
        if nm == "mu":
            return (0, (), (), orig_idx)
        parts = _parse_safe_param_parts(nm, var_order, term_comp_order)
        v_ord = tuple(var_order.get(sid, 9999) for sid, _ in parts)
        l_ord = tuple(lvl_idx_map.get(sid, {}).get(lv, 9999) for sid, lv in parts)
        return (len(parts), v_ord, l_ord, orig_idx)

    return [s for _, s in sorted(enumerate(summaries), key=_key)]


def _split_safe_param(
    name: str,
    s2o: dict[str, str],
    display_map: dict[str, str],
    var_order: dict[str, int] | None = None,
    term_comp_order: dict[frozenset[str], list[str]] | None = None,
) -> tuple[str, str]:
    if name == "mu":
        return ("Intercept", "")
    parts = _parse_safe_param_parts(name, var_order, term_comp_order)
    if len(parts) > 1:
        vars_p: list[str] = []
        lvls_p: list[str] = []
        for s_id, lv in parts:
            orig = s2o.get(s_id, s_id)
            vars_p.append(display_map.get(orig, jg.decode_label(orig)))
            if lv != "":
                lvls_p.append(lv)
        return (INTERACTION_SEP.join(vars_p), " & ".join(lvls_p))
    s_id, lv = parts[0]
    orig = s2o.get(s_id, s_id)
    return (display_map.get(orig, jg.decode_label(orig)), lv)


def _mix_norm_density(grid: np.ndarray, s: dict[str, Any]) -> np.ndarray:
    emp = s.get("emp_draws")
    if emp is not None:
        kde = weighted_empirical_kde(grid, emp[0], emp[1])
        if kde is not None:
            return kde
    comps = s.get("components")
    if comps:
        dens = np.zeros_like(grid, dtype=np.float64)
        for w_k, mu_k, sd_k in comps:
            dens += float(w_k) * stats.norm.pdf(grid, loc=float(mu_k), scale=max(float(sd_k), 1e-4))
        return dens
    sd = max(float(s["sd"]), 1e-4)
    return stats.norm.pdf(grid, loc=float(s["mean"]), scale=sd)


def _emit_marginal_posterior_plots(
    summaries: list[dict[str, Any]],
    s2o: dict[str, str],
    display_map: dict[str, str],
    group_mode: Literal["grouped", "individual"],
    ci_level: float,
    prefix: str,
    title_prefix: str,
    report: jasp.Report,
    var_order: dict[str, int] | None = None,
    term_comp_order: dict[frozenset[str], list[str]] | None = None,
) -> None:
    by_var: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for s in summaries:
        var_disp, lvl = _split_safe_param(
            s["name"], s2o, display_map, var_order=var_order, term_comp_order=term_comp_order
        )
        by_var.setdefault(var_disp, []).append((lvl or var_disp, s))

    ci_pct = int(round(ci_level * 100))
    for var_disp, items in by_var.items():
        slug_v = clean_slug(var_disp)
        if group_mode == "grouped" and len(items) > 1:
            rows: list[dict[str, Any]] = []
            lo_all = min(min(float(s["ci_lower"]), float(s["mean"]) - 3.5 * max(float(s["sd"]), 1e-3)) for _, s in items)
            hi_all = max(max(float(s["ci_upper"]), float(s["mean"]) + 3.5 * max(float(s["sd"]), 1e-3)) for _, s in items)
            grid = np.linspace(lo_all, hi_all, 160)
            max_d = 0.0
            for lvl, s in items:
                dens = np.maximum(_mix_norm_density(grid, s), 0.0)
                if len(dens) > 0:
                    max_d = max(max_d, float(np.max(dens)))
                for xv, dv in zip(grid.tolist(), dens.tolist()):
                    rows.append({"x": xv, "density": dv, "level": lvl})
            if not rows or max_d <= 0.0:
                continue
            df_p = pl.DataFrame(rows)
            n_lv = len(items)
            lvl_ord = [lvl for lvl, _ in items]
            y_bars = [max_d * (1.06 + 0.055 * k) for k in range(n_lv)]
            cri_df = pl.DataFrame(
                [
                    {
                        "level": lvl,
                        "mean": float(s["mean"]),
                        "ci_lo": float(s["ci_lower"]),
                        "ci_hi": float(s["ci_upper"]),
                        "y": y_bars[idx],
                    }
                    for idx, (lvl, s) in enumerate(items)
                ]
            )
            x_sc = alt.Scale(zero=False)
            y_sc = alt.Scale(zero=True)
            col_enc = alt.Color(
                "level:N",
                title="Level",
                sort=lvl_ord,
                legend=alt.Legend(title="Level"),
            )
            layers: list[alt.Chart] = []
            if lo_all < 0.0 < hi_all:
                layers.append(
                    alt.Chart(pl.DataFrame({"x": [0.0]}))
                    .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, clip=True)
                    .encode(x=alt.X("x:Q", title=var_disp, scale=x_sc))
                )
            layers.append(
                alt.Chart(df_p)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("x:Q", title=var_disp, scale=x_sc),
                    y=alt.Y("density:Q", title="Posterior Density", scale=y_sc),
                    color=col_enc,
                    tooltip=[
                        alt.Tooltip("level:N", title="Level"),
                        alt.Tooltip("x:Q", format=".3f", title=var_disp),
                        alt.Tooltip("density:Q", format=".4f", title="Posterior Density"),
                    ],
                )
            )
            layers.append(
                alt.Chart(cri_df)
                .mark_rule(strokeWidth=1.8, clip=True)
                .encode(
                    x=alt.X("ci_lo:Q", title=var_disp, scale=x_sc),
                    x2="ci_hi:Q",
                    y=alt.Y("y:Q", title="Posterior Density", scale=y_sc),
                    color=col_enc,
                )
            )
            layers.append(
                alt.Chart(cri_df)
                .mark_point(filled=True, size=60, clip=True)
                .encode(
                    x=alt.X("mean:Q", title=var_disp, scale=x_sc),
                    y=alt.Y("y:Q", title="Posterior Density", scale=y_sc),
                    color=col_enc,
                    tooltip=[
                        alt.Tooltip("level:N", title="Level"),
                        alt.Tooltip("mean:Q", format=".3f", title="Mean"),
                        alt.Tooltip("ci_lo:Q", format=".3f", title=f"Lower {ci_pct}% CrI"),
                        alt.Tooltip("ci_hi:Q", format=".3f", title=f"Upper {ci_pct}% CrI"),
                    ],
                )
            )
            chart = (
                alt.layer(*layers)
                .resolve_scale(color="shared")
                .resolve_legend(color="shared")
                .properties(width=460, height=300)
            )
            report.plot(
                f"{prefix}/{slug_v}",
                f"{title_prefix} \u2014 {var_disp}",
                chart,
                width=460,
                height=300,
            )
        else:
            for lvl, s in items:
                sd = max(float(s["sd"]), 1e-4)
                lo_g = min(float(s["ci_lower"]), float(s["mean"]) - 4.0 * sd)
                hi_g = max(float(s["ci_upper"]), float(s["mean"]) + 4.0 * sd)
                grid = np.linspace(lo_g, hi_g, 160)
                dens = np.maximum(_mix_norm_density(grid, s), 0.0)
                x_title = f"{var_disp} ({lvl})" if lvl != var_disp else var_disp
                is_intercept = var_disp == "Intercept"
                chart = jg.marginal_posterior(
                    grid,
                    dens,
                    point_estimate=float(s["mean"]),
                    point_label="Mean",
                    ci_lower=float(s["ci_lower"]),
                    ci_upper=float(s["ci_upper"]),
                    ci_level=ci_level,
                    zero_line=(not is_intercept) and (lo_g < 0.0 < hi_g),
                    parameter_label=x_title,
                    y_label="Posterior Density",
                    x_domain=None,
                    width=460,
                    height=300,
                )
                slug = f"{slug_v}_{clean_slug(lvl)}" if lvl != var_disp else slug_v
                ttl = (
                    f"{title_prefix} \u2014 {var_disp} ({lvl})"
                    if lvl != var_disp
                    else f"{title_prefix} \u2014 {var_disp}"
                )
                report.plot(f"{prefix}/{slug}", ttl, chart, width=460, height=300)


def _logit_bounded_r2_kde(
    grid: np.ndarray,
    draw_arrays: list[np.ndarray],
    model_weights: list[float],
) -> np.ndarray | None:
    """Smooth logit-transformed bounded KDE on (0, 1) matching R NG `.banova_build_rsq_plot`.

    Excludes degenerate point mass at R² = 0 (null model) from the continuous density curve
    and scales by interior posterior mass so density smoothly approaches 0 at boundaries.
    """
    vals_parts: list[np.ndarray] = []
    wts_parts: list[np.ndarray] = []
    for arr_raw, w_m in zip(draw_arrays, model_weights):
        wf = float(w_m)
        if wf <= 0.0 or not math.isfinite(wf):
            continue
        arr = np.asarray(arr_raw, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        vals_parts.append(arr)
        wts_parts.append(np.full(arr.size, wf / float(arr.size), dtype=np.float64))
    if not vals_parts:
        return None

    vals = np.concatenate(vals_parts)
    wts = np.concatenate(wts_parts)
    w_tot = float(np.sum(wts))
    if w_tot <= 0.0 or not math.isfinite(w_tot):
        return None
    wts = wts / w_tot

    pos_mask = (vals > 1e-6) & (vals < 1.0 - 1e-6)
    if int(np.sum(pos_mask)) < 5:
        return None

    vals_in = vals[pos_mask]
    w_in = wts[pos_mask]
    mass_in = float(np.sum(w_in))
    if mass_in <= 0.0:
        return None
    w_in = w_in / mass_in

    z_in = np.log(vals_in / (1.0 - vals_in))
    z_sd = float(np.std(z_in, ddof=1)) if z_in.size > 1 else 0.0
    q25, q75 = np.quantile(z_in, [0.25, 0.75])
    iqr_sd = float((q75 - q25) / 1.34)
    scale = min(z_sd, iqr_sd) if (iqr_sd > 0.0 and z_sd > 0.0) else max(z_sd, iqr_sd)
    bw = max(0.9 * scale * (float(z_in.size) ** (-0.2)), 0.05)

    fx = np.zeros_like(grid, dtype=np.float64)
    inner = (grid > 1e-6) & (grid < 1.0 - 1e-6)
    if np.any(inner):
        xg = grid[inner]
        zg = np.log(xg / (1.0 - xg))
        # Vectorized weighted Gaussian kernel evaluation in logit space
        diff = (zg[:, None] - z_in[None, :]) / bw
        fz = np.exp(-0.5 * diff * diff) @ w_in / (bw * math.sqrt(2.0 * math.pi))
        fx[inner] = mass_in * fz / (xg * (1.0 - xg))

    fx = np.where(np.isfinite(fx) & (fx > 0.0), fx, 0.0)
    if float(np.max(fx)) <= 0.0:
        return None
    return fx


def _build_rsq_plot(post: dict[str, Any], ci_level: float) -> alt.LayerChart:
    sd = max(float(post["r_squared_sd"]), 1e-3)
    lo = max(0.0, float(post["r_squared_mean"]) - 4.0 * sd)
    hi = min(1.0, float(post["r_squared_mean"]) + 4.0 * sd)
    if hi - lo < 0.06:
        mid = 0.5 * (lo + hi)
        lo = max(0.0, mid - 0.03)
        hi = min(1.0, mid + 0.03)
    if hi <= lo:
        lo, hi = 0.0, 1.0
    grid = np.linspace(lo, hi, 200)
    emp_r2 = post.get("r2_emp_draws")
    dens: np.ndarray | None = None
    if emp_r2 is not None:
        dens = _logit_bounded_r2_kde(grid, emp_r2[0], emp_r2[1])
    if dens is None:
        comps = post.get("r2_components")
        if comps:
            dens = np.zeros_like(grid, dtype=np.float64)
            for w_k, mu_k, sd_k in comps:
                # Exclude degenerate null-model point mass at R^2=0 from continuous density curve
                if float(mu_k) <= 1e-6 and float(sd_k) <= 1e-6:
                    continue
                dens += float(w_k) * stats.norm.pdf(grid, loc=float(mu_k), scale=max(float(sd_k), 1e-3))
            if float(np.max(dens)) <= 0.0:
                dens = stats.norm.pdf(grid, loc=post["r_squared_mean"], scale=sd)
        else:
            dens = stats.norm.pdf(grid, loc=post["r_squared_mean"], scale=sd)
    dens = np.maximum(dens, 0.0)
    if lo <= 1e-6:
        dens[0] = 0.0
    if hi >= 1.0 - 1e-6:
        dens[-1] = 0.0
    return jg.marginal_posterior(
        grid,
        dens,
        point_estimate=float(post["r_squared_mean"]),
        point_label="Mean R²",
        ci_lower=float(post["r_squared_ci_lower"]),
        ci_upper=float(post["r_squared_ci_upper"]),
        ci_level=ci_level,
        zero_line=False,
        parameter_label="R²",
        y_label="Posterior Density",
        x_domain=None,
        width=460,
        height=300,
    )


def _build_bayes_param_design(
    y_len: int,
    fixed_dict: dict[str, list[str]],
    random_dict: dict[str, list[str]],
    cov_dict: dict[str, list[float]],
    summaries: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build full one-hot/centered covariate design matrix aligned column-for-column with `summaries`."""
    all_facs: dict[str, np.ndarray] = {}
    for k, v in fixed_dict.items():
        all_facs[k] = np.asarray(v, dtype=object)
    for k, v in random_dict.items():
        all_facs[k] = np.asarray(v, dtype=object)
    all_covs: dict[str, np.ndarray] = {}
    for k, v in cov_dict.items():
        arr = np.asarray(v, dtype=np.float64)
        all_covs[k] = arr - float(np.mean(arr))

    cols: list[np.ndarray] = []
    mu_vec: list[float] = []
    for s in summaries:
        nm = str(s["name"])
        mu_vec.append(float(s["mean"]))
        if nm == "mu":
            cols.append(np.ones(y_len, dtype=np.float64))
            continue
        vec = np.ones(y_len, dtype=np.float64)
        for seg in nm.split(":"):
            if "-" in seg:
                sid, lv = seg.split("-", 1)
                if sid in all_facs:
                    vec = vec * (all_facs[sid] == lv).astype(np.float64)
            elif seg in all_covs:
                vec = vec * all_covs[seg]
        cols.append(vec)
    if not cols:
        return np.ones((y_len, 1), dtype=np.float64), np.zeros(1, dtype=np.float64)
    return np.column_stack(cols), np.asarray(mu_vec, dtype=np.float64)


def _compute_posterior_predictive_residuals(
    y: np.ndarray,
    fixed_dict: dict[str, list[str]],
    random_dict: dict[str, list[str]],
    cov_dict: dict[str, list[float]],
    per_model_posts: list[dict[str, Any]],
    weights: np.ndarray,
    ci_level: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-observation posterior predictive residual mean & CrI across weighted models."""
    n = len(y)
    rng = np.random.default_rng(seed)
    n_draws = 800
    counts = rng.multinomial(n_draws, weights)
    resid_draws_list: list[np.ndarray] = []

    for idx, cnt in enumerate(counts):
        c_int = int(cnt)
        if c_int <= 0:
            continue
        p = per_model_posts[idx]
        Z, mu_vec = _build_bayes_param_design(
            n, fixed_dict, random_dict, cov_dict, p["summaries"]
        )
        yhat_mean = Z @ mu_vec
        sig2 = max(float(p.get("sig2_mean", np.var(y - yhat_mean, ddof=1))), 1e-12)
        U, svals, _ = np.linalg.svd(Z, full_matrices=False)
        keep = svals > (1e-10 * float(svals[0])) if len(svals) > 0 and svals[0] > 0 else np.zeros(len(svals), dtype=bool)
        U_k = U[:, keep]
        r_rank = U_k.shape[1]
        if r_rank > 0:
            eps = rng.normal(0.0, math.sqrt(sig2), size=(r_rank, c_int))
            yhat_draws = yhat_mean[:, None] + U_k @ eps
        else:
            yhat_draws = np.repeat(yhat_mean[:, None], c_int, axis=1)
        resid_draws_list.append(y[:, None] - yhat_draws)

    all_resids = np.hstack(resid_draws_list)
    mean_r = np.mean(all_resids, axis=1)
    h = (1.0 - ci_level) / 2.0
    q_lo, q_hi = np.quantile(all_resids, [h, 1.0 - h], axis=1)
    return mean_r, q_lo, q_hi


# ── Shared Runner ────────────────────────────────────────────────────────────


def _run_bayesian_anova_ancova(
    data: jasp.Dataset, opts: _BayesianAnovaBaseOptions, *, is_ancova: bool
) -> jasp.Report:
    report = jasp.Report()
    label = "ANCOVA" if is_ancova else "ANOVA"
    covs = list(opts.covariates) if isinstance(opts, BayesianAncovaOptions) else []
    all_facs = list(dict.fromkeys([*opts.fixedFactors, *opts.randomFactors]))

    bf_col_label = jg.bf_symbol(opts.bayesFactorType, "two-sided")
    model_cols = [
        jasp.TableColumn(key="model", label="Models", type="string"),
        jasp.TableColumn(key="p_m", label="P(M)", type="number"),
        jasp.TableColumn(key="p_m_data", label="P(M|data)", type="number"),
        jasp.TableColumn(key="bf_m", label="BFₘ", type="number"),
        jasp.TableColumn(key="bf", label=bf_col_label, type="number"),
        jasp.TableColumn(key="error_pct", label="error %", type="number"),
    ]

    if not opts.dependent or (not all_facs and not covs):
        report.table("model_comparison", "Model Comparison", columns=model_cols, rows=[])
        report.callout(
            "setup_hint",
            f"Assign a Dependent Variable and at least one Factor to run Bayesian {label}.",
            level="info",
            title="Waiting for variables",
        )
        return report

    terms_parsed = opts.modelTerms or default_model_terms(all_facs, covs)
    if not terms_parsed:
        raise ValueError("At least one model term is required.")

    dep_col = opts.dependent
    req_cols = list(dict.fromkeys([dep_col, *all_facs, *covs]))
    display_map = build_display_map(data, req_cols)
    dep_disp = display_map.get(dep_col, jg.decode_label(dep_col))

    sub = data.select(req_cols)
    raw_df = sub.to_polars()
    raw_rids = sub.base_row_ids()
    if raw_rids is None or len(raw_rids) != raw_df.height:
        raw_rids = list(range(raw_df.height))

    valid_exprs: list[pl.Expr] = [
        pl.col(dep_col).cast(pl.Float64).is_finite()
    ] + [pl.col(cv).cast(pl.Float64).is_finite() for cv in covs] + [
        pl.col(fv).is_not_null() for fv in all_facs
    ]
    mask_series = raw_df.select(pl.all_horizontal(valid_exprs).alias("__ok")).get_column("__ok")
    ok_list = mask_series.to_list()
    df_clean = raw_df.filter(mask_series)
    rids_clean = [int(rid) for rid, ok in zip(raw_rids, ok_list) if ok]

    if df_clean.height < 3:
        raise ValueError("Not enough complete observations for Bayesian ANOVA.")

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

    # Map original column names to deterministic order-independent safe identifiers (`F_<hash>`, `R_<hash>`, `C_<hash>`)
    safe_map: dict[str, str] = {}
    s2o: dict[str, str] = {}
    used_sids: set[str] = set()
    for f in sorted(opts.fixedFactors):
        if f not in safe_map:
            sid = _det_safe_id("F", f, used_sids)
            safe_map[f] = sid
            s2o[sid] = f
    for r in sorted(opts.randomFactors):
        if r not in safe_map:
            sid = _det_safe_id("R", r, used_sids)
            safe_map[r] = sid
            s2o[sid] = r
    for c in sorted(covs):
        if c not in safe_map:
            sid = _det_safe_id("C", c, used_sids)
            safe_map[c] = sid
            s2o[sid] = c
    var_order: dict[str, int] = {
        safe_map[v]: idx
        for idx, v in enumerate([*opts.fixedFactors, *opts.randomFactors, *covs])
        if v in safe_map
    }

    y_arr = np.asarray(
        df_clean.get_column(dep_col).cast(pl.Float64).to_numpy(), dtype=np.float64
    )
    fixed_dict = {
        safe_map[f]: df_clean.get_column(f).cast(pl.String).to_list()
        for f in opts.fixedFactors
    }
    random_dict = {
        safe_map[r]: df_clean.get_column(r).cast(pl.String).to_list()
        for r in opts.randomFactors
        if r in safe_map
    }
    fac_levels = factor_level_orders(df_clean, all_facs)
    safe_factor_levels = {
        safe_map[f]: fac_levels[f] for f in all_facs if f in safe_map
    }
    cov_dict = {
        safe_map[c]: [float(x) for x in df_clean.get_column(c).cast(pl.Float64).to_list()]
        for c in covs
    }

    tested_safe: list[list[str]] = []
    nuisance_safe: list[list[str]] = []
    term_comp_order: dict[frozenset[str], list[str]] = {}
    for t in terms_parsed:
        st = [safe_map[c] for c in t.components if c in safe_map]
        if not st:
            continue
        if len(st) > 1:
            term_comp_order.setdefault(frozenset(st), list(st))
        if t.isNuisance:
            nuisance_safe.append(st)
        else:
            tested_safe.append(st)

    if not tested_safe:
        raise ValueError(
            "Bayes factor is undefined -- all effects are specified as nuisance."
        )

    subsets = _enumerate_models(
        tested_safe, nuisance_safe, opts.enforcePrincipleOfMarginalityFixedEffects
    )
    jasp.check_limit(
        "models",
        len(subsets),
        100,
        step_id="banova_model_space",
        title="Model Comparison",
    )

    eff_seed = opts.seed if opts.setSeed else 42
    num_acc_iters = (
        opts.samplesNumericAccuracy
        if opts.samplingMethodNumericAccuracy == "manual"
        else 10000
    )
    mcmc_iters_bma = opts.samplesMCMC if opts.samplingMethodMCMC == "manual" else 10000
    mcmc_iters_smi = opts.samplesMCMC if opts.samplingMethodMCMC == "manual" else 1000
    rs_method = "laplace" if opts.integrationMethod == "laplace" else "auto"

    cov_safe_set = {safe_map[c] for c in covs if c in safe_map}
    if opts.priorSpecificationMode == "perTerm":
        eff_rscale_fixed = 0.5
        eff_rscale_random = 1.0
        eff_rscale_cont = opts.cauchyPriorScaleCovariates if is_ancova else 0.354
        rscale_effects: dict[str, float] | None = {}
        for item in opts.customPriorSpecification:
            if is_ancova and any(c in covs for c in item.components):
                continue
            sc = [safe_map[c] for c in item.components if c in safe_map]
            if sc and not any(s in cov_safe_set for s in sc):
                rscale_effects[term_key(sc)] = float(item.scaleFixedEffects)
    else:
        eff_rscale_fixed = opts.cauchyPriorScaleFixedEffects
        eff_rscale_random = opts.cauchyPriorScaleRandomEffects
        eff_rscale_cont = opts.cauchyPriorScaleCovariates if is_ancova else 0.354
        rscale_effects = None

    # Evaluate each model via its own CAS-cached step with sliced dicts!
    raw_bfs: list[dict[str, float]] = []
    model_term_lists: list[list[list[str]]] = []
    eff_bf_iters = 10000 if rs_method == "laplace" else num_acc_iters
    for chosen in subsets:
        m_terms = [*nuisance_safe, *chosen]
        model_term_lists.append(m_terms)
        c_terms, f_sub, r_sub, c_sub, lv_sub, eff_rf, eff_rr, eff_rc, rs_eff_sub = _slice_model_inputs(
            fixed_dict,
            random_dict,
            cov_dict,
            safe_factor_levels,
            m_terms,
            eff_rscale_fixed,
            eff_rscale_random,
            eff_rscale_cont,
            rscale_effects,
        )
        res_m = _single_model_bf_step(
            y_arr,
            f_sub,
            r_sub,
            c_sub,
            c_terms,
            eff_rf,
            eff_rr,
            eff_rc,
            rs_eff_sub,
            rs_method,
            eff_bf_iters,
            eff_seed,
            factor_levels=lv_sub,
        )
        raw_bfs.append(res_m)

    null_lbf = float(raw_bfs[0]["log_bf10"])
    null_err = float(raw_bfs[0]["rel_error"])

    prior_probs = _compute_prior_probs(
        subsets,
        tested_safe,
        opts.modelPrior,
        opts.betaBinomialParameterA,
        opts.betaBinomialParameterB,
        opts.wilsonParameterLambda,
        opts.castilloParameterU,
        opts.bernoulliParameter,
        opts.customPriorSpecification,
        safe_map,
        enforce_marginality=opts.enforcePrincipleOfMarginalityFixedEffects,
    )

    log_bf_vs_null = [float(r["log_bf10"]) - null_lbf for r in raw_bfs]
    err_vs_null = [
        0.0 if idx == 0 else math.hypot(float(r["rel_error"]), null_err)
        for idx, r in enumerate(raw_bfs)
    ]

    mp = jbayes.compute_model_posteriors(log_bf_vs_null, prior_probs)
    log_priors = [float(v) for v in mp.log_prior_probs]
    log_posts = [float(v) for v in mp.log_post_probs]
    post_probs = [float(v) for v in mp.post_probs]
    bf_ms = [float(v) for v in mp.bf_m]

    def _fmt_safe_term(st: list[str]) -> str:
        return term_display_str([s2o.get(c, c) for c in st], display_map)

    nuis_txt = ", ".join(_fmt_safe_term(nt) for nt in nuisance_safe)
    model_rows: list[dict[str, Any]] = []
    for idx, (chosen, m_terms) in enumerate(zip(subsets, model_term_lists)):
        is_null = len(chosen) == 0
        if is_null:
            lbl = f"Null model (incl. {nuis_txt})" if nuisance_safe else "Null model"
        else:
            parts = chosen if opts.hideNuisanceParameters else [*chosen, *nuisance_safe]
            lbl = " + ".join(_fmt_safe_term(t) for t in parts)
        model_rows.append(
            {
                "idx": idx,
                "label": lbl,
                "terms": m_terms,
                "chosen_keys": frozenset(term_key_canon(t) for t in chosen),
                "prior_prob": prior_probs[idx],
                "post_prob": post_probs[idx],
                "bf_m": bf_ms[idx],
                "log_bf10": log_bf_vs_null[idx],
                "rel_error": err_vs_null[idx],
                "is_null": is_null,
            }
        )

    # ── 1. Model Comparison Table ───────────────────────────────────────────
    sorted_models = sorted(
        model_rows,
        key=lambda m: (
            m["post_prob"] if math.isfinite(m["post_prob"]) else -1.0,
            m["log_bf10"] if math.isfinite(m["log_bf10"]) else -1e300,
        ),
        reverse=True,
    )
    if opts.bayesFactorOrder == "nullModelTop":
        ordered_models = [
            *[m for m in sorted_models if m["is_null"]],
            *[m for m in sorted_models if not m["is_null"]],
        ]
    else:
        ordered_models = sorted_models

    ref_lbf = ordered_models[0]["log_bf10"] if ordered_models else 0.0
    ref_err = ordered_models[0]["rel_error"] if ordered_models else 0.0
    shown_models = (
        ordered_models[: opts.numModelsShown]
        if opts.modelsShown == "limited"
        else ordered_models
    )
    mc_rows: list[dict[str, Any]] = []
    for pos, m in enumerate(shown_models):
        rel_lbf = m["log_bf10"] - ref_lbf
        if pos == 0:
            bf_val = 0.0 if opts.bayesFactorType == "LogBF10" else 1.0
            err_val: float | None = None
        else:
            bf_val = jg.bf_display_value(
                safe_exp(rel_lbf), opts.bayesFactorType, log_bf10=rel_lbf
            )
            if math.isfinite(m["rel_error"]) and math.isfinite(ref_err):
                err_val = math.hypot(m["rel_error"], ref_err) * 100.0
            else:
                err_val = None
        mc_rows.append(
            sanitize_row(
                {
                    "model": m["label"],
                    "p_m": m["prior_prob"],
                    "p_m_data": m["post_prob"],
                    "bf_m": m["bf_m"],
                    "bf": bf_val,
                    "error_pct": err_val,
                }
            )
        )

    mc_footnotes: list[jasp.Footnote] = []
    if nuisance_safe:
        mc_footnotes.append(
            jasp.Footnote(id="fn_nuis", text=f"All models include {nuis_txt}.")
        )
    if opts.modelsShown == "limited" and len(ordered_models) > len(shown_models):
        mc_footnotes.append(
            jasp.Footnote(
                id="fn_trunc",
                text=f"Table displays the top {len(shown_models)} of {len(ordered_models)} models.",
            )
        )

    report.table(
        "model_comparison",
        "Model Comparison",
        columns=model_cols,
        rows=mc_rows,
        footnotes=mc_footnotes,
    )

    # ── 2. Analysis of Effects Table ────────────────────────────────────────
    if opts.effects:
        use_matched = (
            opts.effectsType == "matchedModels"
            and opts.enforcePrincipleOfMarginalityFixedEffects
        )
        eff_rows: list[dict[str, Any]] = []
        for tt in tested_safe:
            tk = term_key_canon(tt)
            tset = set(tt)
            if use_matched:
                higher_keys = {
                    term_key_canon(other)
                    for other in tested_safe
                    if len(other) > len(tt) and tset < set(other)
                }
                inc_idx = [
                    i
                    for i, m in enumerate(model_rows)
                    if tk in m["chosen_keys"] and m["chosen_keys"].isdisjoint(higher_keys)
                ]
                stripped = {m["chosen_keys"] - {tk} for m in [model_rows[i] for i in inc_idx]}
                exc_idx = [
                    i for i, m in enumerate(model_rows) if m["chosen_keys"] in stripped
                ]
            else:
                inc_idx = [i for i, m in enumerate(model_rows) if tk in m["chosen_keys"]]
                exc_idx = [i for i, m in enumerate(model_rows) if tk not in m["chosen_keys"]]

            lp_in = logsumexp([log_priors[i] for i in inc_idx])
            lp_ex = logsumexp([log_priors[i] for i in exc_idx])
            lpo_in = logsumexp([log_posts[i] for i in inc_idx])
            lpo_ex = logsumexp([log_posts[i] for i in exc_idx])
            p_in = safe_exp(lp_in) if inc_idx else 0.0
            p_ex = safe_exp(lp_ex) if exc_idx else 0.0
            po_in = safe_exp(lpo_in) if inc_idx else 0.0
            po_ex = safe_exp(lpo_ex) if exc_idx else 0.0
            if inc_idx and exc_idx and math.isfinite(lp_in) and math.isfinite(lp_ex):
                if math.isfinite(lpo_in) and math.isfinite(lpo_ex):
                    log_bf_in = (lpo_in - lpo_ex) - (lp_in - lp_ex)
                    bf_in_disp = jg.bf_display_value(
                        safe_exp(log_bf_in), opts.bayesFactorType, log_bf10=log_bf_in
                    )
                elif math.isfinite(lpo_in):
                    bf_in_disp = float("inf")
                else:
                    bf_in_disp = 0.0
            else:
                bf_in_disp = float("nan")
            eff_rows.append(
                sanitize_row(
                    {
                        "effect": _fmt_safe_term(tt),
                        "p_incl": p_in,
                        "p_excl": p_ex,
                        "p_incl_data": po_in,
                        "p_excl_data": po_ex,
                        "bf_incl": bf_in_disp,
                    }
                )
            )
        bf_incl_lbl = jbayes.bf_incl_header(opts.bayesFactorType)
        eff_fn = (
            "Compares models that contain the effect to equivalent models stripped of the effect. "
            "Higher-order interactions are excluded. Analysis suggested by Sebastiaan Mathôt."
            if use_matched
            else "Effects are computed across all models."
        )
        report.table(
            "analysis_of_effects",
            "Analysis of Effects",
            columns=[
                jasp.TableColumn(key="effect", label="Effects", type="string"),
                jasp.TableColumn(key="p_incl", label="P(incl)", type="number"),
                jasp.TableColumn(key="p_excl", label="P(excl)", type="number"),
                jasp.TableColumn(key="p_incl_data", label="P(incl|data)", type="number"),
                jasp.TableColumn(key="p_excl_data", label="P(excl|data)", type="number"),
                jasp.TableColumn(key="bf_incl", label=bf_incl_lbl, type="number"),
            ],
            rows=eff_rows,
            footnotes=[jasp.Footnote(id="fn_eff", text=eff_fn)],
        )

    # ── 3. Model-Averaged Posterior Summary, R², and Plots ──────────────────
    need_bma = (
        opts.posteriorEstimates
        or opts.criTable
        or opts.modelAveragedPosteriorPlot
        or opts.rsqPlot
        or opts.qqPlot
    )
    bma_post: dict[str, Any] | None = None
    bma_per_model_posts: list[dict[str, Any]] = []
    bma_weights = np.array([], dtype=np.float64)
    if need_bma:
        active, bma_weights, omitted_mass = select_bma_models(
            sorted_models,
            get_prob=lambda m: m["post_prob"],
            get_terms=lambda m: [term_key(t) for t in m["terms"]],
            target_mass=0.999,
            min_prob=1e-5,
            max_models=512,
        )
        bma_per_model_posts = []
        for m in active:
            c_terms, f_sub, r_sub, c_sub, lv_sub, eff_rf, eff_rr, eff_rc, rs_eff_sub = _slice_model_inputs(
                fixed_dict,
                random_dict,
                cov_dict,
                safe_factor_levels,
                m["terms"],
                eff_rscale_fixed,
                eff_rscale_random,
                eff_rscale_cont,
                rscale_effects,
            )
            bma_per_model_posts.append(
                _posterior_sample_step(
                    y_arr,
                    f_sub,
                    r_sub,
                    c_sub,
                    c_terms,
                    eff_rf,
                    eff_rr,
                    eff_rc,
                    rs_eff_sub,
                    mcmc_iters_bma,
                    opts.credibleInterval,
                    eff_seed,
                    factor_levels=lv_sub,
                )
            )
        bma_post = _mix_model_posteriors(
            bma_per_model_posts, bma_weights, opts.credibleInterval, eff_seed, omitted_mass=omitted_mass
        )

    bma_summaries_disp = (
        _order_summaries_for_display(
            bma_post["summaries"], var_order, safe_factor_levels, term_comp_order=term_comp_order
        )
        if bma_post is not None
        else []
    )
    ci_pct = int(round(opts.credibleInterval * 100))
    if opts.posteriorEstimates and bma_post is not None:
        ci_over = f"{ci_pct}% Credible Interval"
        est_rows = []
        for s in bma_summaries_disp:
            var_d, lvl = _split_safe_param(
                s["name"], s2o, display_map, var_order=var_order, term_comp_order=term_comp_order
            )
            est_rows.append(
                sanitize_row(
                    {
                        "variable": var_d,
                        "level": lvl,
                        "mean": s["mean"],
                        "sd": s["sd"],
                        "ci_lo": s["ci_lower"],
                        "ci_hi": s["ci_upper"],
                    }
                )
            )
        bma_omitted = float(bma_post.get("omitted_mass", 0.0))
        bma_fn = (
            [
                jasp.Footnote(
                    id="fn_bma_omitted",
                    text=f"Models accounting for {bma_omitted * 100:.2f}% of posterior probability were omitted due to the model limit.",
                )
            ]
            if bma_omitted > 1e-3
            else []
        )
        report.table(
            "model_averaged_posterior_summary",
            "Model Averaged Posterior Summary",
            columns=[
                jasp.TableColumn(key="variable", label="Variable", type="string", combineAbove=True),
                jasp.TableColumn(key="level", label="Level", type="string"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_over, type="number"),
                jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_over, type="number"),
            ],
            rows=est_rows,
            footnotes=bma_fn,
        )

    if opts.criTable and bma_post is not None:
        ci_over = f"{ci_pct}% Credible Interval"
        bma_omitted = float(bma_post.get("omitted_mass", 0.0))
        r2_fn = (
            [
                jasp.Footnote(
                    id="fn_r2_omitted",
                    text=f"Models accounting for {bma_omitted * 100:.2f}% of posterior probability were omitted due to the model limit.",
                )
            ]
            if bma_omitted > 1e-3
            else []
        )
        report.table(
            "model_averaged_r2",
            "Model Averaged R²",
            columns=[
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_over, type="number"),
                jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_over, type="number"),
            ],
            rows=[
                sanitize_row(
                    {
                        "mean": bma_post["r_squared_mean"],
                        "ci_lo": bma_post["r_squared_ci_lower"],
                        "ci_hi": bma_post["r_squared_ci_upper"],
                    }
                )
            ],
            footnotes=r2_fn,
        )

    if opts.modelAveragedPosteriorPlot and bma_post is not None:
        _emit_marginal_posterior_plots(
            bma_summaries_disp,
            s2o,
            display_map,
            opts.groupPosterior,
            opts.credibleInterval,
            "plots/model_averaged_posterior",
            "Model Averaged Posterior",
            report,
            var_order=var_order,
            term_comp_order=term_comp_order,
        )

    if opts.rsqPlot and bma_post is not None:
        report.plot(
            "plots/model_averaged_r2",
            "Model Averaged Posterior R²",
            _build_rsq_plot(bma_post, opts.credibleInterval),
            width=460,
            height=300,
        )

    if opts.qqPlot and bma_per_model_posts:
        resid_qq, lo_qq, hi_qq = _compute_posterior_predictive_residuals(
            y_arr,
            fixed_dict,
            random_dict,
            cov_dict,
            bma_per_model_posts,
            bma_weights,
            opts.credibleInterval,
            eff_seed,
        )
        if float(np.std(resid_qq)) > 0.0:
            with report.optional("plots/qq_residuals", title="Q-Q Plot of Residuals"):
                jasp.check_limit(
                    "observations",
                    len(resid_qq),
                    100_000,
                    step_id="banova_qq_plot",
                    title="Q-Q Plot of Residuals",
                )
                report.plot(
                    "plots/qq_residuals",
                    "Q-Q Plot of Residuals",
                    qq_plot_with_cri(
                        resid_qq,
                        lower=lo_qq,
                        upper=hi_qq,
                        row_ids=rids_clean,
                        y_label="Standardized Residuals",
                        standardize=True,
                        ci_level=opts.credibleInterval,
                        width=440,
                        height=320,
                    ),
                    width=440,
                    height=320,
                )

    # ── 4. Single Model Inference ───────────────────────────────────────────
    need_single = (
        opts.singleModelEstimates
        or opts.singleModelCriTable
        or opts.singleModelPosteriorPlot
        or opts.singleModelQqPlot
        or opts.singleModelRsqPlot
    )
    if need_single and opts.singleModelTerms:
        sm_safe = [
            [safe_map[c] for c in t if c in safe_map]
            for t in opts.singleModelTerms
        ]
        sm_safe = [t for t in sm_safe if t]
        dedup_sm: list[list[str]] = []
        seen_sm: set[str] = set()
        for t in [*nuisance_safe, *sm_safe]:
            tk = term_key_canon(t)
            if tk not in seen_sm:
                seen_sm.add(tk)
                dedup_sm.append(t)

        sm_post: dict[str, Any] | None = None
        if dedup_sm and (
            opts.singleModelEstimates
            or opts.singleModelCriTable
            or opts.singleModelPosteriorPlot
            or opts.singleModelRsqPlot
            or opts.singleModelQqPlot
        ):
            c_terms, f_sub, r_sub, c_sub, lv_sub, eff_rf, eff_rr, eff_rc, rs_eff_sub = _slice_model_inputs(
                fixed_dict,
                random_dict,
                cov_dict,
                safe_factor_levels,
                dedup_sm,
                eff_rscale_fixed,
                eff_rscale_random,
                eff_rscale_cont,
                rscale_effects,
            )
            sm_post = _posterior_sample_step(
                y_arr,
                f_sub,
                r_sub,
                c_sub,
                c_terms,
                eff_rf,
                eff_rr,
                eff_rc,
                rs_eff_sub,
                mcmc_iters_smi,
                opts.credibleInterval,
                eff_seed,
                factor_levels=lv_sub,
            )

        sm_summaries_disp = (
            _order_summaries_for_display(
                sm_post["summaries"], var_order, safe_factor_levels, term_comp_order=term_comp_order
            )
            if sm_post is not None
            else []
        )
        if opts.singleModelEstimates and sm_post is not None:
            ci_over = f"{ci_pct}% Credible Interval"
            sm_rows = []
            for s in sm_summaries_disp:
                var_d, lvl = _split_safe_param(
                    s["name"], s2o, display_map, var_order=var_order, term_comp_order=term_comp_order
                )
                sm_rows.append(
                    sanitize_row(
                        {
                            "variable": var_d,
                            "level": lvl,
                            "mean": s["mean"],
                            "sd": s["sd"],
                            "ci_lo": s["ci_lower"],
                            "ci_hi": s["ci_upper"],
                        }
                    )
                )
            report.table(
                "single_model_posterior_summary",
                "Single Model Posterior Summary",
                columns=[
                    jasp.TableColumn(key="variable", label="Variable", type="string", combineAbove=True),
                    jasp.TableColumn(key="level", label="Level", type="string"),
                    jasp.TableColumn(key="mean", label="Mean", type="number"),
                    jasp.TableColumn(key="sd", label="SD", type="number"),
                    jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_over, type="number"),
                    jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_over, type="number"),
                ],
                rows=sm_rows,
            )

        if opts.singleModelCriTable and sm_post is not None:
            ci_over = f"{ci_pct}% Credible Interval"
            report.table(
                "single_model_r2",
                "Single Model R²",
                columns=[
                    jasp.TableColumn(key="mean", label="Mean", type="number"),
                    jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_over, type="number"),
                    jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_over, type="number"),
                ],
                rows=[
                    sanitize_row(
                        {
                            "mean": sm_post["r_squared_mean"],
                            "ci_lo": sm_post["r_squared_ci_lower"],
                            "ci_hi": sm_post["r_squared_ci_upper"],
                        }
                    )
                ],
            )

        if opts.singleModelPosteriorPlot and sm_post is not None:
            _emit_marginal_posterior_plots(
                sm_summaries_disp,
                s2o,
                display_map,
                opts.singleModelGroupPosterior,
                opts.credibleInterval,
                "plots/single_model_posterior",
                "Single Model Posterior",
                report,
                var_order=var_order,
                term_comp_order=term_comp_order,
            )

        if opts.singleModelQqPlot and sm_post is not None:
            resid_sm, lo_sm, hi_sm = _compute_posterior_predictive_residuals(
                y_arr,
                fixed_dict,
                random_dict,
                cov_dict,
                [sm_post],
                np.array([1.0], dtype=np.float64),
                opts.credibleInterval,
                eff_seed,
            )
            if float(np.std(resid_sm)) > 0.0:
                with report.optional(
                    "plots/single_model_qq", title="Single Model Q-Q Plot of Residuals"
                ):
                    jasp.check_limit(
                        "observations",
                        len(resid_sm),
                        100_000,
                        step_id="banova_single_qq_plot",
                        title="Single Model Q-Q Plot of Residuals",
                    )
                    report.plot(
                        "plots/single_model_qq",
                        "Single Model Q-Q Plot of Residuals",
                        qq_plot_with_cri(
                            resid_sm,
                            lower=lo_sm,
                            upper=hi_sm,
                            row_ids=rids_clean,
                            y_label="Standardized Residuals",
                            standardize=True,
                            ci_level=opts.credibleInterval,
                            width=440,
                            height=320,
                        ),
                        width=440,
                        height=320,
                    )

        if opts.singleModelRsqPlot and sm_post is not None:
            report.plot(
                "plots/single_model_r2",
                "Single Model Posterior R²",
                _build_rsq_plot(sm_post, opts.credibleInterval),
                width=460,
                height=300,
            )

    # ── 5. Bayesian Post Hoc Comparisons ────────────────────────────────────
    if opts.postHocTerms:
        suffix_u = ",ᵤ" if opts.postHocNullControl else ""
        ph_bf_label = (
            f"log(BF₁₀{suffix_u})"
            if opts.bayesFactorType == "LogBF10"
            else (f"BF₀₁{suffix_u}" if opts.bayesFactorType == "BF01" else f"BF₁₀{suffix_u}")
        )
        for ph_t in opts.postHocTerms:
            fname = ph_t[0]
            if fname not in opts.fixedFactors:
                continue
            f_disp = display_map.get(fname, jg.decode_label(fname))
            ph_raw = _bayes_posthoc_step(
                y_arr,
                df_clean.get_column(fname).cast(pl.String).to_list(),
                opts.postHocNullControl,
                levels=fac_levels.get(fname),
            )
            jbayes.emit_westfall_post_hoc_table(
                report,
                f"post_hoc/{clean_slug(fname)}",
                f"Post Hoc Comparisons \u2014 {f_disp}",
                ph_raw,
                bf_type=opts.bayesFactorType,
                null_control=opts.postHocNullControl,
                footnote_id=f"fn_ph_{clean_slug(fname)}",
                sanitize_fn=sanitize_row,
            )

    # ── 6. Descriptives Table ───────────────────────────────────────────────
    if opts.descriptives and opts.fixedFactors:
        d_raw = compute_grouped_descriptives(
            y_arr,
            df_clean,
            opts.fixedFactors,
            fac_levels,
            ci_level=opts.credibleInterval,
        )
        ci_over = f"{ci_pct}% Credible Interval"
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
            jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_over, type="number"),
            jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_over, type="number"),
        ]
        dk = [c.key for c in d_cols]
        report.table(
            "descriptives",
            f"Descriptives - {dep_disp}",
            columns=d_cols,
            rows=[sanitize_row({k: r.get(k) for k in dk}) for r in d_raw],
        )

    # ── 7. Common Plots (Descriptives, Bar, Raincloud) ──────────────────────
    fac_df = df_clean.select(all_facs) if all_facs else pl.DataFrame()
    emit_anova_common_plots(
        report,
        y_arr,
        fac_df,
        fac_levels,
        rids_clean,
        dep_disp,
        display_map,
        desc_x=opts.descriptivePlotHorizontalAxis,
        desc_lines=opts.descriptivePlotSeparateLines,
        desc_sep=opts.descriptivePlotSeparatePlot,
        desc_ci=opts.descriptivePlotCi,
        desc_err_type="ci",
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
        qq_plot=False,
    )

    return report


@jasp.analysis("AnovaBayesian", options_model=BayesianAnovaOptions)
def anova_bayesian(data: jasp.Dataset, opts: BayesianAnovaOptions) -> jasp.Report:
    """Bayesian ANOVA powered by `jaspbayes_rs` and `jasp-graphs`."""
    return _run_bayesian_anova_ancova(data, opts, is_ancova=False)


@jasp.analysis("AncovaBayesian", options_model=BayesianAncovaOptions)
def ancova_bayesian(data: jasp.Dataset, opts: BayesianAncovaOptions) -> jasp.Report:
    """Bayesian ANCOVA powered by `jaspbayes_rs` and `jasp-graphs`."""
    return _run_bayesian_anova_ancova(data, opts, is_ancova=True)
