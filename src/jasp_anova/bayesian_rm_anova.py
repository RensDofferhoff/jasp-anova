"""Bayesian Repeated Measures ANOVA powered by `jasp-sdk` + `jasp-graphs` + pure-Rust `jaspbayes_rs`."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg

from ._common import (
    qq_plot_with_cri,
    select_bma_models,
    weighted_empirical_quantiles,
)

SUBJECT_COL = "subject"
INTERACTION_SEP = " ✻ "


def _import_jaspbayes() -> Any:
    return jbayes.import_jaspbayes("Bayesian Repeated Measures ANOVA")


def _unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML variable/list payloads like `{'value': ..., 'types': ...}`."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val
    ):
        return val["value"]
    return val


def _coerce_str_list(val: Any) -> list[str]:
    v = _unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = _unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def _coerce_single_str(val: Any) -> str:
    v = _unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(v[0]) if v else ""
    return str(v)


def _normalize_ci_level(val: Any) -> Any:
    if isinstance(val, (int, float)) and 1.0 < float(val) < 100.0:
        return float(val) / 100.0
    return val


def _coerce_components(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    return []


class RMFactorSpec(BaseModel):
    name: str
    levels: list[str]


class ModelTermSpec(BaseModel):
    components: list[str]
    isNuisance: bool = False


class CustomPriorItem(BaseModel):
    components: list[str]
    inclusionProbability: float = 0.5
    scaleFixedEffects: float = 0.5


class BayesianRMAnovaOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # Design specification
    repeatedMeasuresFactors: list[RMFactorSpec] = Field(default_factory=list)
    repeatedMeasuresCells: list[str] = Field(default_factory=list)
    betweenSubjectFactors: list[str] = jasp.Vars(min_levels=2)
    covariates: list[str] = jasp.Vars(min_numeric_levels=2)

    # Model terms
    modelTerms: list[ModelTermSpec] = Field(default_factory=list)

    # Main output & ordering
    bayesFactorOrder: Literal["bestModelTop", "nullModelTop"] = "bestModelTop"
    bayesFactorType: jg.BFType = "BF10"
    modelsShown: Literal["limited", "unlimited"] = "limited"
    numModelsShown: int = Field(default=10, ge=1)

    effects: bool = False
    effectsType: Literal["allModels", "matchedModels"] = "allModels"
    posteriorEstimates: bool = False
    credibleInterval: float = Field(default=0.95, gt=0.0, lt=1.0)
    criTable: bool = False
    descriptives: bool = False

    # Model-averaged plots
    modelAveragedPosteriorPlot: bool = False
    groupPosterior: Literal["grouped", "individual"] = "grouped"
    qqPlot: bool = False
    rsqPlot: bool = False

    # Single model inference
    singleModelTerms: list[list[str]] = Field(default_factory=list)
    singleModelEstimates: bool = False
    singleModelCriTable: bool = False
    singleModelPosteriorPlot: bool = False
    singleModelGroupPosterior: Literal["grouped", "individual"] = "grouped"
    singleModelQqPlot: bool = False
    singleModelRsqPlot: bool = False

    # Post hoc tests
    postHocTerms: list[str] = Field(default_factory=list)
    postHocNullControl: bool = True

    # Descriptives plots
    descriptivePlotHorizontalAxis: str = ""
    descriptivePlotSeparateLines: str = ""
    descriptivePlotSeparatePlot: str = ""
    descriptivePlotCi: bool = True
    descriptivePlotCiLevel: float = Field(default=0.95, gt=0.0, lt=1.0)
    descriptivePlotYAxisLabel: str = ""

    # Bar plots
    barPlotHorizontalAxis: str = ""
    barPlotSeparatePlots: str = ""
    barPlotErrorBars: bool = False
    barPlotErrorBarType: Literal["ci", "se"] = "ci"
    barPlotCiInterval: float = Field(default=0.95, gt=0.0, lt=1.0)
    barPlotHorizontalZeroFix: bool = True
    labelYAxisTwo: str = ""

    # Raincloud plots
    rainCloudHorizontalAxis: str = ""
    rainCloudSeparatePlots: str = ""
    rainCloudHorizontalDisplay: bool = False
    rainCloudYAxisLabel: str = ""

    # Priors & Additional options
    priorSpecificationMode: Literal["acrossParameters", "perTerm"] = "acrossParameters"
    cauchyPriorScaleFixedEffects: float = Field(default=0.5, gt=0.0)
    cauchyPriorScaleRandomEffects: float = Field(default=1.0, gt=0.0)
    cauchyPriorScaleCovariates: float = Field(default=0.354, gt=0.0)
    customPriorSpecification: list[CustomPriorItem] = Field(default_factory=list)

    modelPrior: Literal["uniform", "betaBinomial", "Wilson", "Castillo", "Bernoulli", "custom"] = "uniform"
    betaBinomialParameterA: float = Field(default=1.0, gt=0.0)
    betaBinomialParameterB: float = Field(default=1.0, gt=0.0)
    wilsonParameterLambda: float = Field(default=1.0, gt=0.0)
    castilloParameterU: float = Field(default=1.0, ge=1.0)
    bernoulliParameter: float = Field(default=0.5, gt=0.0, lt=1.0)

    integrationMethod: Literal["automatic", "laplace"] = "automatic"
    samplingMethodNumericAccuracy: Literal["auto", "manual"] = "auto"
    samplesNumericAccuracy: int = Field(default=10000, ge=100)
    samplingMethodMCMC: Literal["auto", "manual"] = "auto"
    samplesMCMC: int = Field(default=1000, ge=100)

    legacyResults: bool = False
    hideNuisanceParameters: bool = True
    enforcePrincipleOfMarginalityFixedEffects: bool = True
    enforcePrincipleOfMarginalityRandomSlopes: bool = False
    setSeed: bool = False
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)

        # RM factors
        if "repeatedMeasuresFactors" in out:
            raw_f = _unwrap_qml(out["repeatedMeasuresFactors"]) or []
            parsed_f: list[dict[str, Any]] = []
            for item in raw_f:
                if isinstance(item, dict):
                    name = str(item.get("name") or "")
                    lvls = [str(l) for l in (item.get("levels") or []) if str(l)]
                    if name:
                        parsed_f.append({"name": name, "levels": lvls})
            out["repeatedMeasuresFactors"] = parsed_f

        # RM cells (keep empty strings so we can detect unfilled cells)
        if "repeatedMeasuresCells" in out:
            raw_c = _unwrap_qml(out["repeatedMeasuresCells"])
            if raw_c is None:
                out["repeatedMeasuresCells"] = []
            elif isinstance(raw_c, list):
                out["repeatedMeasuresCells"] = [
                    str(_unwrap_qml(x) or "") for x in raw_c
                ]
            elif isinstance(raw_c, str):
                out["repeatedMeasuresCells"] = [raw_c]

        for list_key in ("betweenSubjectFactors", "covariates", "postHocTerms"):
            if list_key in out:
                out[list_key] = _coerce_str_list(out[list_key])

        for str_key in (
            "descriptivePlotHorizontalAxis",
            "descriptivePlotSeparateLines",
            "descriptivePlotSeparatePlot",
            "barPlotHorizontalAxis",
            "barPlotSeparatePlots",
            "rainCloudHorizontalAxis",
            "rainCloudSeparatePlots",
        ):
            if str_key in out:
                out[str_key] = _coerce_single_str(out[str_key])

        # modelTerms
        if "modelTerms" in out:
            raw_mt = _unwrap_qml(out["modelTerms"]) or []
            parsed_mt: list[dict[str, Any]] = []
            for item in raw_mt:
                if isinstance(item, dict):
                    comps = _coerce_components(item.get("components"))
                    if comps:
                        parsed_mt.append(
                            {
                                "components": comps,
                                "isNuisance": bool(item.get("isNuisance", False)),
                            }
                        )
                elif isinstance(item, (str, list)):
                    comps = _coerce_components(item)
                    if comps:
                        parsed_mt.append({"components": comps, "isNuisance": False})
            out["modelTerms"] = parsed_mt

        # singleModelTerms
        if "singleModelTerms" in out:
            raw_sm = _unwrap_qml(out["singleModelTerms"]) or []
            parsed_sm: list[list[str]] = []
            for item in raw_sm:
                if isinstance(item, dict):
                    comps = _coerce_components(item.get("components"))
                else:
                    comps = _coerce_components(item)
                if comps:
                    parsed_sm.append(comps)
            out["singleModelTerms"] = parsed_sm

        # customPriorSpecification
        if "customPriorSpecification" in out:
            raw_cp = _unwrap_qml(out["customPriorSpecification"]) or []
            parsed_cp: list[dict[str, Any]] = []
            for item in raw_cp:
                if isinstance(item, dict):
                    comps = _coerce_components(item.get("components"))
                    if comps:
                        parsed_cp.append(
                            {
                                "components": comps,
                                "inclusionProbability": float(item.get("inclusionProbability", 0.5)),
                                "scaleFixedEffects": float(item.get("scaleFixedEffects", 0.5)),
                            }
                        )
            out["customPriorSpecification"] = parsed_cp

        # Normalize modelPrior casing
        if isinstance(out.get("modelPrior"), str):
            mp_map = {
                "uniform": "uniform",
                "betabinomial": "betaBinomial",
                "beta-binomial": "betaBinomial",
                "beta_binomial": "betaBinomial",
                "wilson": "Wilson",
                "castillo": "Castillo",
                "bernoulli": "Bernoulli",
                "custom": "custom",
            }
            low = out["modelPrior"].lower()
            if low in mp_map:
                out["modelPrior"] = mp_map[low]

        # Normalize CI levels
        for ci_key in ("credibleInterval", "descriptivePlotCiLevel", "barPlotCiInterval"):
            if ci_key in out:
                out[ci_key] = _normalize_ci_level(out[ci_key])

        return out


class AnovaModelRow(BaseModel):
    label: str
    terms: list[list[str]]
    prior_prob: float
    post_prob: float
    bf_m: float
    log_bf10: float
    bf10: float
    rel_error: float
    is_null: bool = False


class AnovaEffectRow(BaseModel):
    effect: str
    p_incl: float
    p_excl: float
    p_incl_data: float
    p_excl_data: float
    bf_incl: float


class AnovaFitResult(BaseModel):
    models: list[AnovaModelRow]
    effects_all: list[AnovaEffectRow]
    effects_matched: list[AnovaEffectRow]
    nuisance_user: list[str]
    nuisance_random_slopes: list[str]
    n_subjects: int
    n_obs: int


class PosteriorParamSummary(BaseModel):
    name: str
    mean: float
    sd: float
    median: float
    ci_lower: float
    ci_upper: float
    components: list[tuple[float, float, float]] = Field(default_factory=list)


class PosteriorFitResult(BaseModel):
    summaries: list[PosteriorParamSummary]
    r_squared_mean: float
    r_squared_sd: float
    r_squared_ci_lower: float
    r_squared_ci_upper: float
    n_samples: int
    r2_components: list[tuple[float, float, float]] = Field(default_factory=list)
    sig2_mean: float = 1.0
    omitted_mass: float = 0.0


class PostHocRow(BaseModel):
    level_1: str
    level_2: str
    prior_odds: float
    post_odds: float
    log_bf10_uncorrected: float
    bf10_uncorrected: float
    rel_error: float


def _term_key(comps: list[str]) -> str:
    return ":".join(comps)


def _format_term_display(term_str: str) -> str:
    return term_str.replace(":", INTERACTION_SEP)


def _default_model_terms(
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
) -> list[ModelTermSpec]:
    """Generate JASP's default full factorial model terms when `modelTerms` is omitted."""
    cat_factors = [f.name for f in rm_factors] + list(between_factors)
    terms: list[ModelTermSpec] = []
    for k in range(1, len(cat_factors) + 1):
        for comb in itertools.combinations(cat_factors, k):
            terms.append(ModelTermSpec(components=list(comb), isNuisance=False))
    for cov in covariates:
        terms.append(ModelTermSpec(components=[cov], isNuisance=False))
    return terms


def _compute_random_slope_terms(rm_factor_names: list[str]) -> list[list[str]]:
    """All proper non-empty subsets of RM factors interacted with `subject` (JASP >= 0.17)."""
    if len(rm_factor_names) < 2:
        return []
    slopes: list[list[str]] = []
    for k in range(1, len(rm_factor_names)):
        for comb in itertools.combinations(rm_factor_names, k):
            slopes.append([*comb, SUBJECT_COL])
    return slopes


_safe_exp = jbayes.safe_exp
_logsumexp = jbayes.logsumexp


def _prepare_wide_dataframe(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    *,
    include_row_id: bool = False,
) -> tuple[pl.DataFrame, int]:
    """Validate and clean wide RM dataset in pure Polars (zero melting, zero Python loops)."""
    expected_cells = 1
    for f in rm_factors:
        if len(f.levels) < 2:
            raise ValueError(f"Repeated measures factor '{f.name}' must have at least 2 levels.")
        expected_cells *= len(f.levels)
    if len(rm_cells) != expected_cells:
        raise ValueError(
            f"Expected {expected_cells} repeated measures cells, got {len(rm_cells)}."
        )

    all_cols = [*rm_cells, *between_factors, *covariates]
    if len(set(all_cols)) != len(all_cols):
        raise ValueError("Duplicate variables cannot be assigned to multiple roles or cells.")

    raw_df = sub.to_polars()
    if include_row_id:
        base_ids = sub.base_row_ids()
        if base_ids is not None and len(base_ids) == raw_df.height:
            df = raw_df.with_columns(pl.Series("_row_id", base_ids))
        else:
            df = raw_df.with_row_index("_row_id")
        select_cols = ["_row_id", *all_cols]
    else:
        df = raw_df
        select_cols = list(all_cols)

    num_cols = [*rm_cells, *covariates]
    # Check for infinite values in numeric columns (matches JASP's badData infinity check)
    if num_cols:
        inf_flags = df.select(
            [pl.col(c).cast(pl.Float64).is_infinite().any().alias(c) for c in num_cols]
        ).row(0)
        for c, has_inf in zip(num_cols, inf_flags):
            if bool(has_inf):
                raise ValueError(f"Variable '{c}' contains infinite values.")

    # Listwise deletion across all active columns (matching .BANOVAreadRManovaData)
    df = df.select(select_cols).drop_nulls()
    if num_cols:
        df = df.filter(
            pl.all_horizontal([pl.col(c).cast(pl.Float64).is_finite() for c in num_cols])
        )

    n_subjects = df.height
    if n_subjects < 2:
        raise ValueError(
            f"At least 2 complete subjects are required (found {n_subjects} after removing missing values)."
        )

    for bf in between_factors:
        n_lvls = df.get_column(bf).cast(pl.String).n_unique()
        if n_lvls < 2:
            raise jasp.OptionValidationError(
                f"Between-subject factor '{bf}' must have at least 2 observed levels (found {n_lvls}).",
                option="betweenSubjectFactors",
                variable=bf,
                code="min_levels",
            )

    # Zero-variance check across all RM cells in O(1) extra memory (min == max iff std == 0)
    c_count = len(rm_cells)
    mm_row = df.select(
        [
            *(pl.col(c).cast(pl.Float64).min().alias(f"__min_{i}") for i, c in enumerate(rm_cells)),
            *(pl.col(c).cast(pl.Float64).max().alias(f"__max_{i}") for i, c in enumerate(rm_cells)),
        ]
    ).row(0)
    if min(mm_row[:c_count]) == max(mm_row[c_count:]):
        raise ValueError("Dependent variable has zero variance across all repeated measures cells.")

    return df, n_subjects


def _wide_arrays_from_df(
    wide_df: pl.DataFrame,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
) -> tuple[
    list[np.ndarray],
    list[tuple[str, int]],
    list[tuple[str, int, np.ndarray]],
    list[tuple[str, np.ndarray]],
    dict[str, list[str]],
]:
    """Extract zero-copy contiguous NumPy views + level name mapping from a clean wide Polars DataFrame."""
    cell_arrays = [
        np.ascontiguousarray(wide_df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for c in rm_cells
    ]
    rm_factor_dims = [(f.name, len(f.levels)) for f in rm_factors]
    factor_levels: dict[str, list[str]] = {f.name: list(f.levels) for f in rm_factors}

    bs_specs: list[tuple[str, int, np.ndarray]] = []
    for bf in between_factors:
        col = wide_df.get_column(bf)
        levels = jasp.factor_levels(col)
        s = col.cast(pl.String)
        factor_levels[bf] = levels
        codes = np.ascontiguousarray(
            s.cast(pl.Enum(levels)).to_physical().cast(pl.UInt32).to_numpy(),
            dtype=np.uint32,
        )
        bs_specs.append((bf, len(levels), codes))

    cov_specs: list[tuple[str, np.ndarray]] = [
        (
            cv,
            np.ascontiguousarray(
                wide_df.get_column(cv).cast(pl.Float64).to_numpy(), dtype=np.float64
            ),
        )
        for cv in covariates
    ]
    return cell_arrays, rm_factor_dims, bs_specs, cov_specs, factor_levels


def _prepare_long_dataframe(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
) -> tuple[pl.DataFrame, int]:
    """Validate wide RM dataset and reshape into clean long Polars DataFrame (lazy diagnostic/Gibbs path)."""
    df, n_subjects = _prepare_wide_dataframe(
        sub, rm_factors, rm_cells, between_factors, covariates, include_row_id=True
    )

    # Reshape wide -> long in JASP's cell order (itertools.product: first RM factor varies slowest)
    combos = list(itertools.product(*[f.levels for f in rm_factors]))
    subj_ids = [f"s{i}" for i in range(n_subjects)]
    row_ids = df.get_column("_row_id").to_list()

    between_vals = {
        bf: [str(v) for v in df.get_column(bf).to_list()] for bf in between_factors
    }
    cov_vals = {
        cv: [float(v) for v in df.get_column(cv).cast(pl.Float64).to_list()]
        for cv in covariates
    }

    y_long: list[float] = []
    subj_long: list[str] = []
    rid_long: list[int] = []
    rm_long: dict[str, list[str]] = {f.name: [] for f in rm_factors}
    bs_long: dict[str, list[str]] = {bf: [] for bf in between_factors}
    cov_long: dict[str, list[float]] = {cv: [] for cv in covariates}

    for cell_col, lvl_tuple in zip(rm_cells, combos):
        vals = df.get_column(cell_col).cast(pl.Float64).to_list()
        y_long.extend(vals)
        subj_long.extend(subj_ids)
        rid_long.extend(row_ids)
        for f, lvl in zip(rm_factors, lvl_tuple):
            rm_long[f.name].extend([lvl] * n_subjects)
        for bf in between_factors:
            bs_long[bf].extend(between_vals[bf])
        for cv in covariates:
            cov_long[cv].extend(cov_vals[cv])

    cols: dict[str, Any] = {
        "_row_id": rid_long,
        SUBJECT_COL: subj_long,
        "y": y_long,
    }
    for f in rm_factors:
        cols[f.name] = rm_long[f.name]
    for bf in between_factors:
        cols[bf] = bs_long[bf]
    for cv in covariates:
        cols[cv] = cov_long[cv]

    return pl.DataFrame(cols), n_subjects


def _parse_model_label_terms(
    label: str,
    all_terms: list[list[str]],
    nuisance_terms: list[list[str]],
) -> tuple[list[list[str]], bool]:
    """Reconstruct exact term list for a model label returned by `jaspbayes_rs.anova_bf`."""
    if label.startswith("Null model"):
        return list(nuisance_terms), True
    # Model labels from jaspbayes_rs join non-nuisance terms with " + " and interactions with ":"
    parts = [p.strip() for p in label.split("+") if p.strip()]
    term_by_fset = {frozenset(t): t for t in all_terms}
    found: list[list[str]] = list(nuisance_terms)
    seen = {frozenset(t) for t in found}
    for p in parts:
        raw_t = [x.strip() for x in p.split(":") if x.strip()]
        t = term_by_fset.get(frozenset(raw_t), raw_t)
        k = frozenset(t)
        if k not in seen:
            seen.add(k)
            found.append(t)
    return found, False


def _recompute_posteriors_and_effects(
    models: list[AnovaModelRow],
    tested_terms: list[list[str]],
    nuisance_keys: set[str],
    custom_prior_probs: list[float] | None = None,
) -> tuple[list[AnovaModelRow], list[AnovaEffectRow], list[AnovaEffectRow]]:
    """Compute exact P(M), P(M|data), BF_M, and inclusion BFs in log-space (zero cancellation/underflow)."""
    m_count = len(models)
    if custom_prior_probs is not None:
        raw_p = [max(float(p), 0.0) for p in custom_prior_probs]
        total_p = sum(raw_p)
        priors = [p / total_p for p in raw_p] if total_p > 0.0 else [1.0 / m_count] * m_count
    else:
        priors = [float(m.prior_prob) for m in models]

    raw_log_priors = [math.log(p) if p > 0.0 else -math.inf for p in priors]
    lse_pr = _logsumexp(raw_log_priors)
    log_priors = (
        [lp - lse_pr for lp in raw_log_priors]
        if math.isfinite(lse_pr)
        else [-math.log(m_count)] * m_count
    )

    log_bfs = [float(m.log_bf10) for m in models]
    log_unnorm = [
        lp + lb if (math.isfinite(lp) and math.isfinite(lb)) else -math.inf
        for lp, lb in zip(log_priors, log_bfs)
    ]
    lse_po = _logsumexp(log_unnorm)
    if math.isfinite(lse_po):
        log_posts = [lu - lse_po for lu in log_unnorm]
    else:
        log_posts = [float("nan")] * m_count

    updated: list[AnovaModelRow] = []
    for i, m in enumerate(models):
        pr = _safe_exp(log_priors[i])
        po = _safe_exp(log_posts[i])
        if math.isfinite(log_posts[i]) and 0.0 < pr < 1.0:
            log_po_other = _logsumexp([log_posts[j] for j in range(m_count) if j != i])
            log_pr_other = _logsumexp([log_priors[j] for j in range(m_count) if j != i])
            if math.isfinite(log_pr_other):
                if math.isfinite(log_po_other):
                    bf_m = _safe_exp((log_posts[i] - log_po_other) - (log_priors[i] - log_pr_other))
                else:
                    bf_m = float("inf")
            else:
                bf_m = float("nan")
        elif log_posts[i] == -math.inf and 0.0 < pr < 1.0 and math.isfinite(lse_po):
            bf_m = 0.0
        else:
            bf_m = float("nan")
        updated.append(
            m.model_copy(
                update={
                    "prior_prob": pr,
                    "post_prob": po,
                    "bf_m": bf_m,
                }
            )
        )

    # Compute inclusion effects (all models and matched models) in exact log-space
    model_term_sets = [
        frozenset(_term_key(t) for t in m.terms if _term_key(t) not in nuisance_keys)
        for m in updated
    ]

    def _effect_row_from_indices(tk: str, inc_idx: list[int], exc_idx: list[int]) -> AnovaEffectRow:
        log_p_in = _logsumexp([log_priors[idx] for idx in inc_idx])
        log_p_ex = _logsumexp([log_priors[idx] for idx in exc_idx])
        log_po_in = _logsumexp([log_posts[idx] for idx in inc_idx])
        log_po_ex = _logsumexp([log_posts[idx] for idx in exc_idx])

        p_in = _safe_exp(log_p_in) if inc_idx else 0.0
        p_ex = _safe_exp(log_p_ex) if exc_idx else 0.0
        po_in = _safe_exp(log_po_in) if inc_idx else 0.0
        po_ex = _safe_exp(log_po_ex) if exc_idx else 0.0

        if inc_idx and exc_idx and math.isfinite(log_p_in) and math.isfinite(log_p_ex):
            if math.isfinite(log_po_in) and math.isfinite(log_po_ex):
                bf_in = _safe_exp((log_po_in - log_po_ex) - (log_p_in - log_p_ex))
            elif math.isfinite(log_po_in):
                bf_in = float("inf")
            elif math.isfinite(log_po_ex):
                bf_in = 0.0
            else:
                bf_in = float("nan")
        else:
            bf_in = float("nan")

        return AnovaEffectRow(
            effect=tk,
            p_incl=p_in,
            p_excl=p_ex,
            p_incl_data=po_in,
            p_excl_data=po_ex,
            bf_incl=bf_in,
        )

    effects_all: list[AnovaEffectRow] = []
    effects_matched: list[AnovaEffectRow] = []

    for term in tested_terms:
        tk = _term_key(term)
        tset = set(term)

        # All models
        all_inc = [idx for idx, ts in enumerate(model_term_sets) if tk in ts]
        all_exc = [idx for idx, ts in enumerate(model_term_sets) if tk not in ts]
        effects_all.append(_effect_row_from_indices(tk, all_inc, all_exc))

        # Matched models (Sebastiaan Mathôt):
        # Include models that contain `tk` and NO higher-order interaction strictly containing `term`.
        # Exclude models that do NOT contain `tk`, do NOT contain any higher-order interaction of `term`,
        # AND contain all lower-order sub-terms of `term` (i.e. removing `tk` from an included model).
        higher_keys = {
            _term_key(other)
            for other in tested_terms
            if len(other) > len(term) and tset.issubset(set(other))
        }
        inc_indices = [
            idx
            for idx, ts in enumerate(model_term_sets)
            if tk in ts and ts.isdisjoint(higher_keys)
        ]
        matched_stripped = {model_term_sets[idx] - {tk} for idx in inc_indices}
        exc_indices = [
            idx for idx, ts in enumerate(model_term_sets) if ts in matched_stripped
        ]
        effects_matched.append(_effect_row_from_indices(tk, inc_indices, exc_indices))

    return updated, effects_all, effects_matched


def _enumerate_model_space_with_marginality(
    tested_terms: list[list[str]],
    nuisance_user: list[list[str]],
    enforce_fixed_marginality: bool,
) -> list[list[list[str]]]:
    """Enumerate all valid subsets of `tested_terms` (respecting fixed marginality if requested)."""
    nuisance_sets = [set(t) for t in nuisance_user]
    k = len(tested_terms)
    subsets: list[list[list[str]]] = []
    for mask in range(1 << k):
        chosen = [tested_terms[i] for i in range(k) if (mask & (1 << i))]
        if enforce_fixed_marginality:
            present = [set(t) for t in chosen] + nuisance_sets
            valid = True
            for t in chosen:
                if len(t) <= 1:
                    continue
                # Every proper non-empty subset that appears in tested_terms must be present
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


@jasp.step(cache="always")
def fit_bayesian_rm_anova(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    model_terms: list[ModelTermSpec],
    rscale_fixed: float,
    rscale_random: float,
    rscale_cont: float,
    rscale_effects: dict[str, float] | None,
    integration_method: str,
    iterations: int,
    legacy_results: bool,
    enforce_fixed_marginality: bool,
    enforce_random_slopes_marginality: bool,
    seed: int,
) -> AnovaFitResult:
    """Compute Bayesian Repeated Measures ANOVA BFs via zero-copy streaming `jaspbayes_rs` (`cache="always"`).

    Model-prior probability normalization is applied outside this step so changing
    `modelPrior` or prior hyperparameters hits 100% cache on the Bayes factor evaluation.
    """
    jb = _import_jaspbayes()
    wide_df, n_subjects = _prepare_wide_dataframe(
        sub, rm_factors, rm_cells, between_factors, covariates
    )
    n_obs = n_subjects * len(rm_cells)

    rm_names = [f.name for f in rm_factors]
    terms_effective = model_terms or _default_model_terms(rm_factors, between_factors, covariates)

    tested_terms = [t.components for t in terms_effective if not t.isNuisance]
    nuisance_user = [t.components for t in terms_effective if t.isNuisance]
    if not tested_terms:
        raise ValueError("Bayes factor is undefined -- all effects are specified as nuisance.")

    # Random slopes for all proper subsets of RM factors (JASP >= 0.17)
    random_slopes = [] if legacy_results else _compute_random_slope_terms(rm_names)

    # Zero-copy contiguous NumPy views directly over the cleaned wide Polars columns
    cell_arrays, rm_factor_dims, bs_specs, cov_specs, _ = _wide_arrays_from_df(
        wide_df, rm_factors, rm_cells, between_factors, covariates
    )
    # Rescale extreme-scale cells (>1e50 or <1e-50) and covariates before calling jaspbayes_rs
    # (Bayes factors are strictly location-and-scale invariant; no-op on normal scales).
    if cell_arrays:
        stacked = np.concatenate(cell_arrays)
        c_mu = float(np.mean(stacked))
        c_sc = float(np.max(np.abs(stacked - c_mu))) if stacked.size else 0.0
        if math.isfinite(c_sc) and (c_sc > 1e50 or (0.0 < c_sc < 1e-50)):
            cell_arrays = [np.ascontiguousarray((a - c_mu) / c_sc, dtype=np.float64) for a in cell_arrays]
    if cov_specs:
        scaled_covs = []
        for cname, carr in cov_specs:
            v_mu = float(np.mean(carr))
            v_sc = float(np.max(np.abs(carr - v_mu))) if carr.size else 0.0
            if math.isfinite(v_sc) and (v_sc > 1e50 or (0.0 < v_sc < 1e-50)):
                scaled_covs.append((cname, np.ascontiguousarray((carr - v_mu) / v_sc, dtype=np.float64)))
            else:
                scaled_covs.append((cname, carr))
        cov_specs = scaled_covs

    # Guard against accidentally dragging a high-cardinality ID column into Between-Subject Factors.
    max_bs_levels = max((int(n_lvls) for _, n_lvls, _ in bs_specs), default=0)
    jasp.check_limit(
        "between-subject factor levels",
        max_bs_levels,
        50,
        step_id="rm_factor_levels",
        title="Between-Subject Factors",
    )

    # Guard combinatorial model-space explosion before evaluating all subsets in Rust.
    if not enforce_fixed_marginality and len(tested_terms) >= 7:
        n_candidate_models = 1 << len(tested_terms)
    else:
        n_candidate_models = len(
            _enumerate_model_space_with_marginality(
                tested_terms, nuisance_user, enforce_fixed_marginality
            )
        )
    jasp.check_limit(
        "models",
        n_candidate_models,
        100,
        step_id="rm_model_space",
        title="Model Comparison",
    )

    eff_rscale_fixed = rscale_fixed
    eff_rscale_random = rscale_random
    eff_rscale_cont = rscale_cont
    rs_method = "laplace" if integration_method == "laplace" else "auto"

    # Fast path: single parallel Rust call `jaspbayes_rs.anova_bf_wide` (1-way RM or legacyResults=True).
    # Whenever random slopes are present (2+ RM factors with legacyResults=False), enumerate
    # fixed-effect models WITHOUT random slopes first (otherwise marginality on `A:subject`
    # would force fixed effect `A` into every model, collapsing the model space!), then attach
    # random slopes to each model and evaluate ALL models in one parallel `eval_models_wide` call.
    use_per_model_slopes = bool(random_slopes)

    if not use_per_model_slopes:
        all_nuisance: list[list[str]] = [[SUBJECT_COL], *nuisance_user, *random_slopes]
        all_terms: list[list[str]] = [*all_nuisance, *tested_terms]
        nuisance_flags = [True] * len(all_nuisance) + [False] * len(tested_terms)

        raw = jb.anova_bf_wide(
            cells=cell_arrays,
            rm_factors=rm_factor_dims,
            between_factors=bs_specs,
            covariates=cov_specs,
            subject_col=SUBJECT_COL,
            terms=all_terms,
            nuisance_flags=nuisance_flags,
            rscale_fixed=eff_rscale_fixed,
            rscale_random=eff_rscale_random,
            rscale_cont=eff_rscale_cont,
            rscale_effects=rscale_effects,
            model_prior="uniform",
            prior_alpha=1.0,
            prior_beta=1.0,
            prior_p=0.5,
            enforce_marginality=enforce_fixed_marginality,
            method=rs_method,
            iterations=iterations,
            seed=seed,
        )

        models: list[AnovaModelRow] = []
        for m in raw["models"]:
            m_terms, is_null = _parse_model_label_terms(m["label"], all_terms, all_nuisance)
            models.append(
                AnovaModelRow(
                    label=str(m["label"]),
                    terms=m_terms,
                    prior_prob=float(m["prior_prob"]),
                    post_prob=float(m["post_prob"]),
                    bf_m=float(m["bf_m"]),
                    log_bf10=float(m["log_bf10"]),
                    bf10=float(m["bf10"]),
                    rel_error=float(m["rel_error"]),
                    is_null=is_null,
                )
            )

        eff_all = [
            AnovaEffectRow(
                effect=str(e["effect"]),
                p_incl=float(e["p_incl"]),
                p_excl=float(e["p_excl"]),
                p_incl_data=float(e["p_incl_data"]),
                p_excl_data=float(e["p_excl_data"]),
                bf_incl=float(e["bf_incl"]),
            )
            for e in raw["effects_all_models"]
        ]
        eff_matched = [
            AnovaEffectRow(
                effect=str(e["effect"]),
                p_incl=float(e["p_incl"]),
                p_excl=float(e["p_excl"]),
                p_incl_data=float(e["p_incl_data"]),
                p_excl_data=float(e["p_excl_data"]),
                bf_incl=float(e["bf_incl"]),
            )
            for e in raw["effects_matched_models"]
        ]

        return AnovaFitResult(
            models=models,
            effects_all=eff_all,
            effects_matched=eff_matched,
            nuisance_user=[SUBJECT_COL, *(_term_key(t) for t in nuisance_user)],
            nuisance_random_slopes=[_term_key(t) for t in random_slopes],
            n_subjects=n_subjects,
            n_obs=n_obs,
        )

    # Multi-RM-factor path (2+ RM factors with random slopes):
    # Single streaming scan + parallel Rust evaluation across all candidate models!
    base_nuisance = [[SUBJECT_COL], *nuisance_user]
    subsets = _enumerate_model_space_with_marginality(
        tested_terms, nuisance_user, enforce_fixed_marginality
    )
    slope_pairs = [(s[:-1], s) for s in random_slopes]

    unique_terms: list[list[str]] = []
    term_to_idx: dict[str, int] = {}
    model_term_lists: list[list[list[str]]] = []
    model_term_indices: list[list[int]] = []

    for chosen in subsets:
        present_keys = {_term_key(t) for t in [*base_nuisance, *chosen]}
        if enforce_random_slopes_marginality:
            active_slopes = [
                full_slope
                for base_rm, full_slope in slope_pairs
                if _term_key(base_rm) in present_keys
            ]
        else:
            active_slopes = list(random_slopes)
        m_terms = [*base_nuisance, *active_slopes, *chosen]
        model_term_lists.append(m_terms)
        idxs: list[int] = []
        seen_in_model: set[int] = set()
        for t in m_terms:
            tk = _term_key(t)
            ti = term_to_idx.get(tk)
            if ti is None:
                ti = len(unique_terms)
                term_to_idx[tk] = ti
                unique_terms.append(t)
            if ti not in seen_in_model:
                seen_in_model.add(ti)
                idxs.append(ti)
        model_term_indices.append(idxs)

    eval_results = jb.eval_models_wide(
        cells=cell_arrays,
        rm_factors=rm_factor_dims,
        between_factors=bs_specs,
        covariates=cov_specs,
        subject_col=SUBJECT_COL,
        all_terms=unique_terms,
        model_term_indices=model_term_indices,
        rscale_fixed=eff_rscale_fixed,
        rscale_random=eff_rscale_random,
        rscale_cont=eff_rscale_cont,
        rscale_effects=rscale_effects,
        method=rs_method,
        iterations=iterations,
        seed=seed,
    )

    null_idx = next((i for i, c in enumerate(subsets) if len(c) == 0), 0)
    null_log_bf = float(eval_results[null_idx]["log_bf10"])
    null_err = float(eval_results[null_idx]["rel_error"])

    raw_models: list[AnovaModelRow] = []
    for chosen, m_terms, res in zip(subsets, model_term_lists, eval_results):
        lbf = float(res["log_bf10"])
        rel_lbf = lbf - null_log_bf
        is_null = len(chosen) == 0
        lbl = (
            "Null model (incl. " + ", ".join(_term_key(t) for t in base_nuisance) + ")"
            if is_null
            else " + ".join(_term_key(t) for t in chosen)
        )
        m_err = float(res["rel_error"])
        raw_models.append(
            AnovaModelRow(
                label=lbl,
                terms=m_terms,
                prior_prob=1.0 / len(subsets),
                post_prob=0.0,
                bf_m=0.0,
                log_bf10=rel_lbf,
                bf10=_safe_exp(rel_lbf),
                rel_error=0.0 if is_null else math.hypot(m_err, null_err),
                is_null=is_null,
            )
        )

    return AnovaFitResult(
        models=raw_models,
        effects_all=[],
        effects_matched=[],
        nuisance_user=[SUBJECT_COL, *(_term_key(t) for t in nuisance_user)],
        nuisance_random_slopes=[_term_key(t) for t in random_slopes],
        n_subjects=n_subjects,
        n_obs=n_obs,
    )


def _apply_rm_model_priors(
    raw_fit: AnovaFitResult,
    rm_factors: list[RMFactorSpec],
    between_factors: list[str],
    covariates: list[str],
    model_terms: list[ModelTermSpec],
    model_prior: str,
    beta_a: float,
    beta_b: float,
    wilson_lambda: float,
    castillo_u: float,
    bernoulli_p: float,
    custom_priors: list[CustomPriorItem],
    enforce_fixed_marginality: bool,
) -> AnovaFitResult:
    """Apply model-prior weights and recompute P(M|data), BF_M, and inclusion BFs outside CAS."""
    terms_effective = model_terms or _default_model_terms(rm_factors, between_factors, covariates)
    tested_terms = [t.components for t in terms_effective if not t.isNuisance]
    p_tested = len(tested_terms)
    rs_alpha = beta_a
    rs_beta = beta_b
    if model_prior == "Wilson":
        rs_alpha = 1.0
        rs_beta = max(wilson_lambda * p_tested, 1e-6)
    elif model_prior == "Castillo":
        rs_alpha = 1.0
        rs_beta = max(float(p_tested) ** castillo_u, 1e-6)
    nuis_keys = set(raw_fit.nuisance_user) | set(raw_fit.nuisance_random_slopes)
    prior_weights = _compute_model_prior_weights(
        raw_fit.models,
        tested_terms,
        nuis_keys,
        model_prior,
        rs_alpha,
        rs_beta,
        bernoulli_p,
        custom_priors,
        enforce_marginality=enforce_fixed_marginality,
    )
    models, eff_all, eff_matched = _recompute_posteriors_and_effects(
        raw_fit.models, tested_terms, nuis_keys, custom_prior_probs=prior_weights
    )
    return raw_fit.model_copy(
        update={
            "models": models,
            "effects_all": eff_all,
            "effects_matched": eff_matched,
        }
    )


def _narrow_rm_view_if_complete(
    data: jasp.Dataset,
    sub_all: jasp.DatasetView,
    rm_cells: list[str],
    all_bs: list[str],
    all_covs: list[str],
    keep_bs: list[str],
    keep_covs: list[str],
) -> tuple[jasp.DatasetView, list[str], list[str]]:
    """Narrow `DatasetView` to needed columns when dropped BS/covariate columns have no missing/infinite values."""
    keep_set = set(keep_bs) | set(keep_covs)
    dropped_bs = [c for c in all_bs if c not in keep_set]
    dropped_covs = [c for c in all_covs if c not in keep_set]
    if not dropped_bs and not dropped_covs:
        return sub_all, all_bs, all_covs
    try:
        drop_df = data.select([*dropped_bs, *dropped_covs]).to_polars()
        checks: list[pl.Expr] = [pl.col(c).is_null().any().alias(f"__n_{i}") for i, c in enumerate([*dropped_bs, *dropped_covs])]
        checks.extend(pl.col(c).cast(pl.Float64).is_infinite().any().alias(f"__inf_{i}") for i, c in enumerate(dropped_covs))
        checks.extend(pl.col(c).cast(pl.Float64).is_nan().any().alias(f"__nan_{i}") for i, c in enumerate(dropped_covs))
        if not any(bool(x) for x in drop_df.select(checks).row(0)):
            return data.select([*rm_cells, *keep_bs, *keep_covs]), keep_bs, keep_covs
    except Exception:
        pass
    return sub_all, all_bs, all_covs


def _compute_model_prior_weights(
    models: list[AnovaModelRow],
    tested_terms: list[list[str]],
    nuis_keys: set[str],
    model_prior: str,
    alpha: float,
    beta: float,
    bernoulli_p: float,
    custom_priors: list[CustomPriorItem],
    enforce_marginality: bool = True,
) -> list[float]:
    incl_map = {
        frozenset(item.components): item.inclusionProbability for item in custom_priors
    }
    return jbayes.compute_model_prior_weights(
        [{frozenset(t) for t in m.terms if _term_key(t) not in nuis_keys} for m in models],
        [(frozenset(tt), frozenset(tt)) for tt in tested_terms],
        model_prior=model_prior if model_prior not in ("Wilson", "Castillo") else "betaBinomial",
        alpha=alpha,
        beta=beta,
        bernoulli_p=bernoulli_p,
        custom_incl_probs=incl_map,
        enforce_marginality=enforce_marginality,
        normalize=(model_prior == "custom"),
    )


def _is_subject_param(name: str) -> bool:
    if name == "sig2":
        return True
    parts = name.split(":")
    for p in parts:
        if p == SUBJECT_COL or p.startswith(f"{SUBJECT_COL}-"):
            return True
    return False


def _split_param_name(name: str) -> tuple[str, str]:
    """Split `jaspbayes_rs` parameter names into JASP's `(Variable, Level)` table columns."""
    if name == "mu":
        return ("Intercept", "")
    if ":" in name:
        fac_segs: list[tuple[str, str]] = []
        cov_segs: list[tuple[str, str]] = []
        for seg in name.split(":"):
            if "-" in seg:
                v, lv = seg.split("-", 1)
                fac_segs.append((jg.decode_label(v), lv))
            else:
                dec = jg.decode_label(seg)
                cov_segs.append((dec, dec))
        ordered = fac_segs + cov_segs
        var_parts = [v for v, _ in ordered]
        lvl_parts = [lv for _, lv in ordered]
        return (INTERACTION_SEP.join(var_parts), " & ".join(lvl_parts))
    if "-" in name:
        v, lv = name.split("-", 1)
        return (jg.decode_label(v), lv)
    return (jg.decode_label(name), "")


@jasp.step(cache="always")
def sample_single_model_posterior(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    terms: list[list[str]],
    rscale_fixed: float,
    rscale_random: float,
    rscale_cont: float,
    rscale_effects: dict[str, float] | None,
    iterations: int,
    ci_level: float,
    seed: int,
) -> PosteriorFitResult:
    """Exact O(1)-in-N collapsed posterior sampling for a single JZS RM-ANOVA model via `jaspbayes_rs`."""
    jb = _import_jaspbayes()
    wide_df, _ = _prepare_wide_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    cell_arrays, rm_factor_dims, bs_specs, cov_specs, factor_levels = _wide_arrays_from_df(
        wide_df, rm_factors, rm_cells, between_factors, covariates
    )

    post = jb.sample_posterior_wide(
        cells=cell_arrays,
        rm_factors=rm_factor_dims,
        between_factors=bs_specs,
        covariates=cov_specs,
        subject_col=SUBJECT_COL,
        terms=terms,
        factor_levels=factor_levels,
        rscale_fixed=rscale_fixed,
        rscale_random=rscale_random,
        rscale_cont=rscale_cont,
        rscale_effects=rscale_effects,
        iterations=iterations,
        n_chains=4,
        ci_level=ci_level,
        seed=seed,
    )
    r2_lo = float(post["r_squared_ci_lower"])
    r2_hi = float(post["r_squared_ci_upper"])
    if "r_squared_sd" in post and math.isfinite(float(post["r_squared_sd"])):
        r2_sd = max(float(post["r_squared_sd"]), 0.0)
    else:
        z_crit = float(stats.norm.ppf(1.0 - (1.0 - ci_level) / 2.0))
        r2_sd = max((r2_hi - r2_lo) / (2.0 * z_crit), 0.0) if z_crit > 0 else 0.0
    sig2_mean = 1.0
    for s in post["summaries"]:
        if str(s["name"]) == "sig2":
            sig2_mean = max(float(s["mean"]), 1e-12)
            break

    summaries = [
        PosteriorParamSummary(
            name=str(s["name"]),
            mean=float(s["mean"]),
            sd=float(s["sd"]),
            median=float(s["median"]),
            ci_lower=float(s["ci_lower"]),
            ci_upper=float(s["ci_upper"]),
        )
        for s in post["summaries"]
        if not _is_subject_param(str(s["name"]))
    ]
    return PosteriorFitResult(
        summaries=summaries,
        r_squared_mean=float(post["r_squared_mean"]),
        r_squared_sd=r2_sd,
        r_squared_ci_lower=r2_lo,
        r_squared_ci_upper=r2_hi,
        n_samples=int(post["n_samples"]),
        sig2_mean=sig2_mean,
    )


@jasp.step(cache="always")
def sample_model_averaged_posterior(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    fit: AnovaFitResult,
    rscale_fixed: float,
    rscale_random: float,
    rscale_cont: float,
    rscale_effects: dict[str, float] | None,
    iterations: int,
    ci_level: float,
    seed: int,
) -> PosteriorFitResult:
    """Compute Bayesian Model Averaged posterior summaries across models weighted by P(M|data) in O(1) RAM/time."""
    jb = _import_jaspbayes()
    wide_df, _ = _prepare_wide_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    cell_arrays, rm_factor_dims, bs_specs, cov_specs, factor_levels = _wide_arrays_from_df(
        wide_df, rm_factors, rm_cells, between_factors, covariates
    )

    # Select models by cumulative posterior mass (no arbitrary 20-model cap)
    active_models, weights, omitted_mass = select_bma_models(
        fit.models,
        get_prob=lambda m: m.post_prob,
        get_terms=lambda m: [_term_key(t) for t in m.terms],
        target_mass=0.999,
        min_prob=1e-5,
        max_models=512,
    )

    # Deduplicate all terms across active models so Rust scans the wide columns ONCE
    # and samples all active BMA models in parallel!
    unique_terms: list[list[str]] = []
    term_to_idx: dict[str, int] = {}
    model_specs: list[tuple[list[int], int, int, int]] = []
    for idx, m in enumerate(active_models):
        idxs: list[int] = []
        seen_in_model: set[int] = set()
        for t in m.terms:
            tk = _term_key(t)
            ti = term_to_idx.get(tk)
            if ti is None:
                ti = len(unique_terms)
                term_to_idx[tk] = ti
                unique_terms.append(t)
            if ti not in seen_in_model:
                seen_in_model.add(ti)
                idxs.append(ti)
        m_iters = max(400, min(iterations, int(round(iterations * float(weights[idx]) * 4.0))))
        model_specs.append((idxs, m_iters, 2, seed + idx * 17))

    raw_posts = jb.sample_models_posterior_wide(
        cells=cell_arrays,
        rm_factors=rm_factor_dims,
        between_factors=bs_specs,
        covariates=cov_specs,
        subject_col=SUBJECT_COL,
        all_terms=unique_terms,
        model_specs=model_specs,
        factor_levels=factor_levels,
        rscale_fixed=rscale_fixed,
        rscale_random=rscale_random,
        rscale_cont=rscale_cont,
        rscale_effects=rscale_effects,
        ci_level=ci_level,
        return_samples=True,
    )

    per_model_posts: list[dict[str, Any]] = []
    all_param_order: list[str] = []
    seen_params: set[str] = set()
    for post in raw_posts:
        by_name = {
            str(s["name"]): s
            for s in post["summaries"]
            if not _is_subject_param(str(s["name"]))
        }
        for nm in by_name:
            if nm not in seen_params:
                seen_params.add(nm)
                all_param_order.append(nm)
        per_model_posts.append({"by_name": by_name, "post": post})

    # Conditional BMA summaries using exact weighted empirical draws (zero normal approximation)
    rng = np.random.default_rng(seed)
    n_mix = 12000
    alpha = 1.0 - ci_level
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    summaries: list[PosteriorParamSummary] = []
    for nm in all_param_order:
        active_indices = [idx for idx, pm in enumerate(per_model_posts) if nm in pm["by_name"]]
        if not active_indices:
            continue
        w_sub = np.array([max(float(weights[idx]), 0.0) for idx in active_indices], dtype=np.float64)
        w_sub_sum = float(w_sub.sum())
        w_cond = (w_sub / w_sub_sum) if w_sub_sum > 0.0 else np.full(len(active_indices), 1.0 / len(active_indices))

        mix_mean = 0.0
        mix_second = 0.0
        components: list[tuple[float, float, float]] = []
        emp_arrays: list[np.ndarray] = []
        emp_weights: list[float] = []
        for loc_i, model_idx in enumerate(active_indices):
            w_k = float(w_cond[loc_i])
            s = per_model_posts[model_idx]["by_name"][nm]
            mu_i = float(s["mean"])
            sd_i = max(float(s["sd"]), 0.0)
            mix_mean += w_k * mu_i
            mix_second += w_k * (sd_i * sd_i + mu_i * mu_i)
            components.append((w_k, mu_i, sd_i))
            pd_map = per_model_posts[model_idx]["post"].get("param_draws") or {}
            if nm in pd_map and len(pd_map[nm]) > 0:
                emp_arrays.append(np.asarray(pd_map[nm], dtype=np.float64))
                emp_weights.append(w_k)

        mix_var = max(mix_second - mix_mean * mix_mean, 0.0)
        mix_sd = math.sqrt(mix_var)
        if len(active_indices) == 1:
            only_s = per_model_posts[active_indices[0]]["by_name"][nm]
            q_lo = float(only_s["ci_lower"])
            q_med = float(only_s["median"])
            q_hi = float(only_s["ci_upper"])
        elif len(emp_arrays) == len(active_indices):
            q_lo, q_med, q_hi = weighted_empirical_quantiles(
                emp_arrays, emp_weights, [alpha / 2.0, 0.5, 1.0 - alpha / 2.0]
            )
        else:
            cond_counts = rng.multinomial(n_mix, w_cond)
            draws_chunks = [
                rng.normal(
                    float(per_model_posts[m_i]["by_name"][nm]["mean"]),
                    max(float(per_model_posts[m_i]["by_name"][nm]["sd"]), 0.0),
                    size=int(cnt),
                )
                for m_i, cnt in zip(active_indices, cond_counts)
                if int(cnt) > 0
            ]
            draws = np.concatenate(draws_chunks) if draws_chunks else np.array([mix_mean])
            q_lo, q_med, q_hi = [
                float(q) for q in np.quantile(draws, [alpha / 2.0, 0.5, 1.0 - alpha / 2.0])
            ]
        summaries.append(
            PosteriorParamSummary(
                name=nm,
                mean=mix_mean,
                sd=mix_sd,
                median=q_med,
                ci_lower=q_lo,
                ci_upper=q_hi,
                components=components,
            )
        )

    # Model-averaged R² using exact empirical R² draws
    r2_mean = 0.0
    r2_second = 0.0
    r2_components: list[tuple[float, float, float]] = []
    r2_emp_arrays: list[np.ndarray] = []
    r2_emp_weights: list[float] = []
    sig2_mix = 0.0
    for idx, pm in enumerate(per_model_posts):
        w_i = float(weights[idx])
        p_dict = pm["post"]
        m_r2 = float(p_dict["r_squared_mean"])
        lo_r2 = float(p_dict["r_squared_ci_lower"])
        hi_r2 = float(p_dict["r_squared_ci_upper"])
        if "r_squared_sd" in p_dict and math.isfinite(float(p_dict["r_squared_sd"])):
            sd_r2 = max(float(p_dict["r_squared_sd"]), 0.0)
        else:
            sd_r2 = max((hi_r2 - lo_r2) / (2.0 * z_crit), 0.0) if z_crit > 0 else 0.0
        r2_mean += w_i * m_r2
        r2_second += w_i * (sd_r2 * sd_r2 + m_r2 * m_r2)
        r2_components.append((w_i, m_r2, sd_r2))
        rd = p_dict.get("r_squared_draws")
        if rd is not None and len(rd) > 0:
            r2_emp_arrays.append(np.asarray(rd, dtype=np.float64))
            r2_emp_weights.append(w_i)
        s2_m = 1.0
        for ps in p_dict["summaries"]:
            if str(ps["name"]) == "sig2":
                s2_m = max(float(ps["mean"]), 1e-12)
                break
        sig2_mix += w_i * s2_m

    if len(per_model_posts) == 1:
        r2_lo = float(per_model_posts[0]["post"]["r_squared_ci_lower"])
        r2_hi = float(per_model_posts[0]["post"]["r_squared_ci_upper"])
    elif len(r2_emp_arrays) == len(per_model_posts):
        r2_lo, r2_hi = weighted_empirical_quantiles(
            r2_emp_arrays, r2_emp_weights, [alpha / 2.0, 1.0 - alpha / 2.0]
        )
    else:
        model_counts = rng.multinomial(n_mix, weights)
        r2_chunks = [
            np.clip(rng.normal(r2_components[idx][1], r2_components[idx][2], size=int(cnt)), 0.0, 1.0)
            for idx, cnt in enumerate(model_counts)
            if int(cnt) > 0
        ]
        r2_draws = np.concatenate(r2_chunks) if r2_chunks else np.array([r2_mean])
        r2_lo, r2_hi = [float(q) for q in np.quantile(r2_draws, [alpha / 2.0, 1.0 - alpha / 2.0])]
    r2_sd = math.sqrt(max(r2_second - r2_mean * r2_mean, 0.0))

    return PosteriorFitResult(
        summaries=summaries,
        r_squared_mean=r2_mean,
        r_squared_sd=r2_sd,
        r_squared_ci_lower=r2_lo,
        r_squared_ci_upper=r2_hi,
        n_samples=iterations,
        r2_components=r2_components,
        sig2_mean=max(sig2_mix, 1e-12),
        omitted_mass=float(omitted_mass),
    )


@jasp.step
def compute_rm_post_hoc(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    factor_name: str,
    null_control: bool,
) -> list[PostHocRow]:
    """Bayesian post-hoc pairwise comparisons directly from wide Polars sufficient statistics."""
    jb = _import_jaspbayes()
    wide_df, n_subjects = _prepare_wide_dataframe(
        sub, rm_factors, rm_cells, between_factors, covariates
    )
    rm_names = [f.name for f in rm_factors]
    is_within = factor_name in rm_names
    if not is_within and factor_name not in between_factors:
        raise ValueError(f"Post-hoc factor '{factor_name}' is not in the active design.")

    rscale = math.sqrt(2.0) / 2.0

    if is_within:
        rm_idx = rm_names.index(factor_name)
        level_order = list(rm_factors[rm_idx].levels)
        combos = list(itertools.product(*[f.levels for f in rm_factors]))
        level_exprs: list[pl.Expr] = []
        for lv in level_order:
            lv_cells = [c for c, tup in zip(rm_cells, combos) if tup[rm_idx] == lv]
            if len(lv_cells) == 1:
                level_exprs.append(pl.col(lv_cells[0]).cast(pl.Float64))
            else:
                level_exprs.append(
                    pl.mean_horizontal([pl.col(c).cast(pl.Float64) for c in lv_cells])
                )

        k = len(level_order)
        n_pairs = k * (k - 1) // 2
        jasp.check_limit(
            "pairwise comparisons",
            n_pairs,
            500,
            step_id="rm_post_hoc",
            title="Post Hoc Comparisons",
        )
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        # Scale cell differences to O(1) before Polars `.std(ddof=1)` so 1e200/1e-200 never overflow/underflow.
        scale_exprs = [pl.col(c).cast(pl.Float64).abs().max().alias(f"__mx_{i}") for i, c in enumerate(rm_cells)]
        mx_vals = [float(v) for v in wide_df.select(scale_exprs).row(0) if v is not None and math.isfinite(float(v))]
        diff_scale = max(mx_vals) if mx_vals else 1.0
        if not (math.isfinite(diff_scale) and diff_scale > 0.0):
            diff_scale = 1.0

        agg_exprs: list[pl.Expr] = []
        for p_idx, (i, j) in enumerate(pairs):
            diff = (level_exprs[i] - level_exprs[j]) / diff_scale
            agg_exprs.append(diff.mean().alias(f"__dm_{p_idx}"))
            agg_exprs.append(diff.std(ddof=1).alias(f"__ds_{p_idx}"))
        stat_row = wide_df.select(agg_exprs).row(0)

        p_h0 = (0.5 ** (2.0 / k)) if null_control else 0.5
        prior_odds = (1.0 - p_h0) / p_h0
        log_prior_odds = math.log(prior_odds)

        out_rows: list[PostHocRow] = []
        for p_idx, (i, j) in enumerate(pairs):
            mean_d = float(stat_row[2 * p_idx]) * diff_scale
            raw_sd = stat_row[2 * p_idx + 1]
            sd_d = float(raw_sd) * diff_scale if raw_sd is not None else 0.0
            if sd_d == 0.0 or not math.isfinite(sd_d):
                raise ValueError(
                    f"Zero variance in paired differences between '{level_order[i]}' and '{level_order[j]}'."
                )
            t_stat = mean_d / (sd_d / math.sqrt(n_subjects))
            res = jb.ttest_bf_from_stat(
                t=t_stat, n1=n_subjects, n2=None, rscale=rscale, alternative="two-sided"
            )
            log_bf10 = float(res["log_bf10"])
            out_rows.append(
                PostHocRow(
                    level_1=str(level_order[i]),
                    level_2=str(level_order[j]),
                    prior_odds=prior_odds,
                    post_odds=_safe_exp(log_prior_odds + log_bf10),
                    log_bf10_uncorrected=log_bf10,
                    bf10_uncorrected=_safe_exp(log_bf10),
                    rel_error=float(res["rel_error"]),
                )
            )
        return out_rows

    # Between-subject factor: average each subject across all RM cells, then group by factor_name
    y_subj = pl.mean_horizontal([pl.col(c).cast(pl.Float64) for c in rm_cells])
    grp_agg = (
        wide_df.select(
            pl.col(factor_name).cast(pl.String).alias("__grp"),
            y_subj.alias("__y"),
        )
        .group_by("__grp", maintain_order=True)
        .agg(
            n=pl.len(),
            mean=pl.col("__y").mean(),
            var=pl.col("__y").var(ddof=1),
        )
    )
    # Preserve canonical JASP / Arrow `pl.Enum` factor level order
    bf_levels = jasp.factor_levels(wide_df.get_column(factor_name))
    lvl_rank = {lv: i for i, lv in enumerate(bf_levels)}
    grp_rows = sorted(
        grp_agg.to_dicts(),
        key=lambda r: (lvl_rank.get(str(r["__grp"]), len(lvl_rank)), str(r["__grp"])),
    )
    k = len(grp_rows)
    n_pairs = k * (k - 1) // 2
    jasp.check_limit(
        "pairwise comparisons",
        n_pairs,
        500,
        step_id="rm_post_hoc",
        title="Post Hoc Comparisons",
    )
    p_h0 = (0.5 ** (2.0 / k)) if null_control else 0.5
    prior_odds = (1.0 - p_h0) / p_h0
    log_prior_odds = math.log(prior_odds)

    out_rows = []
    for i in range(k):
        for j in range(i + 1, k):
            g1, g2 = grp_rows[i], grp_rows[j]
            n1, n2 = int(g1["n"]), int(g2["n"])
            if n1 < 2 or n2 < 2:
                raise ValueError(
                    f"Need at least 2 observations per group for post-hoc comparison "
                    f"between '{g1['__grp']}' (n={n1}) and '{g2['__grp']}' (n={n2})."
                )
            m1, m2 = float(g1["mean"]), float(g2["mean"])
            v1 = float(g1["var"]) if g1["var"] is not None else 0.0
            v2 = float(g2["var"]) if g2["var"] is not None else 0.0
            df = n1 + n2 - 2
            sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
            if sp2 <= 0.0 or not math.isfinite(sp2):
                raise ValueError(
                    f"Pooled variance is zero between '{g1['__grp']}' and '{g2['__grp']}'."
                )
            t_stat = (m1 - m2) / math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
            res = jb.ttest_bf_from_stat(
                t=t_stat, n1=n1, n2=n2, rscale=rscale, alternative="two-sided"
            )
            log_bf10 = float(res["log_bf10"])
            out_rows.append(
                PostHocRow(
                    level_1=str(g1["__grp"]),
                    level_2=str(g2["__grp"]),
                    prior_odds=prior_odds,
                    post_odds=_safe_exp(log_prior_odds + log_bf10),
                    log_bf10_uncorrected=log_bf10,
                    bf10_uncorrected=_safe_exp(log_bf10),
                    rel_error=float(res["rel_error"]),
                )
            )
    return out_rows



@jasp.step(
    cache="never",
    max_rows=100_000,
    limit_id="rm_qq_plot",
    title="Q-Q Plot of Residuals",
)
def compute_rm_qq_residuals(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    model_terms: list[list[str]],
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int] | None]:
    """Compute observation residuals and posterior predictive CrIs for Q-Q diagnostic plots."""
    jasp.check_limit(
        "observations",
        sub.num_rows * max(1, len(rm_cells)),
        100_000,
        step_id="rm_qq_plot",
        title="Q-Q Plot of Residuals",
    )
    long_df, _ = _prepare_long_dataframe(
        sub, rm_factors, rm_cells, between_factors, covariates
    )
    return _compute_ols_residuals_with_cri(long_df, model_terms, covariates, ci_level=ci_level, seed=seed)


@jasp.step(
    cache="never",
    max_rows=50_000,
    limit_id="rm_raincloud_plot",
    title="Raincloud Plot",
)
def prepare_rm_raincloud_slices(
    sub: jasp.DatasetView,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
    covariates: list[str],
    rx: str,
    rp: str,
) -> list[tuple[str, str, list[Any], np.ndarray, list[int]]]:
    """Prepare row-level raincloud plot slices (guarded for large N to avoid OOM/overplotting)."""
    jasp.check_limit(
        "observations",
        sub.num_rows * max(1, len(rm_cells)),
        50_000,
        step_id="rm_raincloud_plot",
        title="Raincloud Plot",
    )
    long_df, _ = _prepare_long_dataframe(
        sub, rm_factors, rm_cells, between_factors, covariates
    )
    if rx not in long_df.columns:
        return []
    slices_rc: list[tuple[str, str, pl.DataFrame]] = []
    if rp and rp in long_df.columns and rp != rx:
        for p_lvl in long_df.get_column(rp).unique(maintain_order=True).to_list():
            slices_rc.append(
                (
                    f"plots/raincloud/{rp}_{p_lvl}",
                    f"Raincloud Plot — {jg.decode_label(rp)}: {p_lvl}",
                    long_df.filter(pl.col(rp) == p_lvl),
                )
            )
    else:
        slices_rc.append(("plots/raincloud", "Raincloud Plot", long_df))
    return [
        (
            pid,
            ptitle,
            sdf.get_column(rx).to_list(),
            sdf.get_column("y").to_numpy(),
            sdf.get_column("_row_id").to_list(),
        )
        for pid, ptitle, sdf in slices_rc
    ]

def _compute_ols_residuals(
    long_df: pl.DataFrame,
    terms: list[list[str]],
    covariates: list[str],
) -> tuple[np.ndarray, list[int]]:
    """Compute standardized OLS residuals for Q-Q diagnostics of a given RM-ANOVA model."""
    y = long_df.get_column("y").to_numpy().astype(np.float64)
    n = len(y)
    cov_set = set(covariates)
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]

    for term in terms:
        # Build indicator / covariate columns for each component and take Hadamard product
        comp_mats: list[list[np.ndarray]] = []
        for comp in term:
            if comp not in long_df.columns:
                continue
            if comp in cov_set:
                v = long_df.get_column(comp).to_numpy().astype(np.float64)
                comp_mats.append([v - float(np.mean(v))])
            else:
                vals = long_df.get_column(comp).to_list()
                uniq = list(dict.fromkeys(vals))
                if len(uniq) <= 1:
                    continue
                # Sum-to-zero contrast coding for numerical stability
                last = uniq[-1]
                arr_s = np.asarray(vals)
                basis = [
                    np.where(arr_s == lv, 1.0, np.where(arr_s == last, -1.0, 0.0))
                    for lv in uniq[:-1]
                ]
                comp_mats.append(basis)
        if not comp_mats:
            continue
        for prod in itertools.product(*comp_mats):
            vec = prod[0].copy()
            for p in prod[1:]:
                vec = vec * p
            cols.append(vec)

    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rids = long_df.get_column("_row_id").to_list()
    return resid, rids


def _compute_ols_residuals_with_cri(
    long_df: pl.DataFrame,
    terms: list[list[str]],
    covariates: list[str],
    *,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Compute residuals + hat-matrix predictive credible interval bounds."""
    y = long_df.get_column("y").to_numpy().astype(np.float64)
    n = len(y)
    cov_set = set(covariates)
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    for term in terms:
        comp_mats: list[list[np.ndarray]] = []
        for comp in term:
            if comp not in long_df.columns:
                continue
            if comp in cov_set:
                v = long_df.get_column(comp).to_numpy().astype(np.float64)
                comp_mats.append([v - float(np.mean(v))])
            else:
                vals = long_df.get_column(comp).to_list()
                uniq = list(dict.fromkeys(vals))
                if len(uniq) <= 1:
                    continue
                last = uniq[-1]
                arr_s = np.asarray(vals)
                basis = [
                    np.where(arr_s == lv, 1.0, np.where(arr_s == last, -1.0, 0.0))
                    for lv in uniq[:-1]
                ]
                comp_mats.append(basis)
        if not comp_mats:
            continue
        for prod in itertools.product(*comp_mats):
            vec = prod[0].copy()
            for p in prod[1:]:
                vec = vec * p
            cols.append(vec)
    X = np.column_stack(cols)
    U, svals, Vt = np.linalg.svd(X, full_matrices=False)
    keep = svals > (1e-10 * float(svals[0])) if len(svals) > 0 and svals[0] > 0 else np.zeros(len(svals), dtype=bool)
    Uk = U[:, keep]
    beta_mean = Uk.T @ y
    yhat_mean = Uk @ beta_mean
    resid = y - yhat_mean
    df_res = max(n - int(Uk.shape[1]), 1)
    sig2 = max(float(np.sum(resid * resid)) / df_res, 1e-12)
    h_diag = np.sum(Uk * Uk, axis=1)
    se_pred = np.sqrt(np.maximum(sig2 * h_diag, 0.0))
    z = float(stats.norm.ppf(1.0 - (1.0 - ci_level) / 2.0))
    rids = long_df.get_column("_row_id").to_list()
    return resid, resid - z * se_pred, resid + z * se_pred, rids


def _format_model_label(
    m: AnovaModelRow,
    nuisance_user: list[str],
    hide_nuisance: bool,
    has_random_slopes: bool = False,
) -> str:
    def _null_label() -> str:
        shown_nuis = ", ".join(_format_term_display(t) for t in nuisance_user)
        if has_random_slopes:
            if len(nuisance_user) > 1:
                return f"Null model (incl. {shown_nuis}, and random slopes)"
            return f"Null model (incl. {shown_nuis} and random slopes)"
        return f"Null model (incl. {shown_nuis})"

    if m.is_null:
        return _null_label()
    nuis_set = set(nuisance_user)
    parts: list[str] = []
    for t in m.terms:
        tk = _term_key(t)
        # Always hide subject random slopes from model row label (matches JASP)
        if SUBJECT_COL in t:
            if not hide_nuisance and tk == SUBJECT_COL:
                parts.append(SUBJECT_COL)
            continue
        if hide_nuisance and tk in nuis_set:
            continue
        parts.append(_format_term_display(tk))
    if not parts:
        return _null_label()
    return " + ".join(parts)


def _wide_cell_summary(
    wide_df: pl.DataFrame,
    rm_factors: list[RMFactorSpec],
    rm_cells: list[str],
    between_factors: list[str],
) -> pl.DataFrame:
    """Aggregate wide RM data into exact `(n, mean, m2_s, scale)` per `(RM levels..., between_factors...)` cell."""
    combos = list(itertools.product(*[f.levels for f in rm_factors]))
    rm_names = [f.name for f in rm_factors]
    scale_vals = [
        float(v)
        for v in wide_df.select(
            [pl.col(c).cast(pl.Float64).abs().max().alias(f"__s_{i}") for i, c in enumerate(rm_cells)]
        ).row(0)
        if v is not None and math.isfinite(float(v))
    ]
    cell_scale = max(scale_vals) if scale_vals else 1.0
    if not (math.isfinite(cell_scale) and cell_scale > 0.0):
        cell_scale = 1.0

    aggs: list[pl.Expr] = [pl.len().alias("__n")]
    for i, cell_col in enumerate(rm_cells):
        col_f = pl.col(cell_col).cast(pl.Float64)
        col_s = col_f / cell_scale
        aggs.append(col_f.mean().alias(f"__mean_{i}"))
        aggs.append(col_s.var(ddof=1).alias(f"__var_{i}"))

    if between_factors:
        bf_ranks = {
            bf: {lv: idx for idx, lv in enumerate(jasp.factor_levels(wide_df.get_column(bf)))}
            for bf in between_factors
        }
        df_b = wide_df.with_columns([pl.col(bf).cast(pl.String) for bf in between_factors])
        b_agg = df_b.group_by(between_factors, maintain_order=True).agg(aggs)
        b_rows = sorted(
            b_agg.to_dicts(),
            key=lambda br: tuple(
                (bf_ranks[bf].get(str(br[bf]), len(bf_ranks[bf])), str(br[bf]))
                for bf in between_factors
            ),
        )
    else:
        b_agg = wide_df.select(aggs)
        b_rows = b_agg.to_dicts()
    rows: list[dict[str, Any]] = []
    for i, lvl_tuple in enumerate(combos):
        rm_vals = dict(zip(rm_names, lvl_tuple))
        m_key = f"__mean_{i}"
        v_key = f"__var_{i}"
        for br in b_rows:
            n = int(br["__n"])
            mean = float(br[m_key])
            var_s = float(br[v_key]) if br[v_key] is not None else 0.0
            m2_s = (n - 1) * var_s if n > 1 else 0.0
            row: dict[str, Any] = dict(rm_vals)
            for bf in between_factors:
                row[bf] = str(br[bf])
            row["n"] = n
            row["mean"] = mean
            row["m2"] = m2_s
            row["scale"] = cell_scale
            rows.append(row)
    return pl.DataFrame(rows)


def _pool_cell_summary(
    cell_df: pl.DataFrame,
    group_cols: list[str],
) -> list[dict[str, Any]]:
    """Pool exact `(n, mean, sd)` across any factor subset via scale-safe Chan's parallel variance formula."""
    has_scale = "scale" in cell_df.columns
    agg_exprs = [
        pl.col("n").alias("n_list"),
        pl.col("mean").alias("mean_list"),
        pl.col("m2").alias("m2_list"),
    ]
    if has_scale:
        agg_exprs.append(pl.col("scale").alias("scale_list"))
    grouped = cell_df.group_by(group_cols, maintain_order=True).agg(agg_exprs)
    out: list[dict[str, Any]] = []
    for r in grouped.iter_rows(named=True):
        ns = r["n_list"]
        ms = r["mean_list"]
        m2s = r["m2_list"]
        sc = float(r["scale_list"][0]) if (has_scale and r["scale_list"]) else 1.0
        n_tot = int(sum(ns))
        mean_tot = sum(ni * mi for ni, mi in zip(ns, ms)) / n_tot if n_tot > 0 else 0.0
        m2_tot_s = sum(
            m2i + ni * ((mi - mean_tot) / sc) ** 2
            for ni, mi, m2i in zip(ns, ms, m2s)
        )
        sd_tot = math.sqrt(max(m2_tot_s, 0.0) / (n_tot - 1)) * sc if n_tot > 1 else 0.0
        item: dict[str, Any] = {c: str(r[c]) for c in group_cols}
        item["n"] = n_tot
        item["mean"] = mean_tot
        item["sd"] = sd_tot
        out.append(item)
    return out


def _build_factorial_descriptives_chart(
    cell_df: pl.DataFrame,
    x_factor: str,
    lines_factor: str,
    ci_enabled: bool,
    ci_level: float,
    y_label: str,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Build JASP RM-ANOVA Descriptives Plot (horizontal axis + optional separate lines + CI bars)."""
    group_cols = [x_factor] + ([lines_factor] if lines_factor and lines_factor != x_factor else [])
    x_order = cell_df.get_column(x_factor).unique(maintain_order=True).to_list()
    pooled = _pool_cell_summary(cell_df, group_cols)

    alpha = 1.0 - ci_level
    rows: list[dict[str, Any]] = []
    for r in pooled:
        n = int(r["n"])
        mean = float(r["mean"])
        sd = float(r["sd"]) if r["sd"] is not None else 0.0
        se = sd / math.sqrt(n) if n > 0 else 0.0
        half = (float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1)) * se) if (ci_enabled and n > 1) else 0.0
        item: dict[str, Any] = {
            "x": str(r[x_factor]),
            "mean": mean,
            "lo": mean - half,
            "hi": mean + half,
            "n": n,
        }
        if lines_factor and lines_factor != x_factor:
            item["series"] = str(r[lines_factor])
        rows.append(item)

    ci_pct = int(round(ci_level * 100))

    if lines_factor and lines_factor != x_factor:
        line_order = [str(v) for v in cell_df.get_column(lines_factor).unique(maintain_order=True).to_list()]
        line_title = jg.decode_label(lines_factor)
        x_title = jg.decode_label(x_factor)
        return jg.multi_series_interval(
            x=[r["x"] for r in rows],
            estimates=[r["mean"] for r in rows],
            series=[r["series"] for r in rows],
            ci_lower=[r["lo"] for r in rows] if ci_enabled else None,
            ci_upper=[r["hi"] for r in rows] if ci_enabled else None,
            x_order=[str(v) for v in x_order],
            series_order=line_order,
            x_label=x_title,
            value_label=y_label or "Dependent",
            series_label=line_title,
            interval_label=f"{ci_pct}% CI" if ci_enabled else "",
            connect=True,
            width=460,
            height=300,
        )

    # Single-factor case: use shared `jasp_graphs.descriptives_interval`!
    return jg.descriptives_interval(
        groups=[r["x"] for r in rows],
        estimates=[r["mean"] for r in rows],
        ci_lower=[r["lo"] for r in rows],
        ci_upper=[r["hi"] for r in rows],
        group_label=x_factor,
        value_label=y_label or "Dependent",
        interval_label=f"{ci_pct}% CI" if ci_enabled else "",
        width=440,
        height=300,
    )


def _eval_summary_density(grid: np.ndarray, s: PosteriorParamSummary) -> np.ndarray:
    if s.components:
        dens = np.zeros_like(grid, dtype=np.float64)
        for w_k, mu_k, sd_k in s.components:
            dens += float(w_k) * stats.norm.pdf(grid, loc=float(mu_k), scale=max(float(sd_k), 1e-4))
        return dens
    return stats.norm.pdf(grid, loc=s.mean, scale=max(s.sd, 1e-4))


def _build_marginal_posterior_plots(
    summaries: list[PosteriorParamSummary],
    group_mode: Literal["grouped", "individual"],
    ci_level: float,
    prefix: str,
    title_prefix: str,
    report: jasp.Report,
) -> None:
    """Emit Vega-Lite marginal posterior density plots (grouped per factor or individual per level)."""
    # Group summaries by variable name
    by_var: dict[str, list[tuple[str, PosteriorParamSummary]]] = {}
    for s in summaries:
        var, lvl = _split_param_name(s.name)
        by_var.setdefault(var, []).append((lvl or var, s))

    ci_pct = int(round(ci_level * 100))

    for var, items in by_var.items():
        dec_var = jg.decode_label(var)
        if group_mode == "grouped" and len(items) > 1:
            rows: list[dict[str, Any]] = []
            lo_all = min(min(s.ci_lower, s.mean - 3.5 * max(s.sd, 1e-3)) for _, s in items)
            hi_all = max(max(s.ci_upper, s.mean + 3.5 * max(s.sd, 1e-3)) for _, s in items)
            grid = np.linspace(lo_all, hi_all, 160)
            max_d = 0.0
            for lvl, s in items:
                dens = np.maximum(_eval_summary_density(grid, s), 0.0)
                if len(dens) > 0:
                    max_d = max(max_d, float(np.max(dens)))
                for xv, dv in zip(grid.tolist(), dens.tolist()):
                    rows.append({"x": xv, "density": dv, "level": lvl})
            if not rows or max_d <= 0.0:
                continue
            df = pl.DataFrame(rows)
            n_lv = len(items)
            lvl_ord = [lvl for lvl, _ in items]
            y_bars = [max_d * (1.06 + 0.055 * k) for k in range(n_lv)]
            cri_df = pl.DataFrame(
                [
                    {
                        "level": lvl,
                        "mean": float(s.mean),
                        "ci_lo": float(s.ci_lower),
                        "ci_hi": float(s.ci_upper),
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
            layers_g: list[alt.Chart] = []
            if lo_all < 0.0 < hi_all:
                layers_g.append(
                    alt.Chart(pl.DataFrame({"x": [0.0]}))
                    .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, clip=True)
                    .encode(x=alt.X("x:Q", title=dec_var, scale=x_sc))
                )
            layers_g.append(
                alt.Chart(df)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("x:Q", title=dec_var, scale=x_sc),
                    y=alt.Y("density:Q", title="Posterior Density", scale=y_sc),
                    color=col_enc,
                    tooltip=[
                        alt.Tooltip("level:N", title="Level"),
                        alt.Tooltip("x:Q", format=".3f", title=dec_var),
                        alt.Tooltip("density:Q", format=".4f", title="Posterior Density"),
                    ],
                )
            )
            layers_g.append(
                alt.Chart(cri_df)
                .mark_rule(strokeWidth=1.8, clip=True)
                .encode(
                    x=alt.X("ci_lo:Q", title=dec_var, scale=x_sc),
                    x2="ci_hi:Q",
                    y=alt.Y("y:Q", title="Posterior Density", scale=y_sc),
                    color=col_enc,
                )
            )
            layers_g.append(
                alt.Chart(cri_df)
                .mark_point(filled=True, size=60, clip=True)
                .encode(
                    x=alt.X("mean:Q", title=dec_var, scale=x_sc),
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
                alt.layer(*layers_g)
                .resolve_scale(color="shared")
                .resolve_legend(color="shared")
                .properties(width=460, height=300)
            )
            report.plot(
                f"{prefix}/{var}",
                f"{title_prefix} — {dec_var}",
                chart,
                width=460,
                height=300,
            )
        else:
            for lvl, s in items:
                sd = max(s.sd, 1e-4)
                lo_g = min(s.ci_lower, s.mean - 4.0 * sd)
                hi_g = max(s.ci_upper, s.mean + 4.0 * sd)
                grid = np.linspace(lo_g, hi_g, 160)
                dens = np.maximum(_eval_summary_density(grid, s), 0.0)
                x_title = f"{dec_var} ({lvl})" if lvl != var else dec_var
                is_intercept = dec_var == "Intercept"
                chart = jg.marginal_posterior(
                    grid,
                    dens,
                    point_estimate=float(s.mean),
                    point_label="Mean",
                    ci_lower=float(s.ci_lower),
                    ci_upper=float(s.ci_upper),
                    ci_level=ci_level,
                    zero_line=(not is_intercept) and (lo_g < 0.0 < hi_g),
                    parameter_label=x_title,
                    y_label="Posterior Density",
                    x_domain=None,
                    width=460,
                    height=300,
                )
                slug = f"{var}_{lvl}" if lvl != var else var
                ttl = f"{title_prefix} — {dec_var} ({lvl})" if lvl != var else f"{title_prefix} — {dec_var}"
                report.plot(f"{prefix}/{slug}", ttl, chart, width=460, height=300)


def _build_rsq_plot(post: PosteriorFitResult, ci_level: float) -> alt.LayerChart:
    """Build Vega-Lite posterior R² distribution plot via `jasp_graphs.marginal_posterior`."""
    sd = max(post.r_squared_sd, 1e-3)
    lo = max(0.0, post.r_squared_mean - 4.0 * sd)
    hi = min(1.0, post.r_squared_mean + 4.0 * sd)
    if hi - lo < 0.06:
        mid = 0.5 * (lo + hi)
        lo = max(0.0, mid - 0.03)
        hi = min(1.0, mid + 0.03)
    if hi <= lo:
        lo, hi = 0.0, 1.0
    grid = np.linspace(lo, hi, 200)
    if post.r2_components:
        dens = np.zeros_like(grid, dtype=np.float64)
        for w_k, mu_k, sd_k in post.r2_components:
            if float(mu_k) <= 1e-6 and float(sd_k) <= 1e-6:
                continue
            dens += float(w_k) * stats.norm.pdf(grid, loc=float(mu_k), scale=max(float(sd_k), 1e-3))
        if float(np.max(dens)) <= 0.0:
            dens = stats.norm.pdf(grid, loc=post.r_squared_mean, scale=sd)
    else:
        dens = stats.norm.pdf(grid, loc=post.r_squared_mean, scale=sd)
    dens = np.maximum(dens, 0.0)
    if lo <= 1e-6:
        dens[0] = 0.0
    if hi >= 1.0 - 1e-6:
        dens[-1] = 0.0
    return jg.marginal_posterior(
        grid,
        dens,
        point_estimate=float(post.r_squared_mean),
        point_label="Mean R²",
        ci_lower=float(post.r_squared_ci_lower),
        ci_upper=float(post.r_squared_ci_upper),
        ci_level=ci_level,
        zero_line=False,
        parameter_label="R²",
        y_label="Posterior Density",
        x_domain=None,
        width=460,
        height=300,
    )


@jasp.analysis("AnovaRepeatedMeasuresBayesian")
def anova_repeated_measures_bayesian(
    data: jasp.Dataset, opts: BayesianRMAnovaOptions
) -> jasp.Report:
    """Bayesian Repeated Measures ANOVA emitting a pure neo-v2 ResultDocument."""
    report = jasp.Report()

    bf_col_label = jg.bf_symbol(opts.bayesFactorType, "two-sided")
    model_cols = [
        jasp.TableColumn(key="model", label="Models", type="string"),
        jasp.TableColumn(key="p_m", label="P(M)", type="number"),
        jasp.TableColumn(key="p_m_data", label="P(M|data)", type="number"),
        jasp.TableColumn(key="bf_m", label="BFₘ", type="number"),
        jasp.TableColumn(key="bf", label=bf_col_label, type="number"),
        jasp.TableColumn(key="error_pct", label="error %", type="number"),
    ]

    # Readiness check: need at least 1 RM factor and all cells assigned (non-empty strings)
    expected_cells = 1
    for f in opts.repeatedMeasuresFactors:
        expected_cells *= max(len(f.levels), 0)
    ready = (
        len(opts.repeatedMeasuresFactors) >= 1
        and expected_cells >= 2
        and len(opts.repeatedMeasuresCells) == expected_cells
        and all(bool(c) for c in opts.repeatedMeasuresCells)
    )

    if not ready:
        report.table(
            "model_comparison",
            "Model Comparison",
            columns=model_cols,
            rows=[],
        )
        report.callout(
            "setup_hint",
            "Define repeated measures factors and assign a scale variable to every repeated measures cell to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    all_data_cols = [*opts.repeatedMeasuresCells, *opts.betweenSubjectFactors, *opts.covariates]
    sub = data.select(all_data_cols)

    # Declare progressive placeholders in display order
    report.pending("model_comparison", "Model Comparison", node_type="table")
    if opts.effects:
        report.pending("analysis_of_effects", "Analysis of Effects", node_type="table")

    eff_seed = opts.seed if opts.setSeed else 42
    num_acc_iters = (
        opts.samplesNumericAccuracy
        if opts.samplingMethodNumericAccuracy == "manual"
        else 10000
    )
    mcmc_iters_bma = opts.samplesMCMC if opts.samplingMethodMCMC == "manual" else 10000
    mcmc_iters_smi = opts.samplesMCMC if opts.samplingMethodMCMC == "manual" else 1000

    cov_set_fit = set(opts.covariates)
    if opts.priorSpecificationMode == "perTerm":
        fit_rscale_fixed = 0.5
        fit_rscale_random = 1.0
        fit_rscale_cont = opts.cauchyPriorScaleCovariates
        fit_rscale_effects: dict[str, float] | None = (
            dict(
                sorted(
                    (
                        _term_key(item.components),
                        float(item.scaleFixedEffects),
                    )
                    for item in opts.customPriorSpecification
                    if not any(c in cov_set_fit for c in item.components)
                )
            )
            if opts.customPriorSpecification
            else {}
        )
    else:
        fit_rscale_fixed = opts.cauchyPriorScaleFixedEffects
        fit_rscale_random = opts.cauchyPriorScaleRandomEffects
        fit_rscale_cont = opts.cauchyPriorScaleCovariates
        fit_rscale_effects = None
    eff_bf_iters = 10000 if opts.integrationMethod == "laplace" else num_acc_iters

    raw_fit = fit_bayesian_rm_anova(
        sub,
        opts.repeatedMeasuresFactors,
        opts.repeatedMeasuresCells,
        opts.betweenSubjectFactors,
        opts.covariates,
        opts.modelTerms,
        fit_rscale_fixed,
        fit_rscale_random,
        fit_rscale_cont,
        fit_rscale_effects,
        opts.integrationMethod,
        eff_bf_iters,
        opts.legacyResults,
        opts.enforcePrincipleOfMarginalityFixedEffects,
        opts.enforcePrincipleOfMarginalityRandomSlopes,
        eff_seed,
    )
    fit = _apply_rm_model_priors(
        raw_fit,
        opts.repeatedMeasuresFactors,
        opts.betweenSubjectFactors,
        opts.covariates,
        opts.modelTerms,
        opts.modelPrior,
        opts.betaBinomialParameterA,
        opts.betaBinomialParameterB,
        opts.wilsonParameterLambda,
        opts.castilloParameterU,
        opts.bernoulliParameter,
        opts.customPriorSpecification,
        opts.enforcePrincipleOfMarginalityFixedEffects,
    )

    # ── 1. Model Comparison Table ───────────────────────────────────────────
    sorted_models = sorted(
        fit.models,
        key=lambda m: (
            m.post_prob if math.isfinite(m.post_prob) else -1.0,
            m.log_bf10 if math.isfinite(m.log_bf10) else -1e300,
        ),
        reverse=True,
    )
    if opts.bayesFactorOrder == "nullModelTop":
        null_models = [m for m in sorted_models if m.is_null]
        other_models = [m for m in sorted_models if not m.is_null]
        ordered_models = [*null_models, *other_models]
    else:
        ordered_models = sorted_models

    ref_log_bf = ordered_models[0].log_bf10 if ordered_models else 0.0
    ref_rel_err = ordered_models[0].rel_error if ordered_models else 0.0
    total_models = len(ordered_models)
    shown_models = (
        ordered_models[: opts.numModelsShown]
        if opts.modelsShown == "limited"
        else ordered_models
    )

    has_random_slopes = bool(fit.nuisance_random_slopes)
    mc_rows: list[dict[str, Any]] = []
    for idx, m in enumerate(shown_models):
        rel_lbf = m.log_bf10 - ref_log_bf
        if idx == 0:
            bf_val = 0.0 if opts.bayesFactorType == "LogBF10" else 1.0
            err_val: float | None = None
        else:
            raw_bf10 = _safe_exp(rel_lbf)
            bf_val = jg.bf_display_value(raw_bf10, opts.bayesFactorType, log_bf10=rel_lbf)
            if math.isfinite(m.rel_error) and math.isfinite(ref_rel_err):
                err_val = math.hypot(m.rel_error, ref_rel_err) * 100.0
            else:
                err_val = None
        mc_rows.append(
            {
                "model": _format_model_label(
                    m,
                    fit.nuisance_user,
                    opts.hideNuisanceParameters,
                    has_random_slopes=has_random_slopes,
                ),
                "p_m": m.prior_prob,
                "p_m_data": m.post_prob,
                "bf_m": m.bf_m,
                "bf": bf_val,
                "error_pct": err_val,
            }
        )

    mc_footnotes: list[jasp.Footnote] = []
    nuis_txt = ", ".join(_format_term_display(t) for t in fit.nuisance_user)
    if len(opts.repeatedMeasuresFactors) >= 2 and not opts.legacyResults:
        mc_footnotes.append(
            jasp.Footnote(
                id="fn_nuisance",
                text=f"All models include {nuis_txt}, and random slopes for all repeated measures factors.",
            )
        )
    else:
        if len(opts.repeatedMeasuresFactors) >= 2 and opts.legacyResults:
            mc_footnotes.append(
                jasp.Footnote(
                    id="fn_legacy_warn",
                    text="Random slopes for repeated measures factors are excluded (Legacy results).",
                )
            )
        mc_footnotes.append(
            jasp.Footnote(
                id="fn_nuisance",
                text=f"All models include {nuis_txt}.",
            )
        )
    if opts.modelsShown == "limited" and total_models > len(shown_models):
        mc_footnotes.append(
            jasp.Footnote(
                id="fn_trunc",
                text=f"Table displays the top {len(shown_models)} of {total_models} models.",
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
        eff_list = fit.effects_matched if use_matched else fit.effects_all
        eff_rows = [
            {
                "effect": _format_term_display(e.effect),
                "p_incl": e.p_incl,
                "p_excl": e.p_excl,
                "p_incl_data": e.p_incl_data,
                "p_excl_data": e.p_excl_data,
                "bf_incl": jg.bf_display_value(e.bf_incl, opts.bayesFactorType),
            }
            for e in eff_list
        ]
        eff_fn_text = (
            "Compares models that contain the effect to equivalent models stripped of the effect. "
            "Higher-order interactions are excluded. Analysis suggested by Sebastiaan Mathôt."
            if use_matched
            else "Effects are computed across all models."
        )
        bf_incl_lbl = jbayes.bf_incl_header(opts.bayesFactorType)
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
            footnotes=[jasp.Footnote(id="fn_effects", text=eff_fn_text)],
        )

    # Custom rscale effects dict (if perTerm) + RScale reset (.BANOVAgetRScale)
    cov_set = set(opts.covariates)
    if opts.priorSpecificationMode == "perTerm":
        post_rscale_fixed = 0.5
        post_rscale_random = 1.0
        post_rscale_cont = opts.cauchyPriorScaleCovariates
        rscale_effects: dict[str, float] | None = (
            {
                _term_key(item.components): float(item.scaleFixedEffects)
                for item in opts.customPriorSpecification
                if not any(c in cov_set for c in item.components)
            }
            if opts.customPriorSpecification
            else {}
        )
    else:
        post_rscale_fixed = opts.cauchyPriorScaleFixedEffects
        post_rscale_random = opts.cauchyPriorScaleRandomEffects
        post_rscale_cont = opts.cauchyPriorScaleCovariates
        rscale_effects = None

    # ── 3. Model-Averaged Posterior Summary, R², and Plots ──────────────────
    need_bma_post = (
        opts.posteriorEstimates
        or opts.criTable
        or opts.modelAveragedPosteriorPlot
        or opts.rsqPlot
    )
    bma_post: PosteriorFitResult | None = None
    if need_bma_post:
        bma_post = sample_model_averaged_posterior(
            sub,
            opts.repeatedMeasuresFactors,
            opts.repeatedMeasuresCells,
            opts.betweenSubjectFactors,
            opts.covariates,
            fit,
            post_rscale_fixed,
            post_rscale_random,
            post_rscale_cont,
            rscale_effects,
            mcmc_iters_bma,
            opts.credibleInterval,
            eff_seed,
        )

    ci_pct = int(round(opts.credibleInterval * 100))
    if opts.posteriorEstimates and bma_post is not None:
        ci_over = f"{ci_pct}% Credible Interval"
        est_rows: list[dict[str, Any]] = []
        for s in bma_post.summaries:
            var, lvl = _split_param_name(s.name)
            est_rows.append(
                {
                    "variable": var,
                    "level": lvl,
                    "mean": s.mean,
                    "sd": s.sd,
                    "ci_lo": s.ci_lower,
                    "ci_hi": s.ci_upper,
                }
            )
        rm_bma_fn = (
            [
                jasp.Footnote(
                    id="fn_rm_bma_omitted",
                    text=f"Models accounting for {bma_post.omitted_mass * 100:.2f}% of posterior probability were omitted due to the model limit.",
                )
            ]
            if bma_post.omitted_mass > 1e-3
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
            footnotes=rm_bma_fn,
        )

    if opts.criTable and bma_post is not None:
        ci_over = f"{ci_pct}% Credible Interval"
        rm_r2_fn = (
            [
                jasp.Footnote(
                    id="fn_rm_r2_omitted",
                    text=f"Models accounting for {bma_post.omitted_mass * 100:.2f}% of posterior probability were omitted due to the model limit.",
                )
            ]
            if bma_post.omitted_mass > 1e-3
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
                {
                    "mean": bma_post.r_squared_mean,
                    "ci_lo": bma_post.r_squared_ci_lower,
                    "ci_hi": bma_post.r_squared_ci_upper,
                }
            ],
            footnotes=rm_r2_fn,
        )

    if opts.modelAveragedPosteriorPlot and bma_post is not None:
        _build_marginal_posterior_plots(
            bma_post.summaries,
            opts.groupPosterior,
            opts.credibleInterval,
            "plots/model_averaged_posterior",
            "Model Averaged Posterior",
            report,
        )

    if opts.rsqPlot and bma_post is not None:
        report.plot(
            "plots/model_averaged_r2",
            "Model Averaged Posterior R²",
            _build_rsq_plot(bma_post, opts.credibleInterval),
            width=460,
            height=300,
        )

    # Lazily build tiny wide cell summary (O(1) rows in N) for descriptives, descriptives plot, and bar plot
    need_cell_summary = (
        opts.descriptives
        or bool(opts.descriptivePlotHorizontalAxis)
        or bool(opts.barPlotHorizontalAxis)
    )
    cell_summary_df: pl.DataFrame | None = None
    if need_cell_summary:
        wide_df_desc, _ = _prepare_wide_dataframe(
            sub,
            opts.repeatedMeasuresFactors,
            opts.repeatedMeasuresCells,
            opts.betweenSubjectFactors,
            opts.covariates,
        )
        cell_summary_df = _wide_cell_summary(
            wide_df_desc,
            opts.repeatedMeasuresFactors,
            opts.repeatedMeasuresCells,
            opts.betweenSubjectFactors,
        )

    if opts.qqPlot:
        with report.optional("plots/qq_residuals", title="Q-Q Plot of Residuals"):
            best_model = sorted_models[0]
            resid, lo_qq, hi_qq, rids = compute_rm_qq_residuals(
                sub,
                opts.repeatedMeasuresFactors,
                opts.repeatedMeasuresCells,
                opts.betweenSubjectFactors,
                opts.covariates,
                best_model.terms,
                ci_level=opts.credibleInterval,
                seed=eff_seed,
            )
            report.plot(
                "plots/qq_residuals",
                "Q-Q Plot of Residuals",
                qq_plot_with_cri(
                    resid,
                    lower=lo_qq,
                    upper=hi_qq,
                    row_ids=rids,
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
        rm_names = [f.name for f in opts.repeatedMeasuresFactors]
        rand_slopes = [] if opts.legacyResults else _compute_random_slope_terms(rm_names)
        sm_terms = [[SUBJECT_COL], *rand_slopes, *opts.singleModelTerms]
        # Deduplicate while preserving order
        seen_sm: set[str] = set()
        dedup_sm: list[list[str]] = []
        for t in sm_terms:
            k = _term_key(t)
            if k not in seen_sm:
                seen_sm.add(k)
                dedup_sm.append(t)

        sm_post: PosteriorFitResult | None = None
        if (
            opts.singleModelEstimates
            or opts.singleModelCriTable
            or opts.singleModelPosteriorPlot
            or opts.singleModelRsqPlot
        ):
            sm_used_vars = {c for t in dedup_sm for c in t}
            sm_keep_bs = [bf for bf in opts.betweenSubjectFactors if bf in sm_used_vars]
            sm_keep_covs = [cv for cv in opts.covariates if cv in sm_used_vars]
            sm_sub, sm_bs, sm_covs = _narrow_rm_view_if_complete(
                data,
                sub,
                opts.repeatedMeasuresCells,
                opts.betweenSubjectFactors,
                opts.covariates,
                sm_keep_bs,
                sm_keep_covs,
            )
            sm_term_keys = {_term_key(t) for t in dedup_sm}
            sm_rscale_effects = (
                {k: v for k, v in sorted(rscale_effects.items()) if k in sm_term_keys}
                if rscale_effects is not None
                else None
            )
            sm_post = sample_single_model_posterior(
                sm_sub,
                opts.repeatedMeasuresFactors,
                opts.repeatedMeasuresCells,
                sm_bs,
                sm_covs,
                dedup_sm,
                post_rscale_fixed,
                post_rscale_random,
                post_rscale_cont,
                sm_rscale_effects,
                mcmc_iters_smi,
                opts.credibleInterval,
                eff_seed,
            )

        if opts.singleModelEstimates and sm_post is not None:
            ci_over = f"{ci_pct}% Credible Interval"
            sm_rows = []
            for s in sm_post.summaries:
                var, lvl = _split_param_name(s.name)
                sm_rows.append(
                    {
                        "variable": var,
                        "level": lvl,
                        "mean": s.mean,
                        "sd": s.sd,
                        "ci_lo": s.ci_lower,
                        "ci_hi": s.ci_upper,
                    }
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
                    {
                        "mean": sm_post.r_squared_mean,
                        "ci_lo": sm_post.r_squared_ci_lower,
                        "ci_hi": sm_post.r_squared_ci_upper,
                    }
                ],
            )

        if opts.singleModelPosteriorPlot and sm_post is not None:
            _build_marginal_posterior_plots(
                sm_post.summaries,
                opts.singleModelGroupPosterior,
                opts.credibleInterval,
                "plots/single_model_posterior",
                "Single Model Posterior",
                report,
            )

        if opts.singleModelQqPlot:
            with report.optional("plots/single_model_qq", title="Single Model Q-Q Plot of Residuals"):
                resid, lo_sm, hi_sm, rids = compute_rm_qq_residuals(
                    sub,
                    opts.repeatedMeasuresFactors,
                    opts.repeatedMeasuresCells,
                    opts.betweenSubjectFactors,
                    opts.covariates,
                    dedup_sm,
                    ci_level=opts.credibleInterval,
                    seed=eff_seed,
                )
                report.plot(
                    "plots/single_model_qq",
                    "Single Model Q-Q Plot of Residuals",
                    qq_plot_with_cri(
                        resid,
                        lower=lo_sm,
                        upper=hi_sm,
                        row_ids=rids,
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

    # ── 5. Post Hoc Comparisons ─────────────────────────────────────────────
    if opts.postHocTerms:
        suffix_u = ",ᵤ" if opts.postHocNullControl else ""
        ph_bf_label = (
            f"log(BF₁₀{suffix_u})"
            if opts.bayesFactorType == "LogBF10"
            else (f"BF₀₁{suffix_u}" if opts.bayesFactorType == "BF01" else f"BF₁₀{suffix_u}")
        )
        for factor_name in opts.postHocTerms:
            with report.optional(
                f"post_hoc/{factor_name}",
                title=f"Post Hoc Comparisons — {jg.decode_label(factor_name)}",
            ):
                ph_keep_bs = [factor_name] if factor_name in opts.betweenSubjectFactors else []
                ph_sub, ph_bs, ph_covs = _narrow_rm_view_if_complete(
                    data,
                    sub,
                    opts.repeatedMeasuresCells,
                    opts.betweenSubjectFactors,
                    opts.covariates,
                    ph_keep_bs,
                    [],
                )
                ph_rows_raw = compute_rm_post_hoc(
                    ph_sub,
                    opts.repeatedMeasuresFactors,
                    opts.repeatedMeasuresCells,
                    ph_bs,
                    ph_covs,
                    factor_name,
                    opts.postHocNullControl,
                )
                jbayes.emit_westfall_post_hoc_table(
                    report,
                    f"post_hoc/{factor_name}",
                    f"Post Hoc Comparisons — {jg.decode_label(factor_name)}",
                    ph_rows_raw,
                    bf_type=opts.bayesFactorType,
                    null_control=opts.postHocNullControl,
                    footnote_id=f"fn_ph_{factor_name}",
                )
    # ── 6. Descriptives Table ───────────────────────────────────────────────
    if opts.descriptives and cell_summary_df is not None:
        group_cols = [f.name for f in opts.repeatedMeasuresFactors] + list(opts.betweenSubjectFactors)
        pooled = _pool_cell_summary(cell_summary_df, group_cols)
        alpha = 1.0 - opts.credibleInterval
        ci_over = f"{ci_pct}% Credible Interval"
        d_cols = [
            jasp.TableColumn(
                key=f"f_{i}",
                label=jg.decode_label(c),
                type="string",
                combineAbove=(i < len(group_cols) - 1),
            )
            for i, c in enumerate(group_cols)
        ] + [
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="n", label="N", type="int"),
            jasp.TableColumn(key="ci_lo", label="Lower", overtitle=ci_over, type="number"),
            jasp.TableColumn(key="ci_hi", label="Upper", overtitle=ci_over, type="number"),
        ]
        d_rows: list[dict[str, Any]] = []
        for r in pooled:
            n = int(r["n"])
            mean = float(r["mean"])
            sd = float(r["sd"]) if r["sd"] is not None else 0.0
            se = sd / math.sqrt(n) if n > 0 else 0.0
            half = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1)) * se if n > 1 else 0.0
            row = {f"f_{i}": str(r[c]) for i, c in enumerate(group_cols)}
            row.update(
                {
                    "mean": mean,
                    "sd": sd,
                    "n": n,
                    "ci_lo": mean - half,
                    "ci_hi": mean + half,
                }
            )
            d_rows.append(row)

        report.table(
            "descriptives",
            "Descriptives",
            columns=d_cols,
            rows=d_rows,
        )

    # ── 7. Descriptives Plots ───────────────────────────────────────────────
    if opts.descriptivePlotHorizontalAxis and cell_summary_df is not None:
        x_f = opts.descriptivePlotHorizontalAxis
        l_f = opts.descriptivePlotSeparateLines
        p_f = opts.descriptivePlotSeparatePlot
        desc_y_lbl = opts.descriptivePlotYAxisLabel or "Dependent"
        if x_f in cell_summary_df.columns:
            if p_f and p_f in cell_summary_df.columns and p_f not in (x_f, l_f):
                for p_lvl in cell_summary_df.get_column(p_f).unique(maintain_order=True).to_list():
                    sub_df = cell_summary_df.filter(pl.col(p_f) == p_lvl)
                    chart = _build_factorial_descriptives_chart(
                        sub_df,
                        x_f,
                        l_f if l_f in sub_df.columns else "",
                        opts.descriptivePlotCi,
                        opts.descriptivePlotCiLevel,
                        opts.descriptivePlotYAxisLabel,
                    )
                    report.plot(
                        f"plots/descriptives/{p_f}_{p_lvl}",
                        f"Descriptives Plot — {desc_y_lbl} ({jg.decode_label(p_f)}: {p_lvl})",
                        chart,
                        width=480,
                        height=320,
                    )
            else:
                chart = _build_factorial_descriptives_chart(
                    cell_summary_df,
                    x_f,
                    l_f if l_f in cell_summary_df.columns else "",
                    opts.descriptivePlotCi,
                    opts.descriptivePlotCiLevel,
                    opts.descriptivePlotYAxisLabel,
                )
                report.plot(
                    "plots/descriptives",
                    f"Descriptives Plot — {desc_y_lbl}",
                    chart,
                    width=480,
                    height=320,
                )

    # ── 8. Bar Plots ────────────────────────────────────────────────────────
    if opts.barPlotHorizontalAxis and cell_summary_df is not None:
        bx = opts.barPlotHorizontalAxis
        bp = opts.barPlotSeparatePlots
        if bx in cell_summary_df.columns:
            slices: list[tuple[str, str, pl.DataFrame]] = []
            if bp and bp in cell_summary_df.columns and bp != bx:
                for p_lvl in cell_summary_df.get_column(bp).unique(maintain_order=True).to_list():
                    slices.append(
                        (
                            f"plots/bar/{bp}_{p_lvl}",
                            f"Bar Plot — {jg.decode_label(bp)}: {p_lvl}",
                            cell_summary_df.filter(pl.col(bp) == p_lvl),
                        )
                    )
            else:
                slices.append(("plots/bar", "Bar Plot", cell_summary_df))

            alpha = 1.0 - opts.barPlotCiInterval
            ci_lbl = (
                f"{int(round(opts.barPlotCiInterval * 100))}% CI"
                if opts.barPlotErrorBarType == "ci"
                else "± 1 SE"
            )
            for pid, ptitle, sdf in slices:
                pooled_bar = _pool_cell_summary(sdf, [bx])
                grps, means, los, his = [], [], [], []
                for r in pooled_bar:
                    n = int(r["n"])
                    m = float(r["mean"])
                    sd = float(r["sd"]) if r["sd"] is not None else 0.0
                    se = sd / math.sqrt(n) if n > 0 else 0.0
                    half = (
                        float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1)) * se
                        if (opts.barPlotErrorBarType == "ci" and n > 1)
                        else se
                    )
                    grps.append(str(r[bx]))
                    means.append(m)
                    los.append(m - half)
                    his.append(m + half)
                chart = jg.bar_plot(
                    grps,
                    means,
                    ci_lower=los if opts.barPlotErrorBars else None,
                    ci_upper=his if opts.barPlotErrorBars else None,
                    group_label=bx,
                    value_label=opts.labelYAxisTwo or "Dependent",
                    interval_label=ci_lbl if opts.barPlotErrorBars else "",
                    fix_zero=opts.barPlotHorizontalZeroFix,
                    width=440,
                    height=300,
                )
                report.plot(pid, ptitle, chart, width=440, height=300)

    # ── 9. Raincloud Plots ──────────────────────────────────────────────────
    if opts.rainCloudHorizontalAxis:
        with report.optional("plots/raincloud", title="Raincloud Plot"):
            slices_rc = prepare_rm_raincloud_slices(
                sub,
                opts.repeatedMeasuresFactors,
                opts.repeatedMeasuresCells,
                opts.betweenSubjectFactors,
                opts.covariates,
                opts.rainCloudHorizontalAxis,
                opts.rainCloudSeparatePlots,
            )
            for pid, ptitle, groups_list, y_vals, row_ids in slices_rc:
                chart = jg.raincloud(
                    groups_list,
                    y_vals,
                    row_ids=row_ids,
                    group_label=opts.rainCloudHorizontalAxis,
                    value_label=opts.rainCloudYAxisLabel or "Dependent",
                    horizontal=opts.rainCloudHorizontalDisplay,
                    width=480,
                    height=320,
                )
                report.plot(pid, ptitle, chart, width=480, height=320)

    return report
