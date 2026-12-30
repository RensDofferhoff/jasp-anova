"""Shared QML coercion, linear-model design/SS/contrast primitives, effect sizes, and Vega-Lite v6 plots."""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

INTERACTION_SEP = " ✻ "


# ── Domain-Specific QML Coercion Helpers ─────────────────────────────────────


class TermSpec(BaseModel):
    components: list[str]
    isNuisance: bool = False


class ContrastSpec(BaseModel):
    variable: jasp.QmlVars = Field(default_factory=list)
    contrast: str = "none"


class RMFactorSpec(BaseModel):
    name: str
    levels: list[str]


class CustomPriorItem(BaseModel):
    components: list[str]
    inclusionProbability: float = 0.5
    scaleFixedEffects: float = 0.5


def coerce_any_list(raw: Any) -> list[Any]:
    val = jasp.qml.unwrap_qml(raw)
    if val is None or val == "":
        return []
    return list(val) if isinstance(val, (list, tuple)) else [val]


def coerce_model_terms(raw: Any) -> list[dict[str, Any]]:
    val = jasp.qml.unwrap_qml(raw)
    if not val:
        return []
    out: list[dict[str, Any]] = []
    if isinstance(val, str):
        return [{"components": [val], "isNuisance": False}]
    if isinstance(val, list):
        for item in val:
            if isinstance(item, TermSpec):
                if item.components:
                    out.append(item.model_dump())
            elif isinstance(item, dict):
                comps = jasp.qml.coerce_str_list(
                    item.get("components")
                    if "components" in item
                    else item.get("variable")
                )
                if comps:
                    out.append(
                        {
                            "components": comps,
                            "isNuisance": bool(item.get("isNuisance", False)),
                        }
                    )
            else:
                comps = jasp.qml.coerce_str_list(item)
                if comps:
                    out.append({"components": comps, "isNuisance": False})
    return out


def default_model_terms(
    factors: list[str],
    covariates: list[str] | None = None,
    *,
    include_interactions: bool = True,
) -> list[TermSpec]:
    facs = [f for f in factors if f]
    covs = [c for c in (covariates or []) if c]
    terms: list[TermSpec] = []
    if facs:
        max_ord = len(facs) if include_interactions else 1
        for k in range(1, max_ord + 1):
            for comb in itertools.combinations(facs, k):
                terms.append(TermSpec(components=list(comb), isNuisance=False))
    for cv in covs:
        terms.append(TermSpec(components=[cv], isNuisance=False))
    return terms


def coerce_term_list(raw: Any) -> list[list[str]]:
    val = jasp.qml.unwrap_qml(raw)
    if not val:
        return []
    out: list[list[str]] = []
    if isinstance(val, str):
        return [[val]]
    if isinstance(val, list):
        for el in val:
            if isinstance(el, dict):
                v = jasp.qml.coerce_str_list(
                    el.get("components") if "components" in el else el.get("variable")
                )
            else:
                v = jasp.qml.coerce_str_list(el)
            if v:
                out.append(v)
    return out


def coerce_contrasts(raw: Any) -> list[dict[str, Any]]:
    val = jasp.qml.unwrap_qml(raw)
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for el in val:
        if isinstance(el, ContrastSpec):
            if el.variable and el.contrast != "none":
                out.append(el.model_dump())
            continue
        if not isinstance(el, dict):
            continue
        var = jasp.qml.coerce_str_list(el.get("variable", ""))
        ct = str(el.get("contrast", "none") or "none")
        if var and ct != "none":
            out.append({"variable": var, "contrast": ct})
    return out


def coerce_rm_factors(raw: Any) -> list[dict[str, Any]]:
    val = jasp.qml.unwrap_qml(raw)
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for el in val:
        if isinstance(el, RMFactorSpec):
            if el.name:
                out.append(el.model_dump())
            continue
        if not isinstance(el, dict):
            continue
        name = str(el.get("name") or "")
        lvls = [str(x) for x in (el.get("levels") or []) if str(x)]
        if name:
            out.append({"name": name, "levels": lvls})
    return out


def coerce_rm_cells(raw: Any) -> list[str]:
    val = jasp.qml.unwrap_qml(raw)
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        return [str(jasp.qml.unwrap_qml(x) or "") for x in val]
    return []


def coerce_custom_prior_spec(raw: Any) -> list[dict[str, Any]]:
    val = jasp.qml.unwrap_qml(raw) or []
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for item in val:
        if isinstance(item, CustomPriorItem):
            if item.components:
                out.append(item.model_dump())
            continue
        if isinstance(item, dict):
            comps = jasp.qml.coerce_str_list(item.get("components"))
            if comps:
                out.append(
                    {
                        "components": comps,
                        "inclusionProbability": float(item.get("inclusionProbability", 0.5)),
                        "scaleFixedEffects": float(item.get("scaleFixedEffects", 0.5)),
                    }
                )
    return out


_MODEL_PRIOR_MAP: dict[str, str] = {
    "uniform": "uniform",
    "betabinomial": "betaBinomial",
    "beta-binomial": "betaBinomial",
    "beta_binomial": "betaBinomial",
    "wilson": "Wilson",
    "castillo": "Castillo",
    "bernoulli": "Bernoulli",
    "custom": "custom",
}


def normalize_model_prior(val: Any) -> Any:
    if isinstance(val, str):
        return _MODEL_PRIOR_MAP.get(val.lower(), val)
    return val


# ── Formatting & Label Safety Helpers ────────────────────────────────────────


# `vovk_sellke_mpr`, `safe_exp`, `logsumexp`, and BMA helpers are re-exported from `jasp_bayes` below.


def build_display_map(data: jasp.Dataset, cols: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in cols:
        if not c:
            continue
        try:
            out[c] = data.display_name(c)
        except Exception:
            out[c] = jg.decode_label(c)
    return out


def term_key(comps: list[str]) -> str:
    return ":".join(comps)


def term_key_canon(comps: list[str] | str) -> str:
    if isinstance(comps, str):
        parts = [p.strip() for p in comps.split(":") if p.strip()]
    else:
        parts = [str(p).strip() for p in comps if str(p).strip()]
    return ":".join(sorted(parts))


def term_display_str(comps: list[str], display_map: dict[str, str] | None = None) -> str:
    return jasp.format_term_display(
        comps,
        lambda c: (display_map.get(c) if display_map else None) or jg.decode_label(c),
        sep=INTERACTION_SEP,
    )


def clean_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", jasp.slug_node_id(str(text))).strip("_") or "plot"


def sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert non-finite float values to None for strict RFC 8259 JSON serialization."""
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            out[k] = fv if math.isfinite(fv) else None
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


# ── Linear Model Contrast Matrices & QR Projection Helpers ───────────────────


def sum_contrast_matrix(n_levels: int) -> np.ndarray:
    """R `contr.sum(n_levels)` matrix of shape (n_levels, n_levels - 1)."""
    if n_levels < 2:
        return np.zeros((n_levels, 0), dtype=np.float64)
    mat = np.zeros((n_levels, n_levels - 1), dtype=np.float64)
    for i in range(n_levels - 1):
        mat[i, i] = 1.0
    mat[n_levels - 1, :] = -1.0
    return mat


def helmert_contrast_matrix(n_levels: int) -> np.ndarray:
    """Unnormalized R `contr.helmert(n_levels)` of shape (n_levels, n_levels - 1)."""
    if n_levels < 2:
        return np.zeros((n_levels, 0), dtype=np.float64)
    mat = np.zeros((n_levels, n_levels - 1), dtype=np.float64)
    for j in range(n_levels - 1):
        mat[: j + 1, j] = -1.0
        mat[j + 1, j] = float(j + 1)
    return mat


def poly_contrast_matrix(n_levels: int) -> np.ndarray:
    """Orthogonal polynomial contrast matrix matching R `contr.poly(n_levels)`."""
    if n_levels < 2:
        return np.zeros((n_levels, 0), dtype=np.float64)
    x = np.arange(1, n_levels + 1, dtype=np.float64)
    x = x - np.mean(x)
    V = np.column_stack([x**d for d in range(n_levels)])
    Q, _ = np.linalg.qr(V)
    # Orient signs so first non-zero/slope entries match R contr.poly
    cols: list[np.ndarray] = []
    for d in range(1, n_levels):
        v = Q[:, d].copy()
        # Standard R contr.poly has positive last element for odd/even degrees
        if v[-1] < 0:
            v = -v
        cols.append(v)
    return np.column_stack(cols)


def build_contrast_matrix(
    levels: list[str], contrast_type: str
) -> tuple[np.ndarray, list[str]] | None:
    """Build contrast weight matrix (k x (k-1)) and labels matching Classic JASP."""
    k = len(levels)
    if k < 2:
        return None
    if contrast_type == "deviation":
        mat = np.full((k, k - 1), -1.0 / k, dtype=np.float64)
        for i in range(1, k):
            mat[i, i - 1] = (k - 1.0) / k
        grand_lbl = ", ".join(levels)
        names = [f"{lv} - {grand_lbl}" for lv in levels[1:]]
    elif contrast_type == "simple":
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for i in range(k - 1):
            mat[0, i] = -1.0
            mat[i + 1, i] = 1.0
        names = [f"{lv} - {levels[0]}" for lv in levels[1:]]
    elif contrast_type == "Helmert":
        h = helmert_contrast_matrix(k)
        h = h / np.max(np.abs(h), axis=0, keepdims=True)
        mat = np.flip(h).copy()
        names = [f"{levels[i]} - {', '.join(levels[i + 1:])}" for i in range(k - 1)]
    elif contrast_type == "repeated":
        mat = np.zeros((k, k - 1), dtype=np.float64)
        for i in range(k - 1):
            mat[i, i] = 1.0
            mat[i + 1, i] = -1.0
        names = [f"{levels[i]} - {levels[i + 1]}" for i in range(k - 1)]
    elif contrast_type == "difference":
        h = helmert_contrast_matrix(k)
        mat = h / np.max(np.abs(h), axis=0, keepdims=True)
        names = [f"{levels[i + 1]} - {', '.join(levels[: i + 1])}" for i in range(k - 1)]
    elif contrast_type == "polynomial":
        mat = poly_contrast_matrix(k)
        poly_names = [
            "linear",
            "quadratic",
            "cubic",
            "quartic",
            "quintic",
            "sextic",
            "septic",
            "octic",
        ]
        names = [
            poly_names[i] if i < len(poly_names) else f"degree {i + 1} polynomial"
            for i in range(mat.shape[1])
        ]
    else:
        return None
    return mat, names


def factor_level_orders(df: pl.DataFrame, factor_cols: list[str]) -> dict[str, list[str]]:
    """Canonical JASP factor level order preserving Arrow `pl.Enum` & numeric order."""
    return {
        f: jasp.factor_levels(df.get_column(f))
        for f in factor_cols
    }


def encode_term_columns(
    n_rows: int,
    factor_codes: dict[str, np.ndarray],
    factor_levels: dict[str, list[str]],
    covariate_vecs: dict[str, np.ndarray],
    term: list[str],
    *,
    present_terms_canon: set[str] | None = None,
) -> np.ndarray:
    """Build design-matrix columns for a single model term using R `contr.sum` hierarchy rules."""
    comp_mats: list[np.ndarray] = []
    fac_in_term = [c for c in term if c in factor_codes]
    for comp in term:
        if comp in covariate_vecs:
            comp_mats.append(covariate_vecs[comp][:, None])
        elif comp in factor_codes:
            lvls = factor_levels[comp]
            k = len(lvls)
            codes = factor_codes[comp]
            # Use full indicator encoding for `comp` only when its marginal lower-order
            # term (dropping `comp` from the factor subset of `term`) is absent.
            use_sum = True
            if present_terms_canon is not None and len(fac_in_term) > 1:
                other_facs = [f for f in fac_in_term if f != comp]
                if term_key_canon(other_facs) not in present_terms_canon:
                    use_sum = False
            if use_sum:
                cmat = sum_contrast_matrix(k)
                comp_mats.append(cmat[codes])
            else:
                comp_mats.append(np.eye(k, dtype=np.float64)[codes])

    if not comp_mats:
        return np.zeros((n_rows, 0), dtype=np.float64)

    cur = comp_mats[0]
    for nxt in comp_mats[1:]:
        # Column-wise Khatri-Rao product preserving R interaction column order
        cur = np.column_stack(
            [cur[:, i] * nxt[:, j] for j in range(nxt.shape[1]) for i in range(cur.shape[1])]
        )
    return cur


def build_design_matrix(
    df: pl.DataFrame,
    factor_cols: list[str],
    cov_cols: list[str],
    term_comps: list[list[str]],
    *,
    factor_levels: dict[str, list[str]] | None = None,
    include_intercept: bool = True,
) -> tuple[np.ndarray, list[list[int]], dict[str, list[str]]]:
    """Assemble full design matrix `X` and per-term column indices matching `contr.sum`."""
    n = df.height
    if factor_levels is None:
        factor_levels = factor_level_orders(df, factor_cols)

    factor_codes: dict[str, np.ndarray] = {}
    for f in factor_cols:
        s = df.get_column(f).cast(pl.String)
        factor_codes[f] = (
            s.cast(pl.Enum(factor_levels[f]))
            .to_physical()
            .cast(pl.Int64)
            .to_numpy()
        )

    cov_vecs: dict[str, np.ndarray] = {
        c: np.asarray(df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for c in cov_cols
    }

    present_canon = {term_key_canon(t) for t in term_comps}
    cols: list[np.ndarray] = []
    term_col_indices: list[list[int]] = []
    col_cursor = 0

    if include_intercept:
        cols.append(np.ones((n, 1), dtype=np.float64))
        col_cursor = 1

    for t in term_comps:
        mat = encode_term_columns(
            n,
            factor_codes,
            factor_levels,
            cov_vecs,
            t,
            present_terms_canon=present_canon,
        )
        w = mat.shape[1]
        idxs = list(range(col_cursor, col_cursor + w))
        term_col_indices.append(idxs)
        if w > 0:
            cols.append(mat)
            col_cursor += w

    X = np.hstack(cols) if cols else np.zeros((n, 0), dtype=np.float64)
    return X, term_col_indices, factor_levels


def safe_std(arr: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-invariant standard deviation avoiding overflow on 1e200 and underflow on 1e-200."""
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    if n <= ddof or not bool(np.all(np.isfinite(a))):
        return float("nan")
    if bool(np.all(a == a[0])):
        return 0.0
    mu = float(np.mean(a))
    if not math.isfinite(mu):
        s_abs = float(np.max(np.abs(a)))
        if s_abs == 0.0 or not math.isfinite(s_abs):
            return float("nan")
        mu = float(np.mean(a / s_abs)) * s_abs
    d = a - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return 0.0
    if not math.isfinite(scale):
        return float("nan")
    ds = d / scale
    return float(scale * math.sqrt(float(np.dot(ds, ds)) / float(n - ddof)))


def safe_var(arr: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-safe sample variance."""
    sd = safe_std(arr, ddof=ddof)
    if not math.isfinite(sd):
        return float("nan")
    with np.errstate(over="ignore"):
        return float(np.float64(sd) ** 2)


def orth_basis(X: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Rank-revealing orthonormal column basis `Q` for `range(X)` via column-scaled SVD."""
    if X.size == 0 or X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    col_scales = np.max(np.abs(X), axis=0)
    nz = col_scales > 0.0
    if not np.any(nz):
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    Xs = X[:, nz] / col_scales[nz][None, :]
    U, s, _ = np.linalg.svd(Xs, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    rank = int(np.sum(s > max(Xs.shape) * np.finfo(np.float64).eps * s[0] + tol * s[0] * 1e-2))
    return U[:, :rank]


def proj_ss_and_rank(X: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Return `(||P_X y||^2, rank(X))` robustly for any column subset and response scale."""
    Q = orth_basis(X)
    if Q.shape[1] == 0:
        return 0.0, 0
    y_scale = float(np.max(np.abs(y))) if y.size else 0.0
    if y_scale == 0.0 or not math.isfinite(y_scale):
        return 0.0, int(Q.shape[1])
    proj = Q.T @ (y / y_scale)
    ss_s = float(np.sum(proj * proj))
    with np.errstate(over="ignore"):
        ss = float(np.float64(ss_s) * (np.float64(y_scale) ** 2))
    return ss, int(Q.shape[1])


# ── Effect Sizes & Noncentral-F Confidence Intervals ─────────────────────────


def _solve_ncp_f(f_val: float, df1: float, df2: float, target_cdf: float) -> float:
    if not (math.isfinite(f_val) and math.isfinite(df1) and math.isfinite(df2)):
        return float("nan")
    if f_val <= 0.0 or df1 <= 0.0 or df2 <= 0.0:
        return 0.0
    if float(stats.f.cdf(f_val, df1, df2)) <= target_cdf:
        return 0.0
    hi = min(max(f_val * df1 * 2.0, 10.0), 1e7)
    val_hi = float(special.ncfdtr(df1, df2, hi, f_val))
    while math.isfinite(val_hi) and val_hi > target_cdf and hi < 1e7:
        hi = min(hi * 2.0, 1e7)
        val_hi = float(special.ncfdtr(df1, df2, hi, f_val))
    if not math.isfinite(val_hi):
        return float("nan")
    if val_hi > target_cdf:
        return hi
    try:
        return float(
            optimize.brentq(
                lambda nc: float(special.ncfdtr(df1, df2, nc, f_val)) - target_cdf,
                0.0,
                hi,
                xtol=1e-11,
            )
        )
    except ValueError:
        return float("nan")


def eta_ci_from_es(
    es_val: float, df1: float, df2: float, ci_level: float = 0.95
) -> tuple[float, float]:
    """Exact MBESS / R `effectsize::F_to_eta2` two-sided CI via noncentral F inversion."""
    if not (math.isfinite(es_val) and math.isfinite(df1) and math.isfinite(df2)):
        return float("nan"), float("nan")
    if df1 <= 0.0 or df2 <= 0.0:
        return float("nan"), float("nan")
    es_clamped = max(0.0, min(float(es_val), 1.0 - 1e-15))
    f_eff = (es_clamped / df1) / ((1.0 - es_clamped) / df2) if es_clamped > 0.0 else 0.0
    alpha = 1.0 - ci_level
    ncp_lo = _solve_ncp_f(f_eff, df1, df2, 1.0 - alpha / 2.0)
    ncp_hi = _solve_ncp_f(f_eff, df1, df2, alpha / 2.0)
    lo = ncp_lo / (ncp_lo + df2) if math.isfinite(ncp_lo) else float("nan")
    hi = ncp_hi / (ncp_hi + df2) if math.isfinite(ncp_hi) else float("nan")
    return lo, hi


def partial_eta_ci_from_f(
    f_val: float, df1: float, df2: float, ci_level: float = 0.95
) -> tuple[float, float]:
    if not (math.isfinite(f_val) and df1 > 0.0 and df2 > 0.0):
        return float("nan"), float("nan")
    p_eta = (f_val * df1) / (f_val * df1 + df2)
    return eta_ci_from_es(p_eta, df1, df2, ci_level=ci_level)


def partial_omega_ci_from_f(
    f_val: float, df1: float, df2: float, ci_level: float = 0.95
) -> tuple[float, float]:
    if not (math.isfinite(f_val) and df1 > 0.0 and df2 > 0.0):
        return float("nan"), float("nan")
    p_omg = max(0.0, ((f_val - 1.0) * df1) / (f_val * df1 + df2 + 1.0))
    return eta_ci_from_es(p_omg, df1, df2, ci_level=ci_level)


def dunnett_two_sided_p_and_crit(
    t_vals: np.ndarray,
    corr_mat: np.ndarray,
    df: float,
    ci_level: float = 0.95,
) -> tuple[np.ndarray, float]:
    """Deterministic two-sided Dunnett p-values and simultaneous CI critical value."""
    m = int(len(t_vals))
    if m <= 0 or not math.isfinite(df) or df <= 0.0:
        return np.full(m, float("nan")), float("nan")
    if m == 1:
        p = 2.0 * float(stats.t.sf(abs(float(t_vals[0])), df=df))
        crit = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=df))
        return np.array([p], dtype=np.float64), crit

    # Extract best rank-1 factor approximation R ~ diag(1 - lambda^2) + lambda * lambda^T
    # (exact when comparisons share one common control variance!)
    vals, vecs = np.linalg.eigh(corr_mat)
    top_val = max(float(vals[-1]) - 1.0, 0.0)
    lam_raw = np.abs(vecs[:, -1]) * math.sqrt(max(float(vals[-1]), 0.0))
    # Solve R_ij = lam_i * lam_j off-diagonal via geometric mean of off-diags when positive
    off_prod = np.maximum(corr_mat, 0.0)
    if m >= 2:
        # Rank-1 log least squares on upper triangle off-diagonals
        rows_a: list[np.ndarray] = []
        rhs_b: list[float] = []
        for i in range(m):
            for j in range(i + 1, m):
                r_ij = float(off_prod[i, j])
                if r_ij > 1e-8:
                    row = np.zeros(m, dtype=np.float64)
                    row[i] = 1.0
                    row[j] = 1.0
                    rows_a.append(row)
                    rhs_b.append(math.log(min(r_ij, 0.9999)))
        if rows_a and m >= 3:
            A = np.vstack(rows_a)
            sol, *_ = np.linalg.lstsq(A, np.array(rhs_b), rcond=None)
            lam = np.clip(np.exp(sol), 0.0, 0.999)
        else:
            r01 = max(float(off_prod[0, 1]), 0.0)
            lam = np.full(m, math.sqrt(min(r01, 0.999)), dtype=np.float64)
    else:
        lam = np.clip(lam_raw, 0.0, 0.999)
    denom = np.sqrt(np.maximum(1.0 - lam * lam, 1e-8))

    # 2D Gauss-Legendre quadrature over (z0 in [-8, 8], u in [0, 1] -> chi via chi_df)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
    z0_grid = gh_x * math.sqrt(2.0)  # z0 ~ N(0, 1)
    z0_w = gh_w / math.sqrt(math.pi)

    # Integrate s = sqrt(chi2_df / df) via Gauss-Legendre over quantile q in (0, 1)
    gl_x, gl_w = np.polynomial.legendre.leggauss(32)
    q_grid = 0.5 * (gl_x + 1.0)
    q_w = 0.5 * gl_w
    s_grid = np.sqrt(stats.chi2.ppf(np.clip(q_grid, 1e-12, 1.0 - 1e-12), df=df) / df)

    def _cdf_equicord(c: float) -> float:
        if not math.isfinite(c) or c <= 0.0:
            return 0.0
        if c > 50.0:
            return 1.0
        # Shape: (n_s, n_z0, m)
        cs = (c * s_grid)[:, None, None]
        lz = (lam[None, None, :] * z0_grid[None, :, None])
        hi = (cs + lz) / denom[None, None, :]
        lo = (-cs + lz) / denom[None, None, :]
        prob_z = np.prod(special.ndtr(hi) - special.ndtr(lo), axis=2)  # (n_s, n_z0)
        inner = prob_z @ z0_w
        return float(np.dot(q_w, inner))

    p_vals = np.array(
        [max(0.0, min(1.0, 1.0 - _cdf_equicord(abs(float(tv))))) for tv in t_vals],
        dtype=np.float64,
    )
    crit = float(
        optimize.brentq(
            lambda c: _cdf_equicord(c) - ci_level,
            0.0,
            max(15.0, float(stats.t.ppf(1.0 - (1.0 - ci_level) / (2.0 * m), df=df)) * 1.5),
            xtol=1e-7,
        )
    )
    return p_vals, crit


def adjust_pvalues(p_raw: np.ndarray, method: str) -> np.ndarray:
    """Multiple-testing p-value adjustment matching R `stats::p.adjust` / `emmeans`."""
    p = np.asarray(p_raw, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p.copy()
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method == "sidak":
        return 1.0 - np.power(np.maximum(1.0 - np.minimum(p, 1.0), 0.0), m)
    if method == "holm":
        order = np.argsort(p, kind="mergesort")
        adj_sorted = np.empty(m, dtype=np.float64)
        running_max = 0.0
        for rank_idx, orig_idx in enumerate(order):
            val = min((m - rank_idx) * p[orig_idx], 1.0)
            running_max = max(running_max, val)
            adj_sorted[rank_idx] = running_max
        out = np.empty(m, dtype=np.float64)
        out[order] = adj_sorted
        return out
    if method == "fdr":
        order = np.argsort(p, kind="mergesort")
        adj_sorted = np.empty(m, dtype=np.float64)
        running_min = 1.0
        for rank_idx in range(m - 1, -1, -1):
            orig_idx = order[rank_idx]
            val = min((m / float(rank_idx + 1)) * p[orig_idx], 1.0)
            running_min = min(running_min, val)
            adj_sorted[rank_idx] = running_min
        out = np.empty(m, dtype=np.float64)
        out[order] = adj_sorted
        return out
    return p.copy()


def compact_letter_display(
    levels: list[str],
    pair_indices: list[tuple[int, int]],
    p_vals: np.ndarray,
    alpha: float = 0.05,
) -> list[dict[str, str]]:
    """Piepho (2004) greedy insert-and-absorb compact letter display (CLD)."""
    k = len(levels)
    if k == 0:
        return []
    sig = np.zeros((k, k), dtype=bool)
    for (i, j), pv in zip(pair_indices, p_vals):
        if math.isfinite(float(pv)) and float(pv) < alpha:
            sig[i, j] = True
            sig[j, i] = True

    groups: list[set[int]] = [set(range(k))]
    for i in range(k):
        for j in range(i + 1, k):
            if not sig[i, j]:
                continue
            new_groups: list[set[int]] = []
            for g in groups:
                if i in g and j in g:
                    new_groups.append(g - {i})
                    new_groups.append(g - {j})
                else:
                    new_groups.append(g)
            # Remove subsets of another group
            dedup: list[set[int]] = []
            for g in sorted(new_groups, key=len, reverse=True):
                if not any(g <= prev for prev in dedup):
                    dedup.append(g)
            groups = dedup

    letters = "abcdefghijklmnopqrstuvwxyz"
    rows: list[dict[str, str]] = []
    for idx, lv in enumerate(levels):
        lbl = "".join(
            letters[g_i] if g_i < len(letters) else f"g{g_i}"
            for g_i, g in enumerate(groups)
            if idx in g
        )
        rows.append({"level": lv, "letter": lbl})
    return rows


# ── Grouped Descriptives & Shared Plots ──────────────────────────────────────


def compute_grouped_descriptives(
    y: np.ndarray,
    fac_df: pl.DataFrame,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    *,
    ci_level: float = 0.95,
) -> list[dict[str, Any]]:
    """Compute grouped (n, mean, sd, se, cv, ci_lo, ci_hi) preserving Classic cell ordering."""
    if not factor_cols:
        yv = y[np.isfinite(y)]
        n = int(len(yv))
        if n == 0:
            return []
        mean = float(np.mean(yv))
        sd = safe_std(yv, ddof=1) if n > 1 else float("nan")
        se = sd / math.sqrt(n) if n > 1 else float("nan")
        tc = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=n - 1)) if n > 1 else float("nan")
        return [
            {
                "n": n,
                "mean": mean,
                "sd": sd,
                "se": se,
                "cv": sd / mean if (n > 1 and mean != 0.0) else float("nan"),
                "ci_lo": mean - tc * se if math.isfinite(tc) else float("nan"),
                "ci_hi": mean + tc * se if math.isfinite(tc) else float("nan"),
            }
        ]

    # Single vectorized Polars aggregation -> O(N) then reorder by Classic Cartesian product
    # Scale y to O(1) before Polars `.std(ddof=1)` so 1e200 / 1e-200 never overflow or underflow.
    y_fin = y[np.isfinite(y)]
    y_scale = float(np.max(np.abs(y_fin))) if y_fin.size else 1.0
    if not (math.isfinite(y_scale) and y_scale > 0.0):
        y_scale = 1.0
    y_s = y / y_scale
    agg_df = (
        fac_df.select([pl.col(c).cast(pl.String) for c in factor_cols])
        .with_columns(
            pl.Series("__y", y, dtype=pl.Float64),
            pl.Series("__ys", y_s, dtype=pl.Float64),
        )
        .filter(pl.col("__y").is_finite())
        .group_by(factor_cols, maintain_order=False)
        .agg(
            n=pl.len(),
            mean=pl.col("__y").mean(),
            sd_s=pl.col("__ys").std(ddof=1),
        )
    )
    lookup: dict[tuple[str, ...], dict[str, Any]] = {}
    for r in agg_df.iter_rows(named=True):
        key = tuple(str(r[c]) for c in factor_cols)
        lookup[key] = r

    rows: list[dict[str, Any]] = []
    for combo in itertools.product(*(factor_levels[c] for c in factor_cols)):
        rec = lookup.get(combo)
        if rec is None:
            continue
        n = int(rec["n"])
        mean = float(rec["mean"])
        sd = float(rec["sd_s"]) * y_scale if rec["sd_s"] is not None else float("nan")
        se = sd / math.sqrt(n) if (n > 1 and math.isfinite(sd)) else float("nan")
        tc = float(stats.t.ppf(0.5 + 0.5 * ci_level, df=n - 1)) if n > 1 else float("nan")
        item: dict[str, Any] = {c: lv for c, lv in zip(factor_cols, combo)}
        item["n"] = n
        item["mean"] = mean
        item["sd"] = sd
        item["se"] = se
        item["cv"] = sd / mean if (math.isfinite(sd) and mean != 0.0) else float("nan")
        item["ci_lo"] = mean - tc * se if (math.isfinite(tc) and math.isfinite(se)) else float("nan")
        item["ci_hi"] = mean + tc * se if (math.isfinite(tc) and math.isfinite(se)) else float("nan")
        rows.append(item)
    return rows


def _build_multi_series_descriptives_chart(
    rows: list[dict[str, Any]],
    x_col: str,
    lines_col: str,
    x_order: list[str],
    lines_order: list[str],
    x_label: str,
    lines_label: str,
    y_label: str,
    *,
    show_err: bool,
    err_type: str,
    ci_level: float,
    width: int = 460,
    height: int = 300,
) -> alt.LayerChart:
    """Theme-free Vega-Lite v6 multi-series interval plot via `jasp_graphs.multi_series_interval`."""
    err_lbl = "SE" if err_type == "se" else f"{int(round(ci_level * 100))}% CI"

    xs: list[str] = []
    ser: list[str] = []
    est: list[float] = []
    los: list[float] = []
    his: list[float] = []
    for r in rows:
        mean = float(r["mean"])
        if not math.isfinite(mean):
            continue
        xs.append(str(r[x_col]))
        ser.append(str(r[lines_col]))
        est.append(mean)
        if show_err:
            if err_type == "se":
                se = float(r["se"]) if math.isfinite(float(r["se"])) else 0.0
                lo, hi = mean - se, mean + se
            else:
                lo = float(r["ci_lo"]) if math.isfinite(float(r["ci_lo"])) else mean
                hi = float(r["ci_hi"]) if math.isfinite(float(r["ci_hi"])) else mean
            los.append(lo)
            his.append(hi)

    return jg.multi_series_interval(
        x=xs,
        estimates=est,
        series=ser,
        ci_lower=los if show_err else None,
        ci_upper=his if show_err else None,
        x_order=[str(v) for v in x_order],
        series_order=[str(v) for v in lines_order],
        x_label=x_label,
        value_label=y_label,
        series_label=lines_label,
        interval_label=err_lbl if show_err else "",
        connect=True,
        width=width,
        height=height,
    )


def emit_anova_common_plots(
    report: jasp.Report,
    y: np.ndarray,
    fac_df: pl.DataFrame,
    factor_levels: dict[str, list[str]],
    rids: list[int] | None,
    y_label: str,
    display_map: dict[str, str],
    *,
    desc_x: str = "",
    desc_lines: str = "",
    desc_sep: str = "",
    desc_ci: bool = False,
    desc_err_type: str = "ci",
    desc_ci_lvl: float = 0.95,
    bar_x: str = "",
    bar_sep: str = "",
    bar_err: bool = False,
    bar_err_type: str = "ci",
    bar_ci_lvl: float = 0.95,
    bar_zero: bool = True,
    bar_y_label: str = "",
    rc_x: str = "",
    rc_sep: str = "",
    rc_horiz: bool = False,
    rc_y_label: str = "",
    qq_plot: bool = False,
    resid_vec: np.ndarray | None = None,
    qq_ci_lvl: float | None = None,
) -> None:
    """Emit Descriptives, Bar, Raincloud, and Residual Q-Q Vega-Lite v6 plots."""

    def _disp(col: str) -> str:
        return display_map.get(col) or jg.decode_label(col)

    def _make_slices(
        sep_col: str, exclude: set[str]
    ) -> list[tuple[str, str, np.ndarray]]:
        if sep_col and sep_col in fac_df.columns and sep_col not in exclude:
            col_arr = fac_df.get_column(sep_col).cast(pl.String).to_numpy()
            lvls = factor_levels.get(sep_col) or sorted(set(col_arr.tolist()))
            sep_lbl = _disp(sep_col)
            out: list[tuple[str, str, np.ndarray]] = []
            for idx, lv in enumerate(lvls, 1):
                mask = col_arr == lv
                if np.any(mask):
                    out.append(
                        (
                            f"_{idx}_{clean_slug(lv)}",
                            f" ({sep_lbl}: {lv})",
                            mask,
                        )
                    )
            return out
        return [("", "", np.ones(len(y), dtype=bool))]

    # 1. Descriptives plots
    if desc_x and desc_x in fac_df.columns:
        has_lines = bool(
            desc_lines and desc_lines in fac_df.columns and desc_lines != desc_x
        )
        use_facs = [desc_x, desc_lines] if has_lines else [desc_x]
        err_lbl = (
            "SE" if desc_err_type == "se" else f"{int(round(desc_ci_lvl * 100))}% CI"
        )
        for suffix, title_suf, mask in _make_slices(desc_sep, set(use_facs)):
            sub_y = y[mask]
            sub_fac = fac_df.filter(pl.Series(mask))
            rows = compute_grouped_descriptives(
                sub_y, sub_fac, use_facs, factor_levels, ci_level=desc_ci_lvl
            )
            if not rows:
                continue
            if not has_lines:
                grps = [str(r[desc_x]) for r in rows]
                est = [float(r["mean"]) for r in rows]
                if desc_ci:
                    lo = [
                        float(r["mean"]) - float(r["se"])
                        if desc_err_type == "se"
                        else float(r["ci_lo"])
                        for r in rows
                    ]
                    hi = [
                        float(r["mean"]) + float(r["se"])
                        if desc_err_type == "se"
                        else float(r["ci_hi"])
                        for r in rows
                    ]
                    lo = [lv if math.isfinite(lv) else e for lv, e in zip(lo, est)]
                    hi = [hv if math.isfinite(hv) else e for hv, e in zip(hi, est)]
                else:
                    lo = list(est)
                    hi = list(est)
                chart = jg.descriptives_interval(
                    groups=grps,
                    estimates=est,
                    ci_lower=lo,
                    ci_upper=hi,
                    group_label=_disp(desc_x),
                    value_label=y_label,
                    interval_label=err_lbl if desc_ci else "",
                    width=440,
                    height=300,
                )
                pw = 460
            else:
                chart = _build_multi_series_descriptives_chart(
                    rows,
                    desc_x,
                    desc_lines,
                    factor_levels[desc_x],
                    factor_levels[desc_lines],
                    _disp(desc_x),
                    _disp(desc_lines),
                    y_label,
                    show_err=desc_ci,
                    err_type=desc_err_type,
                    ci_level=desc_ci_lvl,
                )
                pw = 540
            report.plot(
                f"plots/descriptives{suffix}",
                f"Descriptives Plot \u2014 {y_label}{title_suf}",
                chart,
                width=pw,
                height=320,
            )

    # 2. Bar plots
    if bar_x and bar_x in fac_df.columns:
        bar_ylbl = bar_y_label or y_label
        err_lbl = (
            "± 1 SE"
            if bar_err_type == "se"
            else f"{int(round(bar_ci_lvl * 100))}% CI"
        )
        for suffix, title_suf, mask in _make_slices(bar_sep, {bar_x}):
            rows = compute_grouped_descriptives(
                y[mask],
                fac_df.filter(pl.Series(mask)),
                [bar_x],
                factor_levels,
                ci_level=bar_ci_lvl,
            )
            if not rows:
                continue
            grps = [str(r[bar_x]) for r in rows]
            est = [float(r["mean"]) for r in rows]
            if bar_err:
                lo = [
                    float(r["mean"]) - float(r["se"])
                    if bar_err_type == "se"
                    else float(r["ci_lo"])
                    for r in rows
                ]
                hi = [
                    float(r["mean"]) + float(r["se"])
                    if bar_err_type == "se"
                    else float(r["ci_hi"])
                    for r in rows
                ]
                lo = [lv if math.isfinite(lv) else e for lv, e in zip(lo, est)]
                hi = [hv if math.isfinite(hv) else e for hv, e in zip(hi, est)]
            else:
                lo = hi = None
            chart = jg.bar_plot(
                groups=grps,
                estimates=est,
                ci_lower=lo,
                ci_upper=hi,
                group_label=_disp(bar_x),
                value_label=bar_ylbl,
                interval_label=err_lbl if bar_err else "",
                fix_zero=bar_zero,
                width=440,
                height=300,
            )
            report.plot(
                f"plots/bar{suffix}",
                f"Bar Plot \u2014 {bar_ylbl}{title_suf}",
                chart,
                width=460,
                height=320,
            )

    # 3. Raincloud plots
    if rc_x and rc_x in fac_df.columns:
        rc_ylbl = rc_y_label or y_label
        for suffix, title_suf, mask in _make_slices(rc_sep, {rc_x}):
            if int(np.sum(mask)) < 2:
                continue
            with report.optional(
                f"plots/raincloud{suffix}",
                title=f"Raincloud Plot \u2014 {rc_ylbl}{title_suf}",
            ):
                jasp.check_limit(
                    "observations",
                    int(np.sum(mask)),
                    50_000,
                    step_id="anova_raincloud_plot",
                    title="Raincloud Plot",
                )
                sub_rids = (
                    [int(rids[i]) for i, m in enumerate(mask) if m]
                    if rids is not None and len(rids) == len(y)
                    else None
                )
                grp_vals = (
                    fac_df.filter(pl.Series(mask))
                    .get_column(rc_x)
                    .cast(pl.String)
                    .to_list()
                )
                chart = jg.raincloud(
                    groups=grp_vals,
                    values=y[mask],
                    row_ids=sub_rids,
                    group_label=_disp(rc_x),
                    value_label=rc_ylbl,
                    horizontal=rc_horiz,
                    selectable=sub_rids is not None,
                    width=480,
                    height=320,
                )
                report.plot(
                    f"plots/raincloud{suffix}",
                    f"Raincloud Plot \u2014 {rc_ylbl}{title_suf}",
                    chart,
                    width=480,
                    height=340,
                )

    # 4. Q-Q plot of residuals
    if qq_plot and resid_vec is not None:
        r_arr = np.asarray(resid_vec, dtype=np.float64)
        valid = np.isfinite(r_arr)
        r_clean = r_arr[valid]
        if len(r_clean) >= 3 and safe_std(r_clean, ddof=0) > 0.0:
            with report.optional("plots/qq", title="Q-Q Plot of Residuals"):
                jasp.check_limit(
                    "observations",
                    len(r_clean),
                    100_000,
                    step_id="anova_qq_plot",
                    title="Q-Q Plot of Residuals",
                )
                use_rids = (
                    [int(rids[i]) for i, ok in enumerate(valid) if ok]
                    if rids is not None and len(rids) == len(r_arr)
                    else None
                )
                chart = jg.qq_plot(
                    residuals=r_clean,
                    row_ids=use_rids,
                    y_label="Standardized Residuals",
                    ci_level=qq_ci_lvl,
                    selectable=use_rids is not None,
                    width=440,
                    height=320,
                )
                report.plot(
                    "plots/qq",
                    "Q-Q Plot of Residuals",
                    chart,
                    width=440,
                    height=320,
                )


# ── Exact Follow-up Helpers (eff_size, BCa, Kruskal/Dunn, QQ+CrI) ────────────


def bonferroni_confidence_level(ci_level: float, n_levels: int) -> float:
    """Match R `.computeBonferroniConfidence`: `1 - (1 - ci_level) / choose(n_levels, 2)`."""
    if n_levels < 2:
        return float(ci_level)
    n_pairs = n_levels * (n_levels - 1) // 2
    if n_pairs <= 1:
        return float(ci_level)
    return float(1.0 - (1.0 - float(ci_level)) / float(n_pairs))


def eff_size_cohen_d_and_ci(
    est: float,
    se: float,
    sigma: float,
    edf: float,
    c_weights: np.ndarray,
    mu_vec: np.ndarray,
    df_d: float,
    ci_level: float,
    *,
    rescale_weights: bool = True,
) -> tuple[float, float, float, float]:
    """Exact `emmeans::eff_size` Cohen's d, SE(d), and CI bounds (PR #574 invariant scaling)."""
    if not (math.isfinite(sigma) and sigma > 0.0 and math.isfinite(edf) and edf > 0.0):
        return (float("nan"),) * 4

    w = np.asarray(c_weights, dtype=np.float64)
    mu = np.asarray(mu_vec, dtype=np.float64)
    scale = float(np.sum(np.abs(w))) / 2.0 if rescale_weights else 1.0
    if not (math.isfinite(scale) and scale > 0.0):
        scale = 1.0

    est_s = float(est) / scale
    se_s = float(se) / scale
    w_s = w / scale

    d = est_s / sigma
    u = np.abs(mu) / sigma
    cu = float(w_s @ u)
    se_d = math.sqrt((se_s / sigma) ** 2 + (cu ** 2) / (2.0 * edf))

    if not (math.isfinite(df_d) and df_d > 0.0):
        return d, se_d, float("nan"), float("nan")
    t_crit = float(stats.t.ppf(0.5 + 0.5 * float(ci_level), df=df_d))
    return d, se_d, d - t_crit * se_d, d + t_crit * se_d


def parse_custom_contrasts(
    custom_contrasts: Sequence[dict[str, Any]],
    target_vars: list[str],
    expected_levels: list[str],
) -> tuple[np.ndarray, list[str], str | None]:
    """Parse R/QML `customContrasts` entry into `(mat_k_x_m, names, error_msg)`."""
    matched: dict[str, Any] | None = None
    t_set = set(target_vars)
    for entry in custom_contrasts:
        val_list = jasp.qml.coerce_str_list(entry.get("value"))
        if len(val_list) == len(target_vars) and set(val_list) == t_set:
            matched = entry
            break
    if matched is None:
        return np.empty((len(expected_levels), 0), dtype=np.float64), [], "Please specify an additional contrast."

    rows_raw = matched.get("values") or []
    contrast_rows: list[tuple[str, np.ndarray]] = []
    # Map QML row order if a label row `isContrast=False` is supplied
    qml_levels: list[str] | None = None
    for item in rows_raw:
        if not isinstance(item, dict):
            continue
        if not bool(item.get("isContrast", True)):
            lv = item.get("levels") or item.get("values")
            if isinstance(lv, list) and len(lv) == len(expected_levels):
                qml_levels = [str(x) for x in lv]
            continue
        vals = item.get("values") or []
        if len(vals) != len(expected_levels):
            return (
                np.empty((len(expected_levels), 0), dtype=np.float64),
                [],
                "Wrong number of custom contrast matrix rows.",
            )
        try:
            vec = np.array([float(v) for v in vals], dtype=np.float64)
        except (TypeError, ValueError):
            return (
                np.empty((len(expected_levels), 0), dtype=np.float64),
                [],
                "Custom contrast weights must be numeric.",
            )
        item_lv = item.get("levels")
        src_lv = [str(x) for x in item_lv] if isinstance(item_lv, list) and len(item_lv) == len(expected_levels) else qml_levels
        if src_lv is not None and src_lv != expected_levels and set(src_lv) == set(expected_levels):
            pos = {lv: i for i, lv in enumerate(src_lv)}
            vec = np.array([vec[pos[lv]] for lv in expected_levels], dtype=np.float64)
        name = str(item.get("name") or f"Contrast {len(contrast_rows) + 1}")
        contrast_rows.append((name, vec))

    if not contrast_rows:
        return (
            np.empty((len(expected_levels), 0), dtype=np.float64),
            [],
            "Please specify an additional contrast.",
        )

    for _, vec in contrast_rows:
        if not np.all(np.isfinite(vec)) or np.all(vec == 0.0):
            return (
                np.empty((len(expected_levels), 0), dtype=np.float64),
                [],
                "Please specify non-zero contrast weights.",
            )

    mat = np.column_stack([vec for _, vec in contrast_rows])
    names = [nm for nm, _ in contrast_rows]
    return mat, names, None


def bca_ci_summary(
    theta_hat: float,
    boot_vals: np.ndarray,
    jack_vals: np.ndarray | None = None,
    conf: float = 0.95,
) -> tuple[float, float, float, float, float]:
    """Return `(boot_med, bias, boot_se, bca_lo, bca_hi)` matching `boot::boot.ci(..., type='bca')`.

    Note: `bias = mean(boot_vals) - theta_hat` matches `summary(boot)$bootBias` and
    `boot_med = median(boot_vals)` matches `summary(boot)$bootMed`.
    """
    valid = boot_vals[np.isfinite(boot_vals)]
    if len(valid) < 2 or not math.isfinite(theta_hat):
        return (float("nan"),) * 5

    boot_med = float(np.median(valid))
    boot_mean = float(np.mean(valid))
    bias = boot_mean - float(theta_hat)
    boot_se = safe_std(valid, ddof=1)

    alpha = (1.0 - float(conf)) / 2.0
    alphas = (alpha, 1.0 - alpha)

    if np.all(valid == valid[0]):
        return boot_med, bias, 0.0, float(valid[0]), float(valid[0])

    # Bias-correction z0 via exact proportion strictly below theta_hat
    prop_lt = float(np.mean(valid < theta_hat))
    if prop_lt <= 0.0 or prop_lt >= 1.0:
        lo_p, hi_p = np.quantile(valid, alphas)
        return boot_med, bias, boot_se, float(lo_p), float(hi_p)
    z0 = float(stats.norm.ppf(prop_lt))

    # Empirical jackknife acceleration a
    acc = 0.0
    if jack_vals is not None:
        jv = jack_vals[np.isfinite(jack_vals)]
        if len(jv) >= 2:
            diff = float(np.mean(jv)) - jv
            denom = 6.0 * (float(np.sum(diff ** 2)) ** 1.5)
            if denom > 0.0:
                acc = float(np.sum(diff ** 3)) / denom

    adj_alphas: list[float] = []
    for q in alphas:
        zq = float(stats.norm.ppf(q))
        denom_q = 1.0 - acc * (z0 + zq)
        if abs(denom_q) < 1e-12:
            adj_alphas.append(q)
        else:
            adj_alphas.append(float(stats.norm.cdf(z0 + (z0 + zq) / denom_q)))

    # Clip within valid quantile boundaries matching boot:::norm.inter
    r = len(valid)
    t_sorted = np.sort(valid)
    bounds: list[float] = []
    for aq in adj_alphas:
        rk = (r + 1) * aq
        if rk <= 1.0:
            bounds.append(float(t_sorted[0]))
        elif rk >= float(r):
            bounds.append(float(t_sorted[-1]))
        else:
            k_idx = int(math.floor(rk))
            frac = stats.norm.ppf(aq) - stats.norm.ppf(k_idx / (r + 1.0))
            span = stats.norm.ppf((k_idx + 1.0) / (r + 1.0)) - stats.norm.ppf(k_idx / (r + 1.0))
            w = frac / span if abs(span) > 1e-12 else (rk - k_idx)
            bounds.append(float(t_sorted[k_idx - 1] + w * (t_sorted[k_idx] - t_sorted[k_idx - 1])))

    return boot_med, bias, boot_se, bounds[0], bounds[1]


def kruskal_wallis_stat(y: np.ndarray, g_codes: np.ndarray, k: int) -> tuple[float, float, float]:
    """Exact tie-corrected Kruskal-Wallis `(H, rank_epsilon_sq, rank_eta_sq)` for integer codes `0..k-1`."""
    n = len(y)
    if n < 2 or k < 2:
        return float("nan"), float("nan"), float("nan")
    ranks = stats.rankdata(y, method="average")
    counts = np.bincount(g_codes, minlength=k).astype(np.float64)
    if np.any(counts == 0.0):
        # Drop empty groups inside resamples
        present = counts > 0.0
        counts_eff = counts[present]
        k_eff = int(len(counts_eff))
        if k_eff < 2:
            return 0.0, 0.0, 0.0
        r_sums = np.bincount(g_codes, weights=ranks, minlength=k)[present]
        h_raw = (12.0 / (n * (n + 1.0))) * float(np.sum((r_sums ** 2) / counts_eff)) - 3.0 * (n + 1.0)
    else:
        k_eff = k
        r_sums = np.bincount(g_codes, weights=ranks, minlength=k)
        h_raw = (12.0 / (n * (n + 1.0))) * float(np.sum((r_sums ** 2) / counts)) - 3.0 * (n + 1.0)

    _, tie_counts = np.unique(ranks, return_counts=True)
    ties_sum = float(np.sum(tie_counts ** 3 - tie_counts))
    tie_denom = float(n ** 3 - n)
    c_ties = 1.0 - (ties_sum / tie_denom) if tie_denom > 0.0 else 1.0
    h = h_raw / c_ties if c_ties > 0.0 else 0.0
    eps_sq = float(h * (n + 1.0) / (n ** 2 - 1.0)) if n > 1 else float("nan")
    eta_sq = float(max(0.0, (h - k_eff + 1.0) / (n - k_eff))) if n > k_eff else float("nan")
    return float(h), eps_sq, eta_sq


def kruskal_effect_size_boot_ci(
    y: np.ndarray,
    g_codes: np.ndarray,
    k: int,
    *,
    ci_level: float = 0.95,
    n_boot: int = 1000,
    seed: int = 1,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Seeded deterministic bootstrap CIs for `(rank_epsilon_squared, rank_eta_squared)`."""
    n = len(y)
    if n < 3 or k < 2:
        nan2 = (float("nan"), float("nan"))
        return nan2, nan2
    rng = np.random.default_rng(seed)
    epsi_draws = np.empty(n_boot, dtype=np.float64)
    eta_draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, epsi_b, eta_b = kruskal_wallis_stat(y[idx], g_codes[idx], k)
        epsi_draws[b] = epsi_b
        eta_draws[b] = eta_b
    q_lo = (1.0 - float(ci_level)) / 2.0
    q_hi = 1.0 - q_lo
    ev = epsi_draws[np.isfinite(epsi_draws)]
    tv = eta_draws[np.isfinite(eta_draws)]
    epsi_ci = (float(np.quantile(ev, q_lo)), float(np.quantile(ev, q_hi))) if len(ev) > 0 else (float("nan"), float("nan"))
    eta_ci = (float(np.quantile(tv, q_lo)), float(np.quantile(tv, q_hi))) if len(tv) > 0 else (float("nan"), float("nan"))
    return epsi_ci, eta_ci


def mann_whitney_rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Rank-biserial correlation `r_rb = 2*U / (n_a * n_b) - 1`, positive when `a > b`."""
    na = len(a)
    nb = len(b)
    if na == 0 or nb == 0:
        return float("nan")
    u_stat, _ = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    return float((2.0 * float(u_stat)) / (float(na) * float(nb)) - 1.0)


def qq_plot_with_cri(
    residuals: np.ndarray,
    *,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    row_ids: Sequence[int] | None = None,
    y_label: str = "Standardized Residuals",
    standardize: bool = True,
    ci_level: float = 0.95,
    width: int = 440,
    height: int = 320,
) -> alt.LayerChart:
    """Q-Q plot matching `jg.qq_plot` plus optional 95% posterior predictive credible error bars."""
    if lower is None or upper is None:
        return jg.qq_plot(
            residuals=residuals,
            row_ids=row_ids,
            y_label=y_label,
            standardize=standardize,
            width=width,
            height=height,
        )

    vals = np.asarray(residuals, dtype=np.float64)
    lo_a = np.asarray(lower, dtype=np.float64)
    hi_a = np.asarray(upper, dtype=np.float64)
    rids = (
        np.asarray(row_ids, dtype=np.int64)
        if row_ids is not None and len(row_ids) == len(vals)
        else np.arange(len(vals), dtype=np.int64)
    )
    mask = np.isfinite(vals) & np.isfinite(lo_a) & np.isfinite(hi_a)
    vals = vals[mask]
    lo_a = lo_a[mask]
    hi_a = hi_a[mask]
    rids = rids[mask]
    n = len(vals)
    if n < 2:
        return jg.qq_plot(
            residuals=residuals,
            row_ids=row_ids,
            y_label=y_label,
            standardize=standardize,
            width=width,
            height=height,
        )

    if standardize:
        r_mu = float(np.mean(vals))
        r_sd = safe_std(vals, ddof=1)
        if math.isfinite(r_sd) and r_sd > 0.0:
            vals = (vals - r_mu) / r_sd
            lo_a = (lo_a - r_mu) / r_sd
            hi_a = (hi_a - r_mu) / r_sd

    # Match jaspGraphs::plotQQnorm: sort residuals ascending, theoretical quantiles by Blom/Filliben
    order = np.argsort(vals, kind="mergesort")
    vals_s = vals[order]
    lo_s = lo_a[order]
    hi_s = hi_a[order]
    rids_s = rids[order]

    a = 0.375 if n <= 10 else 0.5
    probs = np.array([(i + 1 - a) / (n + 1 - 2 * a) for i in range(n)], dtype=np.float64)
    theo = stats.norm.ppf(probs)

    pts_df = pl.DataFrame(
        {
            "_row_id": rids_s.tolist(),
            "theoretical": theo.tolist(),
            "sample": vals_s.tolist(),
            "lower": lo_s.tolist(),
            "upper": hi_s.tolist(),
        }
    )

    q_theo = np.quantile(theo, [0.25, 0.75])
    q_samp = np.quantile(vals_s, [0.25, 0.75])
    slope = float((q_samp[1] - q_samp[0]) / (q_theo[1] - q_theo[0])) if abs(q_theo[1] - q_theo[0]) > 1e-12 else 1.0
    intercept = float(q_samp[0] - slope * q_theo[0])
    x_min, x_max = float(theo.min()), float(theo.max())
    ref_df = pl.DataFrame(
        {
            "x": [x_min, x_max],
            "y": [intercept + slope * x_min, intercept + slope * x_max],
        }
    )

    ci_pct = int(round(ci_level * 100)) if ci_level <= 1.0 else int(round(ci_level))
    x_sc = alt.Scale(zero=False)
    y_sc = alt.Scale(zero=False)

    err_bars = (
        alt.Chart(pts_df)
        .mark_rule(color="#94a3b8", strokeWidth=1.0, opacity=0.7, clip=True)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical Quantiles", scale=x_sc),
            y=alt.Y("lower:Q", title=y_label, scale=y_sc),
            y2="upper:Q",
        )
    )
    ref_line = (
        alt.Chart(ref_df)
        .mark_line(color="#8B0000", strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x:Q", title="Theoretical Quantiles", scale=x_sc),
            y=alt.Y("y:Q", title=y_label, scale=y_sc),
        )
    )
    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
    pts = (
        alt.Chart(pts_df)
        .mark_circle(color="#1f77b4", stroke="#0f172a", strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical Quantiles", scale=x_sc),
            y=alt.Y("sample:Q", title=y_label, scale=y_sc),
            opacity=alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.25)),
            size=alt.when(sel).then(alt.value(55)).otherwise(alt.value(36)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("theoretical:Q", format=".3f", title="Theoretical Quantiles"),
                alt.Tooltip("sample:Q", format=".3f", title="Sample Quantiles"),
                alt.Tooltip("lower:Q", format=".3f", title=f"Lower {ci_pct}% CrI"),
                alt.Tooltip("upper:Q", format=".3f", title=f"Upper {ci_pct}% CrI"),
            ],
        )
        .add_params(sel)
    )
    return (err_bars + ref_line + pts).properties(width=width, height=height)


from jasp_bayes import (  # noqa: E402, F401
    logsumexp,
    safe_exp,
    select_bma_models,
    vovk_sellke_mpr,
    weighted_empirical_kde,
    weighted_empirical_quantiles,
)
