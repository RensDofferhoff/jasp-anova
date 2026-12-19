"""Order-restricted hypothesis testing (GORIC / GORICA / IHT / Constrained EMMs).

Clean pure-Python implementation matching upstream `jaspAnova/R/commonOrdinalRestrictions.R`
and the `restriktor` framework (Kuiper, Hoijtink & Silvapulle, 2011; Vanbrabant, Van Loey
& Kuiper, 2020; Silvapulle & Sen, 2005) without any external QP or R dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import itertools
import math
import re
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy import optimize, stats

import jasp

from ._common import make_footnotes, sanitize_row


def grid_product(seqs: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    return list(itertools.product(*seqs)) if seqs else [()]


def format_level_tuple(items: Sequence[str]) -> str:
    return html.escape(", ".join(str(x) for x in items))


# ── Naming & Linear Syntax Parser ────────────────────────────────────────────


def aor_rename_coef(name: str) -> str:
    """Match R `.aorRenameInterceptRemoveColon` for coefficient names."""
    out = re.sub(r":\(Intercept\)", "..Intercept.", name)
    out = out.replace("(Intercept)", ".Intercept.")
    out = out.replace(":", ".")
    return out


class _ExprParser:
    """Recursive-descent parser converting a linear expression into `(coef_vec, const)`."""

    def __init__(self, text: str, name_to_idx: dict[str, int], p: int) -> None:
        self.text = text
        self.name_to_idx = name_to_idx
        self.p = p
        self.tokens = self._tokenize(text)
        self.pos = 0

    @staticmethod
    def _tokenize(text: str) -> list[tuple[str, str]]:
        # Identifiers may contain letters, digits, _, . and : (for interaction/RM names)
        pattern = re.compile(
            r"\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|"
            r"([+\-*/()])|"
            r"([A-Za-z._][A-Za-z0-9._:()]*))"
        )
        tokens: list[tuple[str, str]] = []
        idx = 0
        n = len(text)
        while idx < n:
            if text[idx].isspace():
                idx += 1
                continue
            m = pattern.match(text, idx)
            if not m or m.end() == idx:
                raise ValueError(f"Unexpected character {text[idx]!r} in restriction expression.")
            if m.group(1) is not None:
                tokens.append(("NUM", m.group(1)))
            elif m.group(2) is not None:
                tokens.append(("OP", m.group(2)))
            else:
                tokens.append(("ID", m.group(3)))
            idx = m.end()
        return tokens

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> tuple[np.ndarray, float]:
        if not self.tokens:
            raise ValueError("Empty expression in restriction.")
        vec, const = self._parse_add()
        if self.pos != len(self.tokens):
            raise ValueError(f"Unexpected token {self.tokens[self.pos][1]!r} in restriction.")
        return vec, const

    def _parse_add(self) -> tuple[np.ndarray, float]:
        v, c = self._parse_mul()
        while True:
            tok = self._peek()
            if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
                self._consume()
                v2, c2 = self._parse_mul()
                if tok[1] == "+":
                    v = v + v2
                    c = c + c2
                else:
                    v = v - v2
                    c = c - c2
            else:
                break
        return v, c

    def _parse_mul(self) -> tuple[np.ndarray, float]:
        v, c = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is not None and tok[0] == "OP" and tok[1] in ("*", "/"):
                self._consume()
                v2, c2 = self._parse_unary()
                if tok[1] == "*":
                    if np.any(v != 0.0) and np.any(v2 != 0.0):
                        raise ValueError("Nonlinear parameter product is not supported in linear restrictions.")
                    if np.any(v2 != 0.0):
                        v, c = c * v2, c * c2
                    else:
                        v, c = v * c2, c * c2
                else:
                    if np.any(v2 != 0.0) or abs(c2) == 0.0:
                        raise ValueError("Division by zero or parameter is not supported in linear restrictions.")
                    v, c = v / c2, c / c2
            else:
                break
        return v, c

    def _parse_unary(self) -> tuple[np.ndarray, float]:
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            self._consume()
            v, c = self._parse_unary()
            return (-v, -c) if tok[1] == "-" else (v, c)
        return self._parse_atom()

    def _parse_atom(self) -> tuple[np.ndarray, float]:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression in restriction.")
        if tok[0] == "NUM":
            self._consume()
            return np.zeros(self.p, dtype=np.float64), float(tok[1])
        if tok[0] == "OP" and tok[1] == "(":
            self._consume()
            v, c = self._parse_add()
            end_tok = self._peek()
            if end_tok is None or end_tok != ("OP", ")"):
                raise ValueError("Unmatched '(' in restriction.")
            self._consume()
            return v, c
        if tok[0] == "ID":
            self._consume()
            ident = tok[1]
            idx = self._resolve_ident(ident)
            v = np.zeros(self.p, dtype=np.float64)
            v[idx] = 1.0
            return v, 0.0
        raise ValueError(f"Unexpected token {tok[1]!r} in restriction.")

    def _resolve_ident(self, ident: str) -> int:
        canon_attempts = [
            ident,
            aor_rename_coef(ident),
            ident.replace(":", "."),
            ident.replace(".", ":"),
        ]
        for cand in canon_attempts:
            if cand in self.name_to_idx:
                return self.name_to_idx[cand]
        # Tolerate single leading/trailing dot difference if unambiguous
        stripped = ident.strip(".")
        if stripped in self.name_to_idx:
            return self.name_to_idx[stripped]
        raise ValueError(
            f"Unknown coefficient {ident!r} in restriction syntax. "
            f"Available coefficients: {', '.join(self.name_to_idx.keys())}"
        )


def parse_restriction_syntax(
    syntax: str, coef_names: list[str]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse `restriktor` syntax into `(A, rhs, neq)` where equality rows come first.

    Returns rows satisfying:
      - rows `[0:neq]`: `A[i] @ beta == rhs[i]`
      - rows `[neq:]`: `A[i] @ beta >= rhs[i]`
    """
    raw_lines = [ln.strip() for ln in re.split(r"[\n;]+", syntax) if ln.strip() and not ln.strip().startswith("#")]
    if not raw_lines:
        raise ValueError("Restriction syntax is empty.")

    compact_lines = [re.sub(r"\s+", "", ln) for ln in raw_lines]
    if len(compact_lines) != len(set(compact_lines)):
        raise ValueError("Some restrictions are duplicate!")

    p = len(coef_names)
    name_to_idx: dict[str, int] = {}
    for idx, nm in enumerate(coef_names):
        name_to_idx[nm] = idx
        name_to_idx[aor_rename_coef(nm)] = idx

    eq_rows: list[tuple[np.ndarray, float]] = []
    ineq_rows: list[tuple[np.ndarray, float]] = []

    op_re = re.compile(r"(==|<=|>=|=|<|>)")

    for ln in raw_lines:
        parts = op_re.split(ln)
        if len(parts) < 3 or len(parts) % 2 == 0:
            raise ValueError(f"Invalid restriction statement: {ln!r}")
        for k in range(0, len(parts) - 2, 2):
            lhs_txt = parts[k].strip()
            op = parts[k + 1]
            rhs_txt = parts[k + 2].strip()
            lv, lc = _ExprParser(lhs_txt, name_to_idx, p).parse()
            rv, rc = _ExprParser(rhs_txt, name_to_idx, p).parse()
            # (lv - rv) @ b + (lc - rc) OP 0  =>  coef @ b OP rhs_val
            if op in ("==", "="):
                row_v = lv - rv
                rhs_val = rc - lc
                if np.all(row_v == 0.0):
                    raise ValueError(f"Restriction {ln!r} evaluates to trivial zero vector.")
                eq_rows.append((row_v, float(rhs_val)))
            elif op in (">", ">="):
                row_v = lv - rv
                rhs_val = rc - lc
                if np.all(row_v == 0.0):
                    raise ValueError(f"Restriction {ln!r} evaluates to trivial zero vector.")
                ineq_rows.append((row_v, float(rhs_val)))
            elif op in ("<", "<="):
                # lv < rv  <=>  rv - lv > 0  <=>  (rv - lv) @ b >= lc - rc
                row_v = rv - lv
                rhs_val = lc - rc
                if np.all(row_v == 0.0):
                    raise ValueError(f"Restriction {ln!r} evaluates to trivial zero vector.")
                ineq_rows.append((row_v, float(rhs_val)))
            else:
                raise ValueError(f"Unsupported operator {op!r} in {ln!r}")

    all_rows = eq_rows + ineq_rows
    amat = np.vstack([r[0] for r in all_rows])
    rhs = np.array([r[1] for r in all_rows], dtype=np.float64)
    return amat, rhs, len(eq_rows)


# ── Treatment Design Matrix & Heteroskedastic Covariance ─────────────────────


@dataclass
class TreatmentDesign:
    X: np.ndarray
    y: np.ndarray
    weights: np.ndarray | None
    coef_names: list[str]
    factor_levels: dict[str, list[str]]
    has_intercept: bool
    beta_unc: np.ndarray
    cov_unc: np.ndarray
    cov_xtx: np.ndarray  # X_w^T X_w
    rss_u: float
    s2_u: float
    df_res: int
    model_terms: list[list[str]]
    cov_means: dict[str, float]


def _encode_treatment_term(
    n_rows: int,
    factor_codes: dict[str, np.ndarray],
    factor_levels: dict[str, list[str]],
    covariate_vecs: dict[str, np.ndarray],
    term: list[str],
    drop_first_set: set[str],
) -> tuple[np.ndarray, list[str]]:
    comp_blocks: list[tuple[np.ndarray, list[str]]] = []
    for comp in term:
        if comp in factor_codes:
            levels = factor_levels[comp]
            codes = factor_codes[comp]
            start = 1 if comp in drop_first_set else 0
            cols = []
            nms = []
            for lv_idx in range(start, len(levels)):
                cols.append((codes == lv_idx).astype(np.float64))
                nms.append(f"{comp}{levels[lv_idx]}")
            mat = np.column_stack(cols) if cols else np.empty((n_rows, 0), dtype=np.float64)
            comp_blocks.append((mat, nms))
        elif comp in covariate_vecs:
            comp_blocks.append((covariate_vecs[comp][:, None], [comp]))
        else:
            raise ValueError(f"Unknown variable {comp!r} in model term.")

    if len(comp_blocks) == 1:
        return comp_blocks[0]

    # R model.matrix interaction expansion (first factor varies fastest)
    mat_cur, names_cur = comp_blocks[0]
    for mat_next, names_next in comp_blocks[1:]:
        new_cols = []
        new_names = []
        for j in range(mat_next.shape[1]):
            for i in range(mat_cur.shape[1]):
                new_cols.append(mat_cur[:, i] * mat_next[:, j])
                new_names.append(f"{names_cur[i]}.{names_next[j]}")
        mat_cur = np.column_stack(new_cols) if new_cols else np.empty((n_rows, 0), dtype=np.float64)
        names_cur = new_names
    return mat_cur, names_cur


def _hetero_cov(
    Xw: np.ndarray, resid_w: np.ndarray, xtx_inv: np.ndarray, se_type: str
) -> np.ndarray:
    n, p = Xw.shape
    s2 = float(resid_w @ resid_w) / max(n - p, 1)
    if se_type in ("none", "standard"):
        return s2 * xtx_inv

    h = np.einsum("ij,jk,ik->i", Xw, xtx_inv, Xw)
    h = np.clip(h, 0.0, 1.0 - 1e-10)
    mean_h = max(float(p) / max(n, 1), 1e-12)

    if se_type == "huberWhite0":
        omega = resid_w ** 2
    elif se_type == "huberWhite1":
        omega = (float(n) / max(n - p, 1)) * (resid_w ** 2)
    elif se_type == "huberWhite2":
        omega = (resid_w ** 2) / (1.0 - h)
    elif se_type == "huberWhite3":
        omega = (resid_w ** 2) / ((1.0 - h) ** 2)
    elif se_type == "huberWhite4":
        delta = np.minimum(4.0, h / mean_h)
        omega = (resid_w ** 2) / ((1.0 - h) ** delta)
    elif se_type == "huberWhite4m":
        delta = np.minimum(1.0, h / mean_h) + np.minimum(1.5, h / mean_h)
        omega = (resid_w ** 2) / ((1.0 - h) ** delta)
    elif se_type == "huberWhite5":
        max_h = float(np.max(h))
        k_val = max(4.0, 0.7 * float(n) * max_h / max(p, 1))
        delta = np.minimum(h / mean_h, k_val)
        omega = (resid_w ** 2) / np.sqrt((1.0 - h) ** np.minimum(delta, 4.0))
    else:
        return s2 * xtx_inv

    meat = (Xw.T * omega) @ Xw
    return xtx_inv @ meat @ xtx_inv


def build_treatment_design(
    df: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    covs: list[str],
    model_terms: list[list[str]],
    *,
    wls_weights: np.ndarray | None = None,
    include_intercept: bool = False,
    se_type: str = "none",
) -> TreatmentDesign:
    """Fit treatment-coded OLS/WLS model matching R `.aorCalculateUnrestrictedModel`."""
    n = df.height
    y = df.get_column(dep_col).cast(pl.Float64).to_numpy()
    factor_codes: dict[str, np.ndarray] = {}
    for f in factor_cols:
        lvs = factor_levels[f]
        lv_map = {lv: i for i, lv in enumerate(lvs)}
        vals = df.get_column(f).cast(pl.String).to_list()
        factor_codes[f] = np.array([lv_map[v] for v in vals], dtype=np.int64)

    cov_vecs: dict[str, np.ndarray] = {}
    cov_means: dict[str, float] = {}
    for c in covs:
        vec = df.get_column(c).cast(pl.Float64).to_numpy()
        cov_vecs[c] = vec
        cov_means[c] = float(np.mean(vec)) if len(vec) > 0 else 0.0

    # Order model terms by degree (main effects first) like R terms()
    ordered_terms = sorted(model_terms, key=lambda t: (len(t), tuple(t)))

    blocks: list[np.ndarray] = []
    coef_names: list[str] = []
    if include_intercept or not ordered_terms:
        blocks.append(np.ones((n, 1), dtype=np.float64))
        coef_names.append(".Intercept.")
        drop_first: set[str] = set(factor_cols)
        has_int = True
    else:
        # In R `~ f1 + f2 - 1`, only the first main-effect factor retains all k levels;
        # all other factors use treatment contrast coding (k-1 columns).
        first_fac: str | None = None
        for t in ordered_terms:
            if len(t) == 1 and t[0] in factor_codes:
                first_fac = t[0]
                break
        drop_first = set(factor_cols) - ({first_fac} if first_fac is not None else set())
        has_int = False

    # Wait: interactions retain first factor dropped only when intercept present or via base R terms rule
    for t in ordered_terms:
        if has_int:
            dset = set(factor_cols)
        else:
            # In R without intercept, interaction of first_fac still drops/keeps consistently with full design
            dset = set(factor_cols) if len(t) > 1 or t[0] in drop_first else set()
        mat, nms = _encode_treatment_term(
            n, factor_codes, factor_levels, cov_vecs, t, dset
        )
        if mat.shape[1] > 0:
            blocks.append(mat)
            coef_names.extend(nms)

    X = np.hstack(blocks)
    p = X.shape[1]
    if wls_weights is not None:
        sqw = np.sqrt(wls_weights)
        Xw = X * sqw[:, None]
        yw = y * sqw
    else:
        Xw = X
        yw = y

    xtx = Xw.T @ Xw
    beta_u, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid_u = yw - Xw @ beta_u
    rss_u = float(resid_u @ resid_u)
    df_res = max(n - p, 1)
    s2_u = rss_u / float(df_res)

    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)

    cov_u = _hetero_cov(Xw, resid_u, xtx_inv, se_type)

    return TreatmentDesign(
        X=X,
        y=y,
        weights=wls_weights,
        coef_names=coef_names,
        factor_levels=factor_levels,
        has_intercept=has_int,
        beta_unc=beta_u,
        cov_unc=cov_u,
        cov_xtx=xtx,
        rss_u=rss_u,
        s2_u=s2_u,
        df_res=df_res,
        model_terms=ordered_terms,
        cov_means=cov_means,
    )


# ── Constrained QP Solver ────────────────────────────────────────────────────


def _solve_eq_qp(
    beta_u: np.ndarray, W: np.ndarray, A_eq: np.ndarray, b_eq: np.ndarray
) -> np.ndarray:
    """Exact solution to `min 0.5 (b - b_u)^T W (b - b_u) s.t. A_eq b = b_eq`."""
    p = len(beta_u)
    m = A_eq.shape[0]
    if m == 0:
        return beta_u.copy()
    rhs_kkt = np.concatenate([W @ beta_u, b_eq])
    kkt = np.block([[W, A_eq.T], [A_eq, np.zeros((m, m), dtype=np.float64)]])
    try:
        sol = np.linalg.solve(kkt, rhs_kkt)
        return sol[:p]
    except np.linalg.LinAlgError:
        sol, _, _, _ = np.linalg.lstsq(kkt, rhs_kkt, rcond=None)
        return sol[:p]


def solve_constrained_qp(
    beta_u: np.ndarray,
    W: np.ndarray,
    A: np.ndarray,
    rhs: np.ndarray,
    neq: int,
) -> tuple[np.ndarray, list[int]]:
    """Solve `min 0.5 (b - b_u)^T W (b - b_u)` s.t. `A[:neq] b == rhs[:neq]`, `A[neq:] b >= rhs[neq:]`."""
    p = len(beta_u)
    A_eq = A[:neq]
    b_eq = rhs[:neq]
    A_iq = A[neq:]
    b_iq = rhs[neq:]

    # Equalities-only fast exact solve
    if len(b_iq) == 0:
        beta_r = _solve_eq_qp(beta_u, W, A_eq, b_eq)
        return beta_r, list(range(neq))

    # Check if equality solution (or beta_u when neq == 0) already satisfies inequalities
    b_start = _solve_eq_qp(beta_u, W, A_eq, b_eq) if neq > 0 else beta_u.copy()
    if np.all(A_iq @ b_start - b_iq >= -1e-10):
        active = list(range(neq)) + [
            neq + j for j in range(len(b_iq)) if abs(float(A_iq[j] @ b_start - b_iq[j])) < 1e-8
        ]
        return b_start, active

    # If total inequalities is small (<= 8), enumerate feasible active subsets and pick exact minimum!
    m_iq = len(b_iq)
    if m_iq <= 8:
        best_beta: np.ndarray | None = None
        best_obj = float("inf")
        best_active: list[int] = []
        for mask in range(1, 1 << m_iq):
            idx_iq = [j for j in range(m_iq) if (mask & (1 << j))]
            A_comb = np.vstack([A_eq, A_iq[idx_iq]]) if neq > 0 else A_iq[idx_iq]
            b_comb = np.concatenate([b_eq, b_iq[idx_iq]]) if neq > 0 else b_iq[idx_iq]
            # Check full row rank to avoid singular active sets
            if np.linalg.matrix_rank(A_comb) < A_comb.shape[0]:
                continue
            cand = _solve_eq_qp(beta_u, W, A_comb, b_comb)
            if not np.all(np.isfinite(cand)):
                continue
            if neq > 0 and np.max(np.abs(A_eq @ cand - b_eq)) > 1e-7:
                continue
            if np.all(A_iq @ cand - b_iq >= -1e-8):
                diff = cand - beta_u
                obj = 0.5 * float(diff @ W @ diff)
                if obj < best_obj - 1e-12:
                    best_obj = obj
                    best_beta = cand
                    best_active = list(range(neq)) + [neq + j for j in idx_iq]
        if best_beta is not None:
            return best_beta, best_active

    # General SLSQP fallback + KKT active-set polish for large inequality sets
    cons: list[dict[str, Any]] = []
    if neq > 0:
        cons.append(
            {
                "type": "eq",
                "fun": lambda b: A_eq @ b - b_eq,
                "jac": lambda b: A_eq,
            }
        )
    cons.append(
        {
            "type": "ineq",
            "fun": lambda b: A_iq @ b - b_iq,
            "jac": lambda b: A_iq,
        }
    )

    def _obj(b: np.ndarray) -> float:
        d = b - beta_u
        return 0.5 * float(d @ W @ d)

    def _jac(b: np.ndarray) -> np.ndarray:
        return W @ (b - beta_u)

    res = optimize.minimize(
        _obj,
        x0=b_start,
        jac=_jac,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    b_sol = res.x
    active_iq = [j for j in range(m_iq) if abs(float(A_iq[j] @ b_sol - b_iq[j])) < 1e-6]
    if active_iq:
        A_comb = np.vstack([A_eq, A_iq[active_iq]]) if neq > 0 else A_iq[active_iq]
        b_comb = np.concatenate([b_eq, b_iq[active_iq]]) if neq > 0 else b_iq[active_iq]
        if np.linalg.matrix_rank(A_comb) == A_comb.shape[0]:
            cand = _solve_eq_qp(beta_u, W, A_comb, b_comb)
            if np.all(A_iq @ cand - b_iq >= -1e-7):
                b_sol = cand
    return b_sol, list(range(neq)) + [neq + j for j in active_iq]


# ── Chi-Bar Weights & Complement Penalty ─────────────────────────────────────


def compute_chibar_weights(
    A: np.ndarray,
    neq: int,
    W: np.ndarray,
    *,
    seed: int = 1,
    n_sim: int = 4000,
) -> tuple[np.ndarray, int]:
    """Return `(wt_bar, rank_ineq)` for cone `{A_eq x == 0, A_iq x >= 0}` in metric `W`.

    `wt_bar[k]` is the probability that the projection onto the cone lies on a face
    of dimension `p_free - rank_ineq + k` (so `wt_bar[0]` has all `rank_ineq` active,
    and `wt_bar[-1]` is strictly interior with 0 inequalities active).
    """
    p = W.shape[0]
    A_eq = A[:neq]
    A_iq = A[neq:]

    # Basis for ker(A_eq)
    if neq > 0:
        _, s_eq, vt_eq = np.linalg.svd(A_eq, full_matrices=True)
        r_eq = int(np.sum(s_eq > 1e-10))
        N_eq = vt_eq[r_eq:].T
    else:
        r_eq = 0
        N_eq = np.eye(p, dtype=np.float64)

    p_free = N_eq.shape[1]
    if A_iq.shape[0] == 0 or p_free == 0:
        return np.array([1.0], dtype=np.float64), 0

    C = A_iq @ N_eq
    s_c = np.linalg.svd(C, compute_uv=False)
    q = int(np.sum(s_c > 1e-10))
    if q == 0:
        return np.array([1.0], dtype=np.float64), 0
    if q == 1:
        return np.array([0.5, 0.5], dtype=np.float64), 1

    Q_sub = N_eq.T @ W @ N_eq
    try:
        Q_inv = np.linalg.inv(Q_sub)
    except np.linalg.LinAlgError:
        Q_inv = np.linalg.pinv(Q_sub)

    # Prune linearly dependent rows of C when row count > rank
    if C.shape[0] > q:
        keep_rows: list[int] = []
        for idx in range(C.shape[0]):
            cand = C[keep_rows + [idx]]
            if np.linalg.matrix_rank(cand) > len(keep_rows):
                keep_rows.append(idx)
            if len(keep_rows) == q:
                break
        C_ind = C[keep_rows]
    else:
        C_ind = C

    G = C_ind @ Q_inv @ C_ind.T
    G = 0.5 * (G + G.T)

    if q == 2:
        d0 = max(float(G[0, 0]), 1e-15)
        d1 = max(float(G[1, 1]), 1e-15)
        rho = float(np.clip(G[0, 1] / math.sqrt(d0 * d1), -1.0, 1.0))
        w2 = 0.25 + math.asin(rho) / (2.0 * math.pi)
        w1 = 0.5
        w0 = 0.25 - math.asin(rho) / (2.0 * math.pi)
        return np.array([max(w0, 0.0), w1, max(w2, 0.0)], dtype=np.float64), 2

    # Fast exact dual NNLS projection for q >= 3
    try:
        L = np.linalg.cholesky(G + 1e-12 * np.eye(q))
        L_inv = np.linalg.inv(L)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(G)
        eigvals = np.maximum(eigvals, 1e-10)
        L = eigvecs @ np.diag(np.sqrt(eigvals))
        L_inv = np.linalg.inv(L)

    rng = np.random.default_rng(seed)
    counts = np.zeros(q + 1, dtype=np.float64)
    # Antithetic normal draws in constraint space C_ind @ z ~ N(0, G)
    half_sim = n_sim // 2
    std_z = rng.standard_normal((half_sim, q))
    rz_all = np.vstack([std_z @ L.T, -std_z @ L.T])
    lt = L.T
    for b in range(rz_all.shape[0]):
        rhs_vec = -(L_inv @ rz_all[b])
        lam, _ = optimize.nnls(lt, rhs_vec)
        n_active = int(np.sum(lam > 1e-9))
        k_free = q - n_active
        counts[k_free] += 1.0
    return counts / float(rz_all.shape[0]), q


def compute_penalty_goric(
    p: int, neq: int, wt_bar: np.ndarray, rank_ineq: int, *, add_sigma: bool
) -> float:
    """Compute GORIC/GORICA penalty term `PT` matching `restriktor`."""
    p_free = p - neq
    base = p_free - rank_ineq
    pt = float(sum((base + idx) * float(w) for idx, w in enumerate(wt_bar)))
    return pt + (1.0 if add_sigma else 0.0)


def compute_complement_fit(
    beta_u: np.ndarray,
    W: np.ndarray,
    A: np.ndarray,
    rhs: np.ndarray,
    neq: int,
    wt_bar: np.ndarray,
    rank_ineq: int,
    *,
    add_sigma: bool,
) -> tuple[np.ndarray, float]:
    """Compute complement estimate `beta_comp` and penalty `PT_comp` (Vanbrabant et al., 2020)."""
    p = len(beta_u)
    if neq > 0:
        return beta_u.copy(), float(p) + (1.0 if add_sigma else 0.0)

    A_iq = A[neq:]
    b_iq = rhs[neq:]
    # Check if beta_u violates any inequality (already in complement)
    if np.any(A_iq @ beta_u - b_iq < -1e-10):
        beta_c = beta_u.copy()
    else:
        # Project onto closest boundary face a_j^T b <= b_j
        best_c: np.ndarray | None = None
        best_d = float("inf")
        for j in range(len(b_iq)):
            aj = A_iq[j : j + 1]
            bj = b_iq[j : j + 1]
            cand = _solve_eq_qp(beta_u, W, aj, bj)
            diff = cand - beta_u
            d2 = float(diff @ W @ diff)
            if d2 < best_d:
                best_d = d2
                best_c = cand
        beta_c = best_c if best_c is not None else beta_u.copy()

    w_interior = float(wt_bar[-1]) if len(wt_bar) > 0 else 0.0
    pt_c = float(p) - float(rank_ineq) * w_interior + (1.0 if add_sigma else 0.0)
    return beta_c, pt_c


# ── Single-Model Fitting & Informative Hypothesis Tests ──────────────────────


@dataclass
class RestrictedFit:
    name: str
    syntax: str
    amat: np.ndarray
    rhs: np.ndarray
    neq: int
    beta_r: np.ndarray
    rss_r: float
    loglik: float
    wt_bar: np.ndarray
    rank_ineq: int
    penalty: float
    coef_names: list[str]
    cov_u: np.ndarray
    df_res: int


def _rss_of(design: TreatmentDesign, beta: np.ndarray) -> float:
    if design.weights is not None:
        ew = (design.y - design.X @ beta) * np.sqrt(design.weights)
    else:
        ew = design.y - design.X @ beta
    return float(ew @ ew)


def _ols_loglik(n: int, rss: float) -> float:
    if rss <= 0.0 or n <= 0:
        return float("nan")
    return -0.5 * float(n) * (1.0 + math.log(2.0 * math.pi) + math.log(rss / float(n)))


def fit_restricted_ols(
    name: str,
    syntax: str,
    design: TreatmentDesign,
) -> RestrictedFit:
    amat, rhs, neq = parse_restriction_syntax(syntax, design.coef_names)
    W = design.cov_xtx
    beta_r, _ = solve_constrained_qp(design.beta_unc, W, amat, rhs, neq)
    rss_r = _rss_of(design, beta_r)
    n = len(design.y)
    ll = _ols_loglik(n, rss_r)
    wt_bar, rank_iq = compute_chibar_weights(amat, neq, W)
    pt = compute_penalty_goric(len(design.coef_names), neq, wt_bar, rank_iq, add_sigma=True)
    return RestrictedFit(
        name=name,
        syntax=syntax,
        amat=amat,
        rhs=rhs,
        neq=neq,
        beta_r=beta_r,
        rss_r=rss_r,
        loglik=ll,
        wt_bar=wt_bar,
        rank_ineq=rank_iq,
        penalty=pt,
        coef_names=design.coef_names,
        cov_u=design.cov_unc,
        df_res=design.df_res,
    )


def _mixbar_f_pvalue(ts: float, dfs: np.ndarray, weights: np.ndarray, df_res: int) -> float:
    if not math.isfinite(ts):
        return float("nan")
    if ts <= 1e-14:
        return 1.0
    pv = 0.0
    for d, w in zip(dfs, weights):
        if w <= 0.0:
            continue
        if d <= 0:
            continue
        pv += float(w) * float(stats.f.sf(ts / float(d), float(d), float(df_res)))
    return float(min(max(pv, 0.0), 1.0))


def compute_iht_rows(
    fit: RestrictedFit, design: TreatmentDesign
) -> list[dict[str, Any]]:
    """Compute Informative Hypothesis Tests (`classical`, `global`, `A`, `B`, `C`)."""
    n = len(design.y)
    p = len(design.coef_names)
    amat = fit.amat
    rhs = fit.rhs
    neq = fit.neq
    nconst = amat.shape[0]
    W = design.cov_xtx
    s2_u = design.s2_u
    rss_u = design.rss_u
    df_res = design.df_res

    rows: list[dict[str, Any]] = []

    if nconst == neq:
        # Classical equality hypothesis test (F, Wald, Score)
        r_eq = int(np.linalg.matrix_rank(amat))
        ts_f = ((fit.rss_r - rss_u) / max(r_eq, 1)) / max(s2_u, 1e-15)
        p_f = float(stats.f.sf(max(ts_f, 0.0), max(r_eq, 1), df_res))
        ts_wald = (fit.rss_r - rss_u) / max(s2_u, 1e-15)
        p_wald = float(stats.chi2.sf(max(ts_wald, 0.0), max(r_eq, 1)))
        df_0 = max(n - (p - r_eq), 1)
        ts_score = float(df_0) * max(fit.rss_r - rss_u, 0.0) / max(fit.rss_r, 1e-15)
        p_score = float(stats.chi2.sf(ts_score, max(r_eq, 1)))
        rows.extend(
            [
                {"type": "classical", "typeName": "Type classical", "test": "F", "stat": ts_f, "pvalue": p_f},
                {"type": "classical", "typeName": "Type classical", "test": "Wald", "stat": ts_wald, "pvalue": p_wald},
                {"type": "classical", "typeName": "Type classical", "test": "Score", "stat": ts_score, "pvalue": p_score},
            ]
        )
        return rows

    # Fit equality-all model (H_eq_all: all constraints treated as ==)
    beta_eq, _ = solve_constrained_qp(design.beta_unc, W, amat, rhs, nconst)
    rss_eq_all = _rss_of(design, beta_eq)
    r_all = int(np.linalg.matrix_rank(amat))

    # Global null RSS:
    # When intercept is present, H0_global is beta == 0;
    # when cell-means without intercept, H0_global is all constraints active (H_eq_all).
    if design.has_intercept:
        beta_glob = np.zeros(p, dtype=np.float64)
        rss_glob = _rss_of(design, beta_glob)
        p_glob_null = 0
    else:
        rss_glob = rss_eq_all
        p_glob_null = p - r_all

    p_free_after_eq = p - (int(np.linalg.matrix_rank(amat[:neq])) if neq > 0 else 0)
    q = fit.rank_ineq
    wt = fit.wt_bar  # dim indices: p_free_after_eq - q .. p_free_after_eq

    # 1. Type global: H0_global vs H_r
    ts_f_g = max(rss_glob - fit.rss_r, 0.0) / max(s2_u, 1e-15)
    ts_lrt_g = float(n) * math.log(max(rss_glob, 1e-15) / max(fit.rss_r, 1e-15)) if rss_glob > fit.rss_r else 0.0
    df_g0 = max(n - p_glob_null, 1)
    if design.has_intercept:
        # Match restriktor global score denominator df
        df_g_score = max(n - max(p - (p - neq), 1) - (1 if neq > 0 else 0), 1)
        ts_sc_g = float(n - (1 if design.has_intercept and neq > 0 else 0)) * max(rss_glob - fit.rss_r, 0.0) / max(rss_glob, 1e-15)
    else:
        ts_sc_g = float(df_g0) * max(rss_glob - fit.rss_r, 0.0) / max(rss_glob, 1e-15)
    dfs_glob = np.array([(p_free_after_eq - q + idx) - p_glob_null for idx in range(len(wt))], dtype=np.float64)
    if not design.has_intercept:
        dfs_glob = np.arange(0, len(wt), dtype=np.float64)
    rows.extend(
        [
            {"type": "global", "typeName": "Type global", "test": "F", "stat": ts_f_g, "pvalue": _mixbar_f_pvalue(ts_f_g, dfs_glob, wt, df_res)},
            {"type": "global", "typeName": "Type global", "test": "LRT", "stat": ts_lrt_g, "pvalue": _mixbar_f_pvalue(ts_lrt_g, dfs_glob, wt, df_res)},
            {"type": "global", "typeName": "Type global", "test": "Score", "stat": ts_sc_g, "pvalue": _mixbar_f_pvalue(ts_sc_g, dfs_glob, wt, df_res)},
        ]
    )

    # 2. Type A: H_eq_all vs H_r
    ts_f_a = max(rss_eq_all - fit.rss_r, 0.0) / max(s2_u, 1e-15)
    ts_lrt_a = float(n) * math.log(max(rss_eq_all, 1e-15) / max(fit.rss_r, 1e-15)) if rss_eq_all > fit.rss_r else 0.0
    df_a0 = max(n - (p - r_all), 1)
    ts_sc_a = float(df_a0) * max(rss_eq_all - fit.rss_r, 0.0) / max(rss_eq_all, 1e-15)
    dfs_a = np.arange(0, len(wt), dtype=np.float64)
    rows.extend(
        [
            {"type": "A", "typeName": "Type A", "test": "F", "stat": ts_f_a, "pvalue": _mixbar_f_pvalue(ts_f_a, dfs_a, wt, df_res)},
            {"type": "A", "typeName": "Type A", "test": "LRT", "stat": ts_lrt_a, "pvalue": _mixbar_f_pvalue(ts_lrt_a, dfs_a, wt, df_res)},
            {"type": "A", "typeName": "Type A", "test": "Score", "stat": ts_sc_a, "pvalue": _mixbar_f_pvalue(ts_sc_a, dfs_a, wt, df_res)},
        ]
    )

    # 3. Type B: H_r vs H_u (complementary weights: df_l = p - (p_free_after_eq - q + idx))
    ts_f_b = max(fit.rss_r - rss_u, 0.0) / max(s2_u, 1e-15)
    ts_lrt_b = float(n) * math.log(max(fit.rss_r, 1e-15) / max(rss_u, 1e-15)) if fit.rss_r > rss_u else 0.0
    df_b0 = max(n - (p - (int(np.linalg.matrix_rank(amat[:neq])) if neq > 0 else 0)), 1)
    ts_sc_b = float(df_b0) * max(fit.rss_r - rss_u, 0.0) / max(fit.rss_r, 1e-15)
    dfs_b = np.array([p - (p_free_after_eq - q + idx) for idx in range(len(wt))], dtype=np.float64)
    rows.extend(
        [
            {"type": "B", "typeName": "Type B", "test": "F", "stat": ts_f_b, "pvalue": _mixbar_f_pvalue(ts_f_b, dfs_b, wt, df_res)},
            {"type": "B", "typeName": "Type B", "test": "LRT", "stat": ts_lrt_b, "pvalue": _mixbar_f_pvalue(ts_lrt_b, dfs_b, wt, df_res)},
            {"type": "B", "typeName": "Type B", "test": "Score", "stat": ts_sc_b, "pvalue": _mixbar_f_pvalue(ts_sc_b, dfs_b, wt, df_res)},
        ]
    )

    # 4. Type C (only when neq == 0): min t-ratio over inequalities
    if neq == 0:
        a_iq = amat
        b_iq = rhs
        diff_vec = a_iq @ design.beta_unc - b_iq
        se_vec = np.sqrt(np.maximum(np.diag(a_iq @ design.cov_unc @ a_iq.T), 1e-30))
        t_vals = diff_vec / se_vec
        ts_c = float(np.min(t_vals))
        p_c = float(stats.t.sf(ts_c, df_res))
        rows.append({"type": "C", "typeName": "Type C", "test": "t", "stat": ts_c, "pvalue": p_c})

    return rows


# ── Marginal Means on Treatment Design ───────────────────────────────────────


def _treatment_emm_matrix(
    design: TreatmentDesign, target_vars: list[str]
) -> tuple[np.ndarray, list[dict[str, str]], list[str]]:
    """Build grid evaluation matrix `L_grid (G x p)` averaging over nuisance factors & covariates."""
    # Enumerate grid of levels for all factors appearing in model_terms
    active_facs = [
        f
        for f in design.factor_levels
        if any(f in t for t in design.model_terms)
    ]
    other_facs = [f for f in active_facs if f not in target_vars]

    target_lv_tuples = grid_product([design.factor_levels[f] for f in target_vars])
    other_lv_tuples = grid_product([design.factor_levels[f] for f in other_facs]) if other_facs else [()]

    p = len(design.coef_names)
    col_map = {nm: idx for idx, nm in enumerate(design.coef_names)}

    def _eval_row(fac_assignment: dict[str, str]) -> np.ndarray:
        row_vec = np.zeros(p, dtype=np.float64)
        for nm, cidx in col_map.items():
            if nm == ".Intercept.":
                row_vec[cidx] = 1.0
                continue
            parts = nm.split(".")
            val = 1.0
            valid = True
            for part in parts:
                if part in design.cov_means:
                    val *= design.cov_means[part]
                else:
                    matched_f = False
                    for f in active_facs:
                        if part.startswith(f):
                            lvl = part[len(f) :]
                            if lvl in design.factor_levels[f]:
                                if fac_assignment.get(f) != lvl:
                                    val = 0.0
                                    valid = False
                                matched_f = True
                                break
                    if not matched_f:
                        val = 0.0
                        valid = False
            if valid:
                row_vec[cidx] = val
        return row_vec

    rows_l: list[np.ndarray] = []
    label_rows: list[dict[str, str]] = []
    for t_tup in target_lv_tuples:
        acc = np.zeros(p, dtype=np.float64)
        for o_tup in other_lv_tuples:
            assign = {**dict(zip(target_vars, t_tup)), **dict(zip(other_facs, o_tup))}
            acc += _eval_row(assign)
        acc /= float(len(other_lv_tuples))
        rows_l.append(acc)
        label_rows.append(dict(zip(target_vars, t_tup)))

    return np.vstack(rows_l), label_rows, other_facs


def _rm_emm_matrix(
    rm_factors: list[dict[str, Any]],
    rm_cells: list[str],
    between_design: TreatmentDesign,
    target_vars: list[str],
) -> tuple[np.ndarray, list[dict[str, str]], list[str]]:
    """Build RM-GORICA EMM contrast matrix `L_grid (G x (M*p_B))` matching `emmeans::ref_grid`."""
    # Evaluate between-subject EMM first, then tensor with RM cell average indicators
    rm_names = [str(f["name"]) for f in rm_factors]
    rm_levels_map = {str(f["name"]): [str(lv) for lv in f["levels"]] for f in rm_factors}
    cell_combos = grid_product([rm_levels_map[nm] for nm in rm_names])
    m_cells = len(rm_cells)
    p_b = len(between_design.coef_names)

    between_facs = [
        f
        for f in between_design.factor_levels
        if any(f in t for t in between_design.model_terms)
    ]
    all_target = target_vars
    target_rm = [v for v in all_target if v in rm_levels_map]
    target_bet = [v for v in all_target if v in between_facs]
    other_rm = [v for v in rm_names if v not in target_rm]
    other_bet = [f for f in between_facs if f not in target_bet]

    # Build L_B for all between factors (or intercept-only)
    if target_bet:
        L_b_grid, bet_labels, _ = _treatment_emm_matrix(between_design, target_bet)
    else:
        # Average over all between factors
        if between_facs:
            L_b_all, _, _ = _treatment_emm_matrix(between_design, between_facs)
            L_b_grid = np.mean(L_b_all, axis=0, keepdims=True)
        else:
            L_b_grid = np.ones((1, p_b), dtype=np.float64)
            # Evaluate covariate means if any
            for j, nm in enumerate(between_design.coef_names):
                if nm != ".Intercept." and nm in between_design.cov_means:
                    L_b_grid[0, j] = between_design.cov_means[nm]
        bet_labels = [{}]

    # RM cell weights per target_rm combination
    rm_target_combos = grid_product([rm_levels_map[v] for v in target_rm]) if target_rm else [()]
    rm_weights: list[np.ndarray] = []
    rm_labels: list[dict[str, str]] = []
    for r_tup in rm_target_combos:
        assign = dict(zip(target_rm, r_tup))
        w_rm = np.zeros(m_cells, dtype=np.float64)
        cnt = 0
        for c_idx, c_tup in enumerate(cell_combos):
            c_map = dict(zip(rm_names, c_tup))
            if all(c_map[k] == v for k, v in assign.items()):
                w_rm[c_idx] = 1.0
                cnt += 1
        if cnt > 0:
            w_rm /= float(cnt)
        rm_weights.append(w_rm)
        rm_labels.append(assign)

    # Combine combinations matching test-anovarepeatedmeasures order (RM target * between target or target_vars order)
    # Parameter vector theta is column-major: [cell0_b0..b_{pB-1}, cell1_b0..b_{pB-1}, ...]
    rows_l: list[np.ndarray] = []
    full_labels: list[dict[str, str]] = []
    for b_idx, b_lbl in enumerate(bet_labels):
        for r_idx, r_lbl in enumerate(rm_labels):
            vec = np.kron(rm_weights[r_idx], L_b_grid[b_idx])
            rows_l.append(vec)
            merged = {**r_lbl, **b_lbl}
            full_labels.append({v: merged[v] for v in target_vars})

    # Reorder rows cleanly by target_vars canonical grid order
    target_order = grid_product([rm_levels_map[v] if v in rm_levels_map else between_design.factor_levels[v] for v in target_vars])
    key_map = {tuple(lbl[v] for v in target_vars): i for i, lbl in enumerate(full_labels)}
    ordered_L = []
    ordered_labels = []
    for tup in target_order:
        if tup in key_map:
            idx = key_map[tup]
            ordered_L.append(rows_l[idx])
            ordered_labels.append(full_labels[idx])

    return np.vstack(ordered_L), ordered_labels, other_rm + other_bet


# ── Public Orchestrators (CAS-Cached Steps) ──────────────────────────────────


@jasp.step(cache="auto")
def _anova_or_design_step(
    df_clean: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    covs: list[str],
    model_terms: list[list[str]],
    wls_weights: np.ndarray | None,
    include_intercept: bool,
    se_type: str,
) -> TreatmentDesign:
    return build_treatment_design(
        df_clean,
        dep_col,
        factor_cols,
        factor_levels,
        covs,
        model_terms,
        wls_weights=wls_weights,
        include_intercept=include_intercept,
        se_type=se_type,
    )


@jasp.step(cache="always")
def _anova_or_boot_step(
    df_clean: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    covs: list[str],
    model_terms: list[list[str]],
    wls_weights: np.ndarray | None,
    include_intercept: bool,
    se_type: str,
    bootstrap_samples: int,
    p_expected: int,
) -> np.ndarray | None:
    """Seeded unrestricted bootstrap draws for order-restricted ANOVA (`cache="always"`)."""
    rng = np.random.default_rng(1)
    n = df_clean.height
    draws: list[np.ndarray] = []
    for b in range(bootstrap_samples):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        df_b = df_clean[idx.tolist()]
        w_b = wls_weights[idx] if wls_weights is not None else None
        try:
            des_b = build_treatment_design(
                df_b,
                dep_col,
                factor_cols,
                factor_levels,
                covs,
                model_terms,
                wls_weights=w_b,
                include_intercept=include_intercept,
                se_type=se_type,
            )
            if len(des_b.beta_unc) == p_expected:
                draws.append(des_b.beta_unc)
        except Exception:
            continue
    return np.vstack(draws) if draws else None


@jasp.step(cache="auto")
def _anova_or_single_model_step(
    design: TreatmentDesign,
    syntax: str,
) -> dict[str, Any]:
    """Fit one restricted ANOVA model by syntax only (zero UI name/display/comparison args)."""
    try:
        rfit = fit_restricted_ols("_model", syntax, design)
    except Exception as exc:
        return {"error": str(exc)}
    iht_rows = [sanitize_row(r) for r in compute_iht_rows(rfit, design)]
    return {
        "error": None,
        "loglik": float(rfit.loglik),
        "penalty": float(rfit.penalty),
        "goric": -2.0 * (float(rfit.loglik) - float(rfit.penalty)),
        "beta_r": rfit.beta_r,
        "amat": rfit.amat,
        "rhs": rfit.rhs,
        "wt_bar": rfit.wt_bar,
        "rank_ineq": rfit.rank_ineq,
        "neq": rfit.neq,
        "iht_rows": iht_rows,
    }


@jasp.step(cache="auto")
def _anova_or_model_boot_step(
    design: TreatmentDesign,
    boot_betas: np.ndarray,
    amat: np.ndarray,
    rhs: np.ndarray,
    neq: int,
) -> np.ndarray | None:
    """Project unrestricted bootstrap draws onto one restricted model's constraint set."""
    r_list: list[np.ndarray] = []
    for b_idx, b_vec in enumerate(boot_betas):
        if b_idx % 50 == 0:
            jasp.check_cancelled()
        try:
            br, _ = solve_constrained_qp(b_vec, design.cov_xtx, amat, rhs, neq)
            r_list.append(br)
        except Exception:
            continue
    return np.vstack(r_list) if r_list else None


def run_anova_order_restrictions_step(
    df_clean: pl.DataFrame,
    dep_col: str,
    factor_cols: list[str],
    factor_levels: dict[str, list[str]],
    covs: list[str],
    model_terms: list[list[str]],
    wls_weights: np.ndarray | None,
    include_intercept: bool,
    se_type: str,
    restricted_models: list[dict[str, Any]],
    model_comparison: str,
    reference_model: str,
    bootstrap: bool,
    bootstrap_samples: int,
    bootstrap_ci_level: float,
    mm_terms: list[list[str]],
    for_all_summary: bool,
    for_all_iht: bool,
    for_all_mm: bool,
) -> dict[str, Any]:
    """Fit all order-restricted ANOVA/ANCOVA models with per-model & bootstrap step caching."""
    design = _anova_or_design_step(
        df_clean,
        dep_col,
        factor_cols,
        factor_levels,
        covs,
        model_terms,
        wls_weights,
        include_intercept,
        se_type,
    )
    avail_coefs = [aor_rename_coef(nm) for nm in design.coef_names]

    active_models = [
        m for m in (restricted_models or []) if str(m.get("syntax", "")).strip()
    ]
    if not active_models:
        return {"available_coefs": avail_coefs, "fitted": [], "failed": []}

    need_any_boot = bool(bootstrap) and any(
        bool(m_opt.get("summary") or for_all_summary) or bool(m_opt.get("marginalMean") or for_all_mm)
        for m_opt in active_models
    )
    boot_betas: np.ndarray | None = None
    if need_any_boot:
        boot_betas = _anova_or_boot_step(
            df_clean,
            dep_col,
            factor_cols,
            factor_levels,
            covs,
            model_terms,
            wls_weights,
            include_intercept,
            se_type,
            int(bootstrap_samples),
            len(design.beta_unc),
        )

    q_lo = (1.0 - float(bootstrap_ci_level)) / 2.0
    q_hi = 1.0 - q_lo

    fitted: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for idx_m, m_opt in enumerate(active_models):
        m_name = str(m_opt.get("name") or f"Model {idx_m + 1}")
        syntax = str(m_opt.get("syntax") or "")
        want_sum = bool(m_opt.get("summary") or for_all_summary)
        want_iht = bool(m_opt.get("informedHypothesisTest") or for_all_iht)
        want_mm = bool(m_opt.get("marginalMean") or for_all_mm)

        m_res = _anova_or_single_model_step(design, syntax)
        if m_res.get("error"):
            failed.append({"name": m_name, "error": str(m_res["error"])})
            continue

        beta_r = m_res["beta_r"]
        amat = m_res["amat"]
        rhs = m_res["rhs"]
        neq = int(m_res["neq"])

        boot_r: np.ndarray | None = None
        if boot_betas is not None and (want_sum or want_mm):
            boot_r = _anova_or_model_boot_step(design, boot_betas, amat, rhs, neq)

        # Coefficients table
        coef_rows: list[dict[str, Any]] = []
        if boot_r is not None:
            meds = np.median(boot_r, axis=0)
            ses = np.std(boot_r, axis=0, ddof=1)
            los = np.quantile(boot_r, q_lo, axis=0)
            his = np.quantile(boot_r, q_hi, axis=0)
            for c_i, nm in enumerate(avail_coefs):
                coef_rows.append(
                    sanitize_row(
                        {
                            "coef": nm,
                            "estimate": float(meds[c_i]),
                            "se": float(ses[c_i]),
                            "lower": float(los[c_i]),
                            "upper": float(his[c_i]),
                        }
                    )
                )
        else:
            ses = np.sqrt(np.maximum(np.diag(design.cov_unc), 0.0))
            for c_i, nm in enumerate(avail_coefs):
                est = float(beta_r[c_i])
                se = float(ses[c_i])
                t_val = est / se if se > 0.0 else float("nan")
                p_val = 2.0 * float(stats.t.sf(abs(t_val), design.df_res)) if math.isfinite(t_val) else float("nan")
                coef_rows.append(
                    sanitize_row({"coef": nm, "estimate": est, "se": se, "t": t_val, "p": p_val})
                )

        # Restriction matrix rows
        rmat_rows: list[dict[str, Any]] = []
        for r_i in range(amat.shape[0]):
            row = {f"coef{c_i + 1}": float(amat[r_i, c_i]) for c_i in range(len(avail_coefs))}
            row["rhs"] = float(rhs[r_i])
            rmat_rows.append(sanitize_row(row))

        iht_rows = list(m_res["iht_rows"]) if want_iht else []

        # Marginal means
        mm_tables: list[dict[str, Any]] = []
        if want_mm and mm_terms:
            for tvars in mm_terms:
                if not tvars or not all(v in design.factor_levels for v in tvars):
                    continue
                L_grid, lbl_rows, avgd_over = _treatment_emm_matrix(design, tvars)
                mm_rows: list[dict[str, Any]] = []
                if boot_r is not None:
                    b_emms = boot_r @ L_grid.T
                    med_m = np.median(b_emms, axis=0)
                    se_m = np.std(b_emms, axis=0, ddof=1)
                    lo_m = np.quantile(b_emms, q_lo, axis=0)
                    hi_m = np.quantile(b_emms, q_hi, axis=0)
                    for g_i, lbl in enumerate(lbl_rows):
                        mm_rows.append(
                            sanitize_row(
                                {
                                    **lbl,
                                    "lsmean": float(med_m[g_i]),
                                    "SE": float(se_m[g_i]),
                                    "lower.CL": float(lo_m[g_i]),
                                    "upper.CL": float(hi_m[g_i]),
                                }
                            )
                        )
                else:
                    est_m = L_grid @ beta_r
                    vc_m = L_grid @ design.cov_unc @ L_grid.T
                    se_m = np.sqrt(np.maximum(np.diag(vc_m), 0.0))
                    for g_i, lbl in enumerate(lbl_rows):
                        mm_rows.append(
                            sanitize_row({**lbl, "lsmean": float(est_m[g_i]), "SE": float(se_m[g_i])})
                        )
                mm_tables.append(
                    {
                        "vars": tvars,
                        "rows": mm_rows,
                        "avgd_over": avgd_over,
                        "n_boot": int(boot_r.shape[0]) if boot_r is not None else None,
                    }
                )

        fitted.append(
            {
                "name": m_name,
                "want_summary": want_sum,
                "want_iht": want_iht,
                "want_mm": want_mm,
                "loglik": float(m_res["loglik"]),
                "penalty": float(m_res["penalty"]),
                "goric": float(m_res["goric"]),
                "beta_r": beta_r.tolist(),
                "amat": amat.tolist(),
                "rhs": rhs.tolist(),
                "wt_bar": m_res["wt_bar"].tolist(),
                "rank_ineq": m_res["rank_ineq"],
                "neq": neq,
                "coef_rows": coef_rows,
                "rmat_rows": rmat_rows,
                "iht_rows": iht_rows,
                "mm_tables": mm_tables,
                "n_boot": int(boot_r.shape[0]) if boot_r is not None else None,
            }
        )

    # GORIC Model Comparison
    comp_rows: list[dict[str, Any]] = []
    ratio_mat: list[list[float]] = []
    comp_names: list[str] = []
    comp_keys: list[str] = []
    comp_coefs: dict[str, list[float]] = {}
    if fitted:
        n = len(design.y)
        p = len(design.coef_names)
        for fm in fitted:
            comp_keys.append(fm["name"])
            comp_names.append(fm["name"])
            comp_coefs[fm["name"]] = fm["beta_r"]
            comp_rows.append(
                {
                    "model": fm["name"],
                    "modelNames": fm["name"],
                    "loglik": fm["loglik"],
                    "penalty": fm["penalty"],
                    "goric": fm["goric"],
                }
            )

        if model_comparison == "unconstrained":
            ll_u = _ols_loglik(n, design.rss_u)
            pt_u = float(p) + 1.0
            comp_keys.append("unconstrained")
            comp_names.append("Unconstrained")
            comp_coefs["unconstrained"] = design.beta_unc.tolist()
            comp_rows.append(
                {
                    "model": "unconstrained",
                    "modelNames": "Unconstrained",
                    "loglik": ll_u,
                    "penalty": pt_u,
                    "goric": -2.0 * (ll_u - pt_u),
                }
            )
        elif model_comparison == "complement" and len(fitted) == 1:
            fm = fitted[0]
            amat = np.array(fm["amat"], dtype=np.float64)
            rhs = np.array(fm["rhs"], dtype=np.float64)
            wt_b = np.array(fm["wt_bar"], dtype=np.float64)
            beta_c, pt_c = compute_complement_fit(
                design.beta_unc,
                design.cov_xtx,
                amat,
                rhs,
                fm["neq"],
                wt_b,
                fm["rank_ineq"],
                add_sigma=True,
            )
            ll_c = _ols_loglik(n, _rss_of(design, beta_c))
            comp_keys.append("complement")
            comp_names.append("Complement")
            comp_coefs["complement"] = beta_c.tolist()
            comp_rows.append(
                {
                    "model": "complement",
                    "modelNames": "Complement",
                    "loglik": ll_c,
                    "penalty": pt_c,
                    "goric": -2.0 * (ll_c - pt_c),
                }
            )

        gorics = np.array([r["goric"] for r in comp_rows], dtype=np.float64)
        min_g = float(np.min(gorics))
        raw_w = np.exp(-0.5 * (gorics - min_g))
        g_weights = raw_w / float(np.sum(raw_w))
        for i, r in enumerate(comp_rows):
            r["goric.weights"] = float(g_weights[i])

        if len(comp_rows) > 1:
            for i in range(len(comp_rows)):
                row_r = [float(g_weights[i] / max(g_weights[j], 1e-300)) for j in range(len(comp_rows))]
                ratio_mat.append(row_r)
            ref_idx = next((i for i, k in enumerate(comp_keys) if k == reference_model or comp_names[i] == reference_model), None)
            for i, r in enumerate(comp_rows):
                r["ratio"] = float(ratio_mat[i][ref_idx]) if ref_idx is not None else float("nan")
        else:
            comp_rows[0]["ratio"] = 1.0

    active_covs = [c for c in covs if any(c in t for t in model_terms)]
    return {
        "available_coefs": avail_coefs,
        "fitted": fitted,
        "failed": failed,
        "comp_rows": [sanitize_row(r) for r in comp_rows],
        "ratio_mat": ratio_mat,
        "comp_keys": comp_keys,
        "comp_names": comp_names,
        "comp_coefs": comp_coefs,
        "beta_unc": design.beta_unc.tolist(),
        "active_covs": active_covs,
    }


def _fit_rm_multivariate_unrestricted(
    df_clean: pl.DataFrame,
    rm_cells: list[str],
    between_cols: list[str],
    between_levels: dict[str, list[str]],
    between_terms: list[list[str]],
    include_intercept: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], TreatmentDesign]:
    n = df_clean.height
    Y = np.column_stack(
        [df_clean.get_column(c).cast(pl.Float64).to_numpy() for c in rm_cells]
    )
    # Use dummy design helper on first cell purely to build exact treatment X_B
    bet_design = build_treatment_design(
        df_clean,
        rm_cells[0],
        between_cols,
        between_levels,
        [],
        between_terms,
        include_intercept=include_intercept or len(between_terms) == 0,
        se_type="none",
    )
    X_B = bet_design.X
    p_b = X_B.shape[1]
    B_hat, _, _, _ = np.linalg.lstsq(X_B, Y, rcond=None)
    E = Y - X_B @ B_hat
    df_e = max(n - p_b, 1)
    Sigma_E = (E.T @ E) / float(df_e)
    xtx_b_inv = np.linalg.pinv(X_B.T @ X_B)
    V = np.kron(Sigma_E, xtx_b_inv)
    theta = B_hat.T.reshape(-1)  # column-major matching R as.vector(coef(lm))

    if p_b == 1 and not between_terms:
        names = list(rm_cells)
    else:
        names = [f"{cell}:{bn}" for cell in rm_cells for bn in bet_design.coef_names]
    return theta, V, names, bet_design


def _mvn_loglik(theta: np.ndarray, theta_u: np.ndarray, V: np.ndarray) -> float:
    p = len(theta_u)
    sign, logdet = np.linalg.slogdet(2.0 * math.pi * V)
    if sign <= 0.0:
        return float("nan")
    V_inv = np.linalg.pinv(V)
    d = theta - theta_u
    return -0.5 * (float(logdet) + float(d @ V_inv @ d))


@jasp.step(cache="auto")
def _rm_or_unrestricted_step(
    df_clean: pl.DataFrame,
    rm_cells: list[str],
    between_cols: list[str],
    between_levels: dict[str, list[str]],
    between_terms: list[list[str]],
    include_intercept: bool,
) -> dict[str, Any]:
    theta_u, V_u, raw_names, bet_design = _fit_rm_multivariate_unrestricted(
        df_clean, rm_cells, between_cols, between_levels, between_terms, include_intercept
    )
    return {
        "theta_u": theta_u,
        "V_u": V_u,
        "V_inv": np.linalg.pinv(V_u),
        "raw_names": raw_names,
        "bet_design": bet_design,
    }


@jasp.step(cache="always")
def _rm_or_boot_step(
    df_clean: pl.DataFrame,
    rm_cells: list[str],
    between_cols: list[str],
    between_levels: dict[str, list[str]],
    between_terms: list[list[str]],
    include_intercept: bool,
    bootstrap_samples: int,
    p_expected: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded unrestricted multivariate bootstrap draws for RM order restrictions (`cache="always"`)."""
    rng = np.random.default_rng(1)
    n = df_clean.height
    boot_thetas: list[tuple[np.ndarray, np.ndarray]] = []
    for b in range(bootstrap_samples):
        if b % 50 == 0:
            jasp.check_cancelled()
        idx = rng.integers(0, n, size=n)
        df_b = df_clean[idx.tolist()]
        try:
            th_b, V_b, _, _ = _fit_rm_multivariate_unrestricted(
                df_b,
                rm_cells,
                between_cols,
                between_levels,
                between_terms,
                include_intercept,
            )
            if len(th_b) == p_expected:
                boot_thetas.append((th_b, np.linalg.pinv(V_b)))
        except Exception:
            continue
    return boot_thetas


@jasp.step(cache="auto")
def _rm_or_single_model_step(
    unres: dict[str, Any],
    syntax: str,
) -> dict[str, Any]:
    """Fit one RM order-restricted model by syntax only (zero UI name/display/comparison args)."""
    theta_u = unres["theta_u"]
    V_u = unres["V_u"]
    V_inv = unres["V_inv"]
    raw_names = unres["raw_names"]
    try:
        amat, rhs, neq = parse_restriction_syntax(syntax, raw_names)
        theta_r, _ = solve_constrained_qp(theta_u, V_inv, amat, rhs, neq)
        ll = _mvn_loglik(theta_r, theta_u, V_u)
        wt_bar, rank_iq = compute_chibar_weights(amat, neq, V_inv)
        pt = compute_penalty_goric(len(theta_u), neq, wt_bar, rank_iq, add_sigma=False)
    except Exception as exc:
        return {"error": str(exc)}
    return {
        "error": None,
        "loglik": float(ll),
        "penalty": float(pt),
        "gorica": -2.0 * (float(ll) - float(pt)),
        "theta_r": theta_r,
        "amat": amat,
        "rhs": rhs,
        "wt_bar": wt_bar,
        "rank_ineq": rank_iq,
        "neq": neq,
    }


@jasp.step(cache="auto")
def _rm_or_model_boot_step(
    boot_thetas: list[tuple[np.ndarray, np.ndarray]],
    amat: np.ndarray,
    rhs: np.ndarray,
    neq: int,
) -> np.ndarray | None:
    """Project RM unrestricted bootstrap draws onto one restricted model's constraint set."""
    r_list: list[np.ndarray] = []
    for b_idx, (th_b, Vb_inv) in enumerate(boot_thetas):
        if b_idx % 50 == 0:
            jasp.check_cancelled()
        try:
            br, _ = solve_constrained_qp(th_b, Vb_inv, amat, rhs, neq)
            r_list.append(br)
        except Exception:
            continue
    return np.vstack(r_list) if r_list else None


def run_rm_order_restrictions_step(
    df_clean: pl.DataFrame,
    rm_cells: list[str],
    rm_factors: list[dict[str, Any]],
    between_cols: list[str],
    between_levels: dict[str, list[str]],
    between_terms: list[list[str]],
    include_intercept: bool,
    restricted_models: list[dict[str, Any]],
    model_comparison: str,
    reference_model: str,
    bootstrap: bool,
    bootstrap_samples: int,
    bootstrap_ci_level: float,
    mm_terms: list[list[str]],
    for_all_summary: bool,
    for_all_mm: bool,
) -> dict[str, Any]:
    """Fit RM-ANOVA order-restricted hypotheses using GORICA with per-model & bootstrap step caching."""
    unres = _rm_or_unrestricted_step(
        df_clean, rm_cells, between_cols, between_levels, between_terms, include_intercept
    )
    theta_u = unres["theta_u"]
    V_u = unres["V_u"]
    V_inv = unres["V_inv"]
    raw_names = unres["raw_names"]
    bet_design = unres["bet_design"]
    avail_coefs = [aor_rename_coef(nm) for nm in raw_names]

    active_models = [
        m for m in (restricted_models or []) if str(m.get("syntax", "")).strip()
    ]
    if not active_models:
        return {"available_coefs": avail_coefs, "fitted": [], "failed": []}

    need_any_boot = bool(bootstrap) and any(
        bool(m_opt.get("summary") or for_all_summary) or bool(m_opt.get("marginalMean") or for_all_mm)
        for m_opt in active_models
    )
    boot_thetas: list[tuple[np.ndarray, np.ndarray]] = []
    if need_any_boot:
        boot_thetas = _rm_or_boot_step(
            df_clean,
            rm_cells,
            between_cols,
            between_levels,
            between_terms,
            include_intercept,
            int(bootstrap_samples),
            len(theta_u),
        )

    q_lo = (1.0 - float(bootstrap_ci_level)) / 2.0
    q_hi = 1.0 - q_lo

    fitted: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for idx_m, m_opt in enumerate(active_models):
        m_name = str(m_opt.get("name") or f"Model {idx_m + 1}")
        syntax = str(m_opt.get("syntax") or "")
        want_sum = bool(m_opt.get("summary") or for_all_summary)
        want_mm = bool(m_opt.get("marginalMean") or for_all_mm)

        m_res = _rm_or_single_model_step(unres, syntax)
        if m_res.get("error"):
            failed.append({"name": m_name, "error": str(m_res["error"])})
            continue

        theta_r = m_res["theta_r"]
        amat = m_res["amat"]
        rhs = m_res["rhs"]
        neq = int(m_res["neq"])

        boot_r: np.ndarray | None = None
        if boot_thetas and (want_sum or want_mm):
            boot_r = _rm_or_model_boot_step(boot_thetas, amat, rhs, neq)

        coef_rows: list[dict[str, Any]] = []
        if boot_r is not None:
            meds = np.median(boot_r, axis=0)
            ses = np.std(boot_r, axis=0, ddof=1)
            los = np.quantile(boot_r, q_lo, axis=0)
            his = np.quantile(boot_r, q_hi, axis=0)
            for c_i, nm in enumerate(avail_coefs):
                coef_rows.append(
                    sanitize_row(
                        {
                            "coef": nm,
                            "estimate": float(meds[c_i]),
                            "se": float(ses[c_i]),
                            "lower": float(los[c_i]),
                            "upper": float(his[c_i]),
                        }
                    )
                )
        else:
            for c_i, nm in enumerate(avail_coefs):
                coef_rows.append(sanitize_row({"coef": nm, "estimate": float(theta_r[c_i])}))

        rmat_rows: list[dict[str, Any]] = []
        for r_i in range(amat.shape[0]):
            row = {f"coef{c_i + 1}": float(amat[r_i, c_i]) for c_i in range(len(avail_coefs))}
            row["rhs"] = float(rhs[r_i])
            rmat_rows.append(sanitize_row(row))

        mm_tables: list[dict[str, Any]] = []
        if want_mm and mm_terms:
            valid_vars = {str(f["name"]) for f in rm_factors} | set(between_cols)
            for tvars in mm_terms:
                if not tvars or not all(v in valid_vars for v in tvars):
                    continue
                L_grid, lbl_rows, avgd_over = _rm_emm_matrix(
                    rm_factors, rm_cells, bet_design, tvars
                )
                mm_rows: list[dict[str, Any]] = []
                if boot_r is not None:
                    b_emms = boot_r @ L_grid.T
                    med_m = np.median(b_emms, axis=0)
                    se_m = np.std(b_emms, axis=0, ddof=1)
                    lo_m = np.quantile(b_emms, q_lo, axis=0)
                    hi_m = np.quantile(b_emms, q_hi, axis=0)
                    for g_i, lbl in enumerate(lbl_rows):
                        mm_rows.append(
                            sanitize_row(
                                {
                                    **lbl,
                                    "lsmean": float(med_m[g_i]),
                                    "SE": float(se_m[g_i]),
                                    "lower.CL": float(lo_m[g_i]),
                                    "upper.CL": float(hi_m[g_i]),
                                }
                            )
                        )
                else:
                    est_m = L_grid @ theta_r
                    for g_i, lbl in enumerate(lbl_rows):
                        mm_rows.append(sanitize_row({**lbl, "lsmean": float(est_m[g_i])}))
                mm_tables.append(
                    {
                        "vars": tvars,
                        "rows": mm_rows,
                        "avgd_over": avgd_over,
                        "n_boot": int(boot_r.shape[0]) if boot_r is not None else None,
                    }
                )

        fitted.append(
            {
                "name": m_name,
                "want_summary": want_sum,
                "want_mm": want_mm,
                "loglik": float(m_res["loglik"]),
                "penalty": float(m_res["penalty"]),
                "gorica": float(m_res["gorica"]),
                "theta_r": theta_r.tolist(),
                "amat": amat.tolist(),
                "rhs": rhs.tolist(),
                "wt_bar": m_res["wt_bar"].tolist(),
                "rank_ineq": m_res["rank_ineq"],
                "neq": neq,
                "coef_rows": coef_rows,
                "rmat_rows": rmat_rows,
                "mm_tables": mm_tables,
                "n_boot": int(boot_r.shape[0]) if boot_r is not None else None,
            }
        )

    comp_rows: list[dict[str, Any]] = []
    ratio_mat: list[list[float]] = []
    comp_keys: list[str] = []
    comp_names: list[str] = []
    comp_coefs: dict[str, list[float]] = {}
    if fitted:
        p = len(theta_u)
        for fm in fitted:
            comp_keys.append(fm["name"])
            comp_names.append(fm["name"])
            comp_coefs[fm["name"]] = fm["theta_r"]
            comp_rows.append(
                {
                    "model": fm["name"],
                    "modelNames": fm["name"],
                    "loglik": fm["loglik"],
                    "penalty": fm["penalty"],
                    "gorica": fm["gorica"],
                }
            )
        if model_comparison == "unconstrained":
            ll_u = _mvn_loglik(theta_u, theta_u, V_u)
            pt_u = float(p)
            comp_keys.append("unconstrained")
            comp_names.append("Unconstrained")
            comp_coefs["unconstrained"] = theta_u.tolist()
            comp_rows.append(
                {
                    "model": "unconstrained",
                    "modelNames": "Unconstrained",
                    "loglik": ll_u,
                    "penalty": pt_u,
                    "gorica": -2.0 * (ll_u - pt_u),
                }
            )
        elif model_comparison == "complement" and len(fitted) == 1:
            fm = fitted[0]
            amat = np.array(fm["amat"], dtype=np.float64)
            rhs = np.array(fm["rhs"], dtype=np.float64)
            wt_b = np.array(fm["wt_bar"], dtype=np.float64)
            theta_c, pt_c = compute_complement_fit(
                theta_u,
                V_inv,
                amat,
                rhs,
                fm["neq"],
                wt_b,
                fm["rank_ineq"],
                add_sigma=False,
            )
            ll_c = _mvn_loglik(theta_c, theta_u, V_u)
            comp_keys.append("complement")
            comp_names.append("Complement")
            comp_coefs["complement"] = theta_c.tolist()
            comp_rows.append(
                {
                    "model": "complement",
                    "modelNames": "Complement",
                    "loglik": ll_c,
                    "penalty": pt_c,
                    "gorica": -2.0 * (ll_c - pt_c),
                }
            )

        goricas = np.array([r["gorica"] for r in comp_rows], dtype=np.float64)
        min_g = float(np.min(goricas))
        raw_w = np.exp(-0.5 * (goricas - min_g))
        g_weights = raw_w / float(np.sum(raw_w))
        for i, r in enumerate(comp_rows):
            r["gorica.weights"] = float(g_weights[i])

        if len(comp_rows) > 1:
            for i in range(len(comp_rows)):
                row_r = [float(g_weights[i] / max(g_weights[j], 1e-300)) for j in range(len(comp_rows))]
                ratio_mat.append(row_r)
            ref_idx = next((i for i, k in enumerate(comp_keys) if k == reference_model or comp_names[i] == reference_model), None)
            for i, r in enumerate(comp_rows):
                r["ratio"] = float(ratio_mat[i][ref_idx]) if ref_idx is not None else float("nan")
        else:
            comp_rows[0]["ratio"] = 1.0

    return {
        "available_coefs": avail_coefs,
        "fitted": fitted,
        "failed": failed,
        "comp_rows": [sanitize_row(r) for r in comp_rows],
        "ratio_mat": ratio_mat,
        "comp_keys": comp_keys,
        "comp_names": comp_names,
        "comp_coefs": comp_coefs,
        "theta_unc": theta_u.tolist(),
    }


def emit_order_restrictions_report(
    res: dict[str, Any],
    *,
    is_rm: bool,
    show_available_coefs: bool,
    model_comparison: str,
    show_weights: bool,
    reference_model: str,
    show_matrix: bool,
    show_coefs_comparison: bool,
    highlight_coefs: bool,
    bootstrap_ci_level: float,
    report: Any,
) -> None:
    """Emit all Order Restricted Hypotheses tables/notes cleanly into JASP report."""
    avail_coefs = res.get("available_coefs", [])
    if show_available_coefs and avail_coefs:
        md_items = "\n".join(f"- `{c}`" for c in avail_coefs)
        report.text(
            "order_restrictions/available_coefficients",
            md_items,
            title="Available Coefficients for Restriction Syntax",
            fmt="markdown",
        )

    fitted = res.get("fitted", [])
    failed = res.get("failed", [])
    if not fitted and failed:
        msgs = "; ".join(f"{f['name']}: {f['error']}" for f in failed)
        report.callout(
            "order_restrictions/error",
            f"Could not fit any of the specified restricted models: {msgs}",
            level="warning",
        )
        return
    if not fitted:
        return

    crit_key = "gorica" if is_rm else "goric"
    crit_title = "GORICA" if is_rm else "GORIC"
    wt_key = f"{crit_key}.weights"

    comp_rows = res.get("comp_rows", [])
    if comp_rows:
        cols = [
            jasp.TableColumn(key="modelNames", label="Model", type="string"),
            jasp.TableColumn(key="loglik", label="Log-likelihood", type="number"),
            jasp.TableColumn(key="penalty", label="Penalty", type="number"),
            jasp.TableColumn(key=crit_key, label=crit_title, type="number"),
            jasp.TableColumn(key=wt_key, label="Weight", type="number"),
        ]
        if show_weights:
            cols.append(jasp.TableColumn(key="ratio", label="Weights ratio", type="number"))
        notes = [
            f'Weights ratios indicate the relative weight for each model against "{reference_model}".'
        ]
        if failed:
            notes.append(
                f"Excluded models: {', '.join(f['name'] for f in failed)}."
            )
        ckeys = [c.key for c in cols]
        report.table(
            "order_restrictions/model_comparison",
            "Order Restricted Model Comparison",
            columns=cols,
            rows=[sanitize_row({k: r.get(k) for k in ckeys}) for r in comp_rows],
            footnotes=make_footnotes(notes, "fn_or_mc"),
        )

    ratio_mat = res.get("ratio_mat", [])
    comp_names = res.get("comp_names", [])
    comp_keys = res.get("comp_keys", [])
    if show_matrix and ratio_mat and len(comp_names) > 1:
        mat_cols = [jasp.TableColumn(key="model", label="Model", type="string")]
        for ck, cnm in zip(comp_keys, comp_names):
            mat_cols.append(
                jasp.TableColumn(key=f"vs_{ck}", label=cnm, overtitle="vs.", type="number")
            )
        mat_rows = []
        for i, cnm in enumerate(comp_names):
            row: dict[str, Any] = {"model": cnm}
            for j, ck in enumerate(comp_keys):
                row[f"vs_{ck}"] = ratio_mat[i][j]
            mat_rows.append(sanitize_row(row))
        report.table(
            "order_restrictions/relative_weights",
            f"Relative {crit_title}-Weights",
            columns=mat_cols,
            rows=mat_rows,
        )

    comp_coefs = res.get("comp_coefs", {})
    if show_coefs_comparison and comp_coefs:
        cc_cols = [jasp.TableColumn(key="coef", label="Coefficient", type="string")]
        for ck, cnm in zip(comp_keys, comp_names):
            cc_cols.append(jasp.TableColumn(key=f"m_{ck}", label=cnm, type="number"))
        unc_vec = res.get("theta_unc" if is_rm else "beta_unc", [])
        cc_rows = []
        differs = False
        for c_i, cnm in enumerate(avail_coefs):
            row = {"coef": cnm}
            for ck in comp_keys:
                val = float(comp_coefs[ck][c_i])
                row[f"m_{ck}"] = val
                if highlight_coefs and c_i < len(unc_vec) and abs(val - float(unc_vec[c_i])) > 1e-6:
                    differs = True
            cc_rows.append(sanitize_row(row))
        notes = ["\u2020 Restricted coefficients differ from unconstrained estimates."] if differs else []
        report.table(
            "order_restrictions/coefficients_comparison",
            "Coefficients Comparison",
            columns=cc_cols,
            rows=cc_rows,
            footnotes=make_footnotes(notes, "fn_or_cc"),
        )

    ci_pct = int(round(bootstrap_ci_level * 100))
    for idx_m, fm in enumerate(fitted):
        m_name = fm["name"]
        m_slug = f"m{idx_m + 1}"
        if fm.get("want_summary"):
            rmat_cols = [
                jasp.TableColumn(
                    key=f"coef{c_i + 1}",
                    label=cnm,
                    overtitle="Left-hand side (lhs)",
                    type="number",
                )
                for c_i, cnm in enumerate(avail_coefs)
            ] + [jasp.TableColumn(key="rhs", label="Right-hand side (rhs)", type="number")]
            rkeys = [c.key for c in rmat_cols]
            report.table(
                f"order_restrictions/{m_slug}/restriction_matrix",
                f"Restriction Matrix \u2014 {m_name}",
                columns=rmat_cols,
                rows=[sanitize_row({k: r.get(k) for k in rkeys}) for r in fm["rmat_rows"]],
            )

            c_rows = fm["coef_rows"]
            c_cols = [
                jasp.TableColumn(key="coef", label="Coefficient", type="string"),
                jasp.TableColumn(key="estimate", label="Estimate", type="number"),
            ]
            if c_rows and "se" in c_rows[0]:
                c_cols.append(jasp.TableColumn(key="se", label="SE", type="number"))
            if c_rows and "t" in c_rows[0]:
                c_cols.append(jasp.TableColumn(key="t", label="t", type="number"))
            if c_rows and "p" in c_rows[0]:
                c_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue"))
            c_notes = []
            if fm.get("n_boot") is not None:
                c_cols.extend(
                    [
                        jasp.TableColumn(key="lower", label="Lower", overtitle=f"{ci_pct}% CI", type="number"),
                        jasp.TableColumn(key="upper", label="Upper", overtitle=f"{ci_pct}% CI", type="number"),
                    ]
                )
                c_notes.append(f"Estimates based on {fm['n_boot']} successful bootstrap replicates.")
            ck_m = [c.key for c in c_cols]
            report.table(
                f"order_restrictions/{m_slug}/coefficients",
                f"Coefficients \u2014 {m_name}",
                columns=c_cols,
                rows=[sanitize_row({k: r.get(k) for k in ck_m}) for r in c_rows],
                footnotes=make_footnotes(c_notes, f"fn_or_c_{m_slug}"),
            )

        if fm.get("want_iht") and fm.get("iht_rows"):
            iht_cols = [
                jasp.TableColumn(key="typeName", label="Hypothesis", type="string", combineAbove=True),
                jasp.TableColumn(key="test", label="Test", type="string"),
                jasp.TableColumn(key="stat", label="Test Statistic", type="number"),
                jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
            ]
            ikeys = [c.key for c in iht_cols]
            report.table(
                f"order_restrictions/{m_slug}/iht",
                f"Informative Hypothesis Tests \u2014 {m_name}",
                columns=iht_cols,
                rows=[sanitize_row({k: r.get(k) for k in ikeys}) for r in fm["iht_rows"]],
            )

        if fm.get("want_mm") and fm.get("mm_tables"):
            active_covs = res.get("active_covs", [])
            for mm_t in fm["mm_tables"]:
                tvars = mm_t["vars"]
                v_slug = "_".join(tvars)
                mm_cols = [
                    jasp.TableColumn(key=v, label=v, type="string", combineAbove=True)
                    for v in tvars
                ]
                mm_cols.append(jasp.TableColumn(key="lsmean", label="Marginal Mean", type="number"))
                rows_m = mm_t["rows"]
                if rows_m and "SE" in rows_m[0]:
                    mm_cols.append(jasp.TableColumn(key="SE", label="SE", type="number"))
                mm_notes: list[str] = []
                if mm_t.get("n_boot") is not None:
                    mm_cols.extend(
                        [
                            jasp.TableColumn(key="lower.CL", label="Lower", overtitle=f"{ci_pct}% CI", type="number"),
                            jasp.TableColumn(key="upper.CL", label="Upper", overtitle=f"{ci_pct}% CI", type="number"),
                        ]
                    )
                    mm_notes.append(f"Estimates based on {mm_t['n_boot']} successful bootstrap replicates.")
                if mm_t.get("avgd_over"):
                    mm_notes.append(f"Results are averaged over the levels of: {', '.join(mm_t['avgd_over'])}.")
                if active_covs:
                    mm_notes.append(f"Covariates ({', '.join(active_covs)}) held fixed at their mean values.")
                report.table(
                    f"order_restrictions/{m_slug}/mm_{v_slug}",
                    f"Marginal Means \u2014 {m_name} ({' * '.join(tvars)})",
                    columns=mm_cols,
                    rows=rows_m,
                    footnotes=make_footnotes(mm_notes, f"fn_or_mm_{m_slug}_{v_slug}"),
                )
