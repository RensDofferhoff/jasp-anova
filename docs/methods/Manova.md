# Methods Card: Multivariate Analysis of Variance (`Manova`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, sequential Type I SSP decomposition, Pillai / Wilks / Hotelling–Lawley / Roy multivariate test statistics and exact F-approximations, univariate ANOVA tables, Box's M and Villaseñor-Alva & González-Estrada multivariate Shapiro–Wilk assumption tests, and footnotes in `jasp-anova` (`src/jasp_anova/{manova.py, _common.py}`) onto **`jasp-stats`** ([Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `Manova`
- **Source:** `python/modules/jasp-anova/src/jasp_anova/{manova.py, _common.py}`
- **Core `jasp-stats` Primitives:** `multivariate_shapiro`, `vovk_sellke_mpr` ([Ch. 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)), `build_design_matrix` ([Ch. 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md))
- **Reference R Implementation:** `jaspAnova` (`manova.R`) + `stats::manova`, `stats:::summary.manova`, `stats::summary.aov`, `biotools::boxM`, `mvShapiroTest::mvshapiro.test`

---

## 1. Statistical Models, Test Statistics & Formulas

Given $n$ complete observations on $p \ge 2$ continuous dependent variables stacked in $Y \in \mathbb{R}^{n \times p}$ and fixed factors coded with R `contr.sum` in $X \in \mathbb{R}^{n \times m}$ (`build_design_matrix(..., contrast="sum", intercept=True)`), `_manova_fit_step` fits the multivariate general linear model $Y = X B + E$, $\mathrm{vec}(E) \sim \mathcal{N}(0, \Sigma \otimes I_n)$.

### 1.1 Scale-Normalized Sequential Type I SSP Decomposition (`_manova_fit_step`)

To guarantee invariance under extreme or heterogeneous dependent-variable scales (e.g., $10^{200}$ mixed with $10^{-200}$), each column of $Y$ is normalized by `y_col_scales` ($c_j = \max_i \lvert Y_{ij} \rvert$) to form $Y_s$. Matching R `stats::summary.manova`, sequential orthogonalization via column-scaled SVD (`orth_basis`) extracts incremental orthonormal bases $Q_t \in \mathbb{R}^{n \times q_t}$ for `(Intercept)` followed by each term in `modelTerms`:

```math
H_t = (Q_t^\top Y_s)^\top (Q_t^\top Y_s),
\qquad
q_t = \mathrm{rank}(Q_t),
\qquad
E = R^\top R,
\qquad
R = Y_s - Q_{\mathrm{acc}} Q_{\mathrm{acc}}^\top Y_s,
\qquad
\mathrm{df}_{\mathrm{res}} = n - \mathrm{rank}(Q_{\mathrm{acc}}).
\tag{1}
```

Following R `stats:::summary.manova`, $E$ and $H_t$ are conditioned by $D = \mathrm{diag}(1/s_1, \dots, 1/s_p)$ where $s_j = \sqrt{E_{jj}}$ (reset to $1$ if $s_j < 10^{-6}\sqrt{E_{jj} + \sum_t H_{t,jj}}$), yielding eigenvalues $\lambda_1, \dots, \lambda_p$ of $(D E D)^{-1} (D H_t D)$.

### 1.2 Multivariate Test Statistics & Exact R F-Approximations (`_multivariate_test_stats`)

For a term with hypothesis degrees of freedom $q = q_t$, error degrees of freedom $\nu = \mathrm{df}_{\mathrm{res}}$, and $p$ responses, define $s = \min(p, q)$, $m = \frac{1}{2}(\lvert p - q \rvert - 1)$, and $n' = \frac{1}{2}(\nu - p - 1)$:

- **Pillai's Trace (`testPillai`, default):**
```math
V = \sum_{j=1}^p \frac{\lambda_j}{1 + \lambda_j},
\qquad
\mathrm{df}_1 = s(2m + s + 1),
\qquad
\mathrm{df}_2 = s(2n' + s + 1),
\qquad
F = \frac{2n' + s + 1}{2m + s + 1}\,\frac{V}{s - V}.
\tag{2}
```
- **Wilks' Lambda (`testWilks`, Rao's F-approximation):** Let $t_1 = \nu - \frac{1}{2}(p - q + 1)$, $t_2 = \frac{pq - 2}{4}$, and $t_3 = \sqrt{\frac{(pq)^2 - 4}{p^2 + q^2 - 5}}$ when $p^2 + q^2 - 5 > 0$ (else $1$):
```math
\Lambda = \prod_{j=1}^p \frac{1}{1 + \lambda_j},
\qquad
\mathrm{df}_1 = p q,
\qquad
\mathrm{df}_2 = t_1 t_3 - 2 t_2,
\qquad
F = \frac{\bigl(\Lambda^{-1/t_3} - 1\bigr)\,\mathrm{df}_2}{\mathrm{df}_1}.
\tag{3}
```
- **Hotelling–Lawley Trace (`testHotellingLawley`):**
```math
T = \sum_{j=1}^p \lambda_j,
\qquad
\mathrm{df}_1 = s(2m + s + 1),
\qquad
\mathrm{df}_2 = 2(s n' + 1),
\qquad
F = \frac{2(s n' + 1)\, T}{s^2 (2m + s + 1)}.
\tag{4}
```
- **Roy's Largest Root (`testRoy`):**
```math
\theta = \max_{1 \le j \le p} \lambda_j,
\qquad
\mathrm{df}_1 = \max(p, q),
\qquad
\mathrm{df}_2 = \nu - \max(p, q) + q,
\qquad
F = \frac{\mathrm{df}_2\,\theta}{\mathrm{df}_1}.
\tag{5}
```

All four tests evaluate $p = S_{F, \mathrm{df}_1, \mathrm{df}_2}(F)$. Optional univariate ANOVA tables (`anovaTables = True`) extract diagonal entries $\mathrm{SS}_{t,j} = c_j^2 H_{t,jj}$ and $\mathrm{SS}_{\mathrm{res},j} = c_j^2 E_{jj}$ with $F_{t,j} = (\mathrm{SS}_{t,j}/q_t)/(\mathrm{SS}_{\mathrm{res},j}/\mathrm{df}_{\mathrm{res}})$.

### 1.3 Multivariate Assumption Checks (`_manova_boxm_step`, `_manova_shapiro_step`)

- **Box's M-Test for Homogeneity of Covariance Matrices:** Across $g \ge 2$ cells defined by all combinations of `fixedFactors`, with cell degrees of freedom $\nu_k = n_k - 1 \ge p$, cell sample covariances $S_k$ (on mean-centered, column-scaled $Y_s$), and pooled covariance $S_{\mathrm{pool}} = (\sum_k \nu_k S_k) / \nu_{\mathrm{tot}}$ ($\nu_{\mathrm{tot}} = \sum_k \nu_k$):
```math
-2\ln M = \nu_{\mathrm{tot}}\ln\lvert S_{\mathrm{pool}}\rvert - \sum_{k=1}^g \nu_k \ln\lvert S_k\rvert,
\qquad
c_1 = \frac{2 p^2 + 3 p - 1}{6(p + 1)(g - 1)}\left(\sum_{k=1}^g \frac{1}{\nu_k} - \frac{1}{\nu_{\mathrm{tot}}}\right),
\tag{6}
```
```math
\chi^2 = (-2\ln M)(1 - c_1),
\qquad
\mathrm{df} = \frac{p(p + 1)}{2}(g - 1),
\qquad
p = S_{\chi^2,\mathrm{df}}(\chi^2).
\tag{7}
```
- **Generalized Shapiro–Wilk Test for Multivariate Normality (`multivariate_shapiro`):** Matching Villaseñor-Alva & González-Estrada (2009) (`mvShapiroTest`), whitens $Y$ to $Z = (Y - \bar{y}) S^{-1/2}$ via symmetric eigendecomposition (`np.linalg.eigh`), averages the $p$ univariate Shapiro–Wilk statistics $W^{\ast} = \frac{1}{p}\sum_{j=1}^p W(Z_{\cdot j})$, and computes the log-normal tail probability using Royston's mean/variance polynomials (valid for $12 \le n \le 5000$ and $n > p$).

---

## 2. QML Option Mapping & Defaults

| UI / QML Option (Python Field) | Default | Mathematical Role & Dispatch |
|---|---|---|
| `dependent` | `[]` | $\ge 2$ continuous dependent variables ($p \ge 2$). |
| `fixedFactors` | `[]` | $\ge 1$ categorical fixed factor (`min_levels=2`). |
| `randomFactors`, `components` | `[]`, `[]` | Accepted in `ManovaOptions` for QML schema compatibility; `manova()` builds design terms exclusively from `fixedFactors`. |
| `modelTerms` | `[]` *(auto)* | List of `{components, isNuisance}`; defaults to full factorial of `fixedFactors` (`default_model_terms`). |
| `includeIntercept` | `True` | Includes the `(Intercept)` row in MANOVA and univariate ANOVA tables. |
| `testPillai` | `True` | Emits `MANOVA: Pillai Test` table (also default fallback if all four test flags are `False`). |
| `testWilks` | `False` | Emits `MANOVA: Wilks Test` table. |
| `testHotellingLawley` | `False` | Emits `MANOVA: Hotelling-Lawley Test` table. |
| `testRoy` | `False` | Emits `MANOVA: Roy Test` table. |
| `anovaTables` | `False` | Emits one univariate Type I `ANOVA: <dv>` table per dependent variable. |
| `vovkSellke` | `False` | Appends `VS-MPR` column (`vovk_sellke_mpr`) to all MANOVA and univariate ANOVA tables (blank on `Residuals`). |
| `boxMTest` | `False` | Emits Box's M-test table (`_manova_boxm_step`). |
| `shapiroTest` | `False` | Emits Multivariate Shapiro–Wilk table (`_manova_shapiro_step`). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Readiness & listwise filtering:** Requires $\ge 2$ `dependent` variables and $\ge 1$ `fixedFactors` (otherwise emits info callout `hint`). Retains rows where all `dependent` columns are finite and all `fixedFactors` are non-null; raises `ValueError` if $n < p + 2$, `modelTerms` is empty, $\mathrm{df}_{\mathrm{res}} \le 0$, or `matrix_rank(SS_res) < p`.
2. **Factor-level ordering:** Preserves `jasp.factor_levels` order inside `build_design_matrix`. Box's M groups rows by combinations of all `fixedFactors`.
3. **Assumption check guardrails (non-fatal footnotes):**
   - **Box's M:** Returns `NaN` with explanatory footnote when $< 2$ groups exist, any subgroup has $n_k - 1 < p$, or any group/pooled covariance matrix is singular (`slogdet <= 0`).
   - **Multivariate Shapiro–Wilk:** Returns `NaN` with footnote when $n \notin [12, 5000]$, $n \le p$, or dependent variables are collinear (`evals <= max_ev * 1e-12`).
4. **D11 token safety & `@jasp.step(cache="auto")` caching:** Display names decode via `build_display_map` (`term_display_str` with `" ✻ "`), and node IDs sanitize via `clean_slug`. The three cached steps (`_manova_fit_step`, `_manova_boxm_step`, `_manova_shapiro_step`) are decoupled so toggling `testWilks`, `anovaTables`, `vovkSellke`, `boxMTest`, or `shapiroTest` reuses the cached MANOVA fit without recomputing SSPs.

---

## 4. Output Tables, Plots, Effect Sizes & Footnotes

- **MANOVA Tables (`manova/<Pillai|Wilks|Hotelling-Lawley|Roy>`):** `[Cases, df, Approx. F, <TestName>, Num df, Den df, p, (VS-MPR)]` with final `Residuals` row (`df = df_res`, other columns blank).
- **Univariate ANOVA Tables (`anova/<slug>`, when `anovaTables = True`):** One table per DV `[Cases, Sum of Squares, df, Mean Square, F, p, (VS-MPR)]` plus `Residuals`.
- **Assumptions:**
  - `assumptions/boxm` (*"Box's M-test for Homogeneity of Covariance Matrices"*): `[χ², df, p]` + failure footnote if uncomputable.
  - `assumptions/shapiro` (*"Shapiro-Wilk Test for Multivariate Normality"*): `[Shapiro-Wilk, p]` + sample-size or collinearity footnote if uncomputable.
- **Plots:** None (MANOVA produces tabular output only).

---

## 5. Known Differences vs. `jaspAnova` R & R `stats` / `biotools` / `mvShapiroTest`

| Area | `jaspAnova` R + `stats::manova` / `biotools` / `mvShapiroTest` | `jasp-anova` (`Manova`) |
|---|---|---|
| **Type I Sequential SSP Parity** | `stats::manova` + `summary.manova` always computes Type I sequential sums of squares and cross-products (no Type II/III option). | Matches `stats::summary.manova` Type I sequential QR/SVD SSPs and exact conditioning matrix $D$, reproducing all four test statistics and univariate `summary.aov` tables. |
| **Extreme & Heterogeneous DV Scales** | Direct `manova()` and `biotools::boxM()` can report false singularity when DVs differ by $> 10^8$ in magnitude or exceed $10^{150}$. | Column-scales $Y$ before SSP decomposition, Box's M, and `multivariate_shapiro` (automatically normalizing columns when column-scale ratio exceeds $10^6$). |
| **Random Factors Option** | `jaspAnova` MANOVA UI does not use random-effects strata. | `randomFactors` is accepted in `ManovaOptions` for QML compatibility but ignored when constructing design terms (`all_facs = fixedFactors`). |
