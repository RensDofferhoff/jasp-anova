# Methods Card: Repeated Measures ANOVA (`AnovaRepeatedMeasures`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, multivariate split-plot orthonormal projections, Mauchly sphericity tests and Greenhouse–Geisser / Huynh–Feldt corrections, pooled vs. unpooled EMMs/contrasts/post-hoc tests, simple main effects, Friedman/Conover nonparametrics, GORICA order-restricted hypotheses, tables, plots, and footnotes in `jasp-anova` (`src/jasp_anova/{rm_anova.py, _common.py, order_restrictions.py}`) onto **`jasp-stats`** ([Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), and [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `AnovaRepeatedMeasures`
- **Source:** `python/modules/jasp-anova/src/jasp_anova/{rm_anova.py, _common.py, order_restrictions.py}`
- **Core `jasp-stats` Primitives:** `safe_std`, `p_adjust`, `vovk_sellke_mpr` ([Ch. 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)), `levene_test`, `bca_ci_from_samples` ([Ch. 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)), `build_design_matrix`, `build_contrast_matrix`, `helmert_contrast_matrix` ([Ch. 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md))
- **Reference R Implementation:** `jaspAnova` (`anovarepeatedmeasures.R`, `commonAnova.R`, `commonOrdinalRestrictions.R`) + `afex::aov_car`, `car::Anova`, `stats:::mauchly.test.SSD`, `emmeans` (`emmeans`, `eff_size`), `stats::friedman.test`, `PMCMRplus::frdAllPairsConoverTest`, `restriktor` (`goric`)

---

## 1. Statistical Models, Test Statistics & Formulas

Given $n$ complete subjects observed across $m = \prod_{r=1}^R k_r$ repeated-measures cells stored in wide matrix $Y \in \mathbb{R}^{n \times m}$ (rescaled to $Y_s = Y / y_{\mathrm{scale}}$ where $y_{\mathrm{scale}} = \max \lvert Y \rvert$) and between-subject design matrix $X_B \in \mathbb{R}^{n \times p_B}$ coded via `contr.sum` (`build_design_matrix(..., contrast="sum", intercept=True)`), `_rm_anova_core_impl` fits the multivariate linear model $Y = X_B B + E$.

### 1.1 Orthonormal Within-Subject Strata & Type I/II/III Sums of Squares (`_orthonormal_within_basis`, `_ssp_for_between_terms`)

For each within-subject factor $f$ with $k_f$ levels, let $q_{0,f} = k_f^{-1/2}\mathbf{1}_{k_f}$ and let $Q_{\mathrm{eff},f} \in \mathbb{R}^{k_f \times (k_f - 1)}$ be the thin QR orthonormal basis of `helmert_contrast_matrix(k_f)`. Kronecker products construct:
- **Between-subjects projection:** $q_B = \bigotimes_{f=1}^R q_{0,f} \in \mathbb{R}^{m \times 1}$.
- **Within-subject stratum $S$:** $Q_S = \bigotimes_{f=1}^R M_{f,S} \in \mathbb{R}^{m \times p_S}$, where $M_{f,S} = Q_{\mathrm{eff},f}$ if $f \in S$ and $q_{0,f}$ otherwise.

Let $\mathrm{SSPE} = E^\top E$ ($\mathrm{df}_B = n - \mathrm{rank}(X_B)$), $H_{\mathrm{int}}$ be the intercept SSP matrix, and $H_b$ ($\mathrm{df}_b$) be the Type I, II, or III between-subjects hypothesis SSP matrix for each between term $b$. Then:

```math
\mathrm{SS}_{\mathrm{err},S} = \mathrm{tr}\!\bigl(Q_S^\top \mathrm{SSPE}\, Q_S\bigr),
\quad
\mathrm{df}_{\mathrm{err},S} = p_S\,\mathrm{df}_B,
\quad
\mathrm{SS}_S = \mathrm{tr}\!\bigl(Q_S^\top H_{\mathrm{int}} Q_S\bigr),
\quad
\mathrm{SS}_{S:b} = \mathrm{tr}\!\bigl(Q_S^\top H_b Q_S\bigr),
\tag{1}
```

with $\mathrm{df}_S = p_S$, $\mathrm{df}_{S:b} = p_S \mathrm{df}_b$, and between-subjects sums of squares $\mathrm{SS}_b = q_B^\top H_b q_B$, $\mathrm{SS}_{\mathrm{err},B} = q_B^\top \mathrm{SSPE} q_B$ ($\mathrm{df}_{\mathrm{err},B} = \mathrm{df}_B$).

### 1.2 Sphericity Tests & Epsilon Corrections ($p_S \ge 2$)

For each within stratum with $p_S \ge 2$, let $C_S = Q_S^\top \mathrm{SSPE} Q_S$ and normalize $C_{\mathrm{norm}} = C_S / (\mathrm{tr}(C_S)/p_S)$:

```math
W = \det(C_{\mathrm{norm}}),
\qquad
\hat{\varepsilon}_{\mathrm{GG}} = \min\!\left(1,\, \frac{p_S}{\mathrm{tr}(C_{\mathrm{norm}}^2)}\right),
\qquad
\hat{\varepsilon}_{\mathrm{HF}} = \mathrm{clip}\!\left(\frac{(\mathrm{df}_B + 1) p_S \hat{\varepsilon}_{\mathrm{GG}} - 2}{p_S(\mathrm{df}_B - p_S \hat{\varepsilon}_{\mathrm{GG}})},\, \frac{1}{p_S},\, 1\right),
\qquad
\varepsilon_{\mathrm{LB}} = \frac{1}{p_S}.
\tag{2}
```

Mauchly's test matches R `stats:::mauchly.test.SSD` using Box's second-order $\chi^2$ expansion:

```math
\rho = 1 - \frac{2 p_S^2 + p_S + 2}{6 p_S\,\mathrm{df}_B},
\qquad
\chi^2 = -\mathrm{df}_B \rho \ln W,
\qquad
\mathrm{df}_{\mathrm{sph}} = \frac{p_S(p_S + 1)}{2} - 1,
\tag{3}
```

```math
w_2 = \frac{(p_S + 2)(p_S - 1)(p_S - 2)(2 p_S^3 + 6 p_S^2 + 3 m + 2)}{288(\mathrm{df}_B\, p_S\,\rho)^2},
\qquad
p_{\mathrm{Mauchly}} = S_{\chi^2,\mathrm{df}_{\mathrm{sph}}}(\chi^2) + w_2\Bigl(S_{\chi^2,\mathrm{df}_{\mathrm{sph}}+4}(\chi^2) - S_{\chi^2,\mathrm{df}_{\mathrm{sph}}}(\chi^2)\Bigr).
\tag{4}
```

Under Greenhouse–Geisser or Huynh–Feldt corrections, both $\mathrm{df}_{\mathrm{num}}$ and $\mathrm{df}_{\mathrm{den}}$ multiply by $\hat{\varepsilon}$ ($\mathrm{MS} = \mathrm{SS} / (\mathrm{df}\cdot\hat{\varepsilon})$, $F$ unchanged, p-value recomputed at corrected degrees of freedom).

### 1.3 Repeated-Measures Effect Sizes

Let $\mathrm{SS}_{\mathrm{total}}$ be the sum of all within/between term and residual sums of squares, and $\mathrm{SS}_{\mathrm{err,all}} = \mathrm{SS}_{\mathrm{err},B} + \sum_S \mathrm{SS}_{\mathrm{err},S}$:

```math
\eta^2_t = \frac{\mathrm{SS}_t}{\mathrm{SS}_{\mathrm{total}}},
\qquad
\eta_{p,t}^2 = \frac{\mathrm{SS}_t}{\mathrm{SS}_t + \mathrm{SS}_{\mathrm{err},\mathrm{stratum}}},
\qquad
\eta_{G,t}^2 = \frac{\mathrm{SS}_t}{\mathrm{SS}_t + \mathrm{SS}_{\mathrm{err,all}}},
\tag{5}
```

```math
\omega^2_t = \max\!\left(0,\, \frac{\mathrm{SS}_t - \mathrm{df}_t\,\mathrm{MS}_{\mathrm{err},\mathrm{stratum}}}{\mathrm{SS}_{\mathrm{total}} + \mathrm{MS}_{\mathrm{err},B}}\right),
\qquad
\omega_{p,t}^2 =
\begin{cases}
\max\!\left(0,\, \dfrac{\mathrm{SS}_t - \mathrm{df}_t\,\mathrm{MS}_{\mathrm{err},S}}{\mathrm{SS}_t + \mathrm{SS}_{\mathrm{err},S} + \mathrm{SS}_{\mathrm{err},B} + \mathrm{MS}_{\mathrm{err},B}}\right), & \text{within}, \\[10pt]
\max\!\left(0,\, \dfrac{\mathrm{SS}_t - \mathrm{df}_t\,\mathrm{MS}_{\mathrm{err},B}}{\mathrm{SS}_t + \mathrm{SS}_{\mathrm{err},B} + \mathrm{MS}_{\mathrm{err},B}}\right), & \text{between}.
\end{cases}
\tag{6}
```

### 1.4 Follow-Ups (`poolErrorTermFollowup`), Friedman & Conover

- **Linear contrasts, EMMs & post-hoc (`_rm_contrast_est_se_df`):** Any marginal cell or contrast $\sum_r w_r \ell_{B,r}^\top \hat{B} w_{W,r}$ uses $M_B = C_B^\top (X_B^\top X_B)^+ C_B$:
  - **Unpooled (`poolErrorTermFollowup = False`, default):** Multivariate covariance $\widehat{\mathrm{Var}} = \sum (M_B \circ (C_W^\top \hat{\Sigma} C_W))$ with $\mathrm{df} = \mathrm{df}_B$ ($\hat{\Sigma} = \mathrm{SSPE} / \mathrm{df}_B$).
  - **Pooled (`poolErrorTermFollowup = True`):** Univariate mixed-model stratum decomposition summing $v_B = \mathrm{MS}_{\mathrm{err},B}\sum (M_B \circ (q_B^\top C_W)^\top (q_B^\top C_W))$ and $v_S = \mathrm{MS}_{\mathrm{err},S}\sum (M_B \circ (Q_S^\top C_W)^\top (Q_S^\top C_W))$ across strata, with exact Satterthwaite degrees of freedom $\nu_{\mathrm{Satt}} = (\sum v)^2 / \sum (v^2 / \mathrm{df})$.
  - **Cohen's $d$:** Calls `eff_size_cohen_d_and_ci` with pooled scale $\sigma_d = \sqrt{\mathrm{mean}(\mathrm{diag}(\hat{\Sigma}))}$, $\mathrm{edf} = \mathrm{df}_B$, and cell Satterthwaite df (`_rm_single_cell_df`), rescaling weights to $\sum\lvert w\rvert = 2$ for planned contrasts only.
- **Simple Main Effects (`_rm_simple_effects_step`):** Fits sub-designs per moderator cell; when `simpleMainEffectErrorTermPooled = True`, pools error SS and df across all strata formed by the simple factor and within-subject moderators (Howell, 2002) with Satterthwaite denominator df.
- **Friedman & Conover (`_rm_friedman_step`, one-way RM only):** With within-subject row midranks $R_{ij}$, column rank sums $R_j = \sum_{i=1}^n R_{ij}$, and row tie counts $t_{ir}$:
```math
\chi^2_F = \frac{12 \sum_{j=1}^k \bigl(R_j - \frac{n(k+1)}{2}\bigr)^2}{n k(k+1) - \frac{1}{k-1}\sum_{i,r}(t_{ir}^3 - t_{ir})},
\qquad
W_{\mathrm{Kendall}} = \frac{\chi^2_F}{n(k - 1)},
\qquad
T_{ij} = \frac{\lvert R_i - R_j \rvert}{\sqrt{\frac{2 n (A - B)}{(n - 1)(k - 1)}}},
\tag{7}
```
  where $A = \sum_{i,j} R_{ij}^2$, $B = \frac{1}{n}\sum_j R_j^2$, $\mathrm{df}_C = (n - 1)(k - 1)$, paired with signed-rank rank-biserial correlation per pair and Bonferroni / Holm p-value adjustments.
- **Levene's Test (`_rm_levene_step`):** Per RM cell column, fits the cell on `betweenSubjectFactors` interaction plus `covariates` and runs mean-centered `levene_test` on residuals across between-subject factor cells.

---

## 2. QML Option Mapping & Defaults

| UI / QML Option (Python Field) | Default | Mathematical Role & Dispatch |
|---|---|---|
| `repeatedMeasuresFactors`, `repeatedMeasuresCells` | `[]`, `[]` | Within-subject factor definitions `{name, levels}` ($\ge 2$ levels each) and wide cell column names (product length, unique). |
| `betweenSubjectFactors`, `covariates` | `[]`, `[]` | Categorical between-subject factors (`min_levels=2`) and continuous covariates (`min_numeric_levels=2`). |
| `withinModelTerms`, `betweenModelTerms`, `sumOfSquares` | `[]` *(auto)*, `[]` *(auto)*, `"type3"` | Within/between term lists (defaulting to full factorials + covariate main effects) and `"type1"` / `"type2"` / `"type3"` SS. |
| `poolErrorTermFollowup` | `False` | `False` = multivariate error ($\mathrm{df}_B$); `True` = pooled stratum error with Satterthwaite df for EMMs, post-hoc, and contrasts. |
| `descriptives`, `vovkSellke`, `effectSizeEstimates`, `effectSize*` | `False`, `False`, `False`, `Omega=True` *(others `False`, CI `False`/`0.95`)* | Emits cell Descriptives, `VS-MPR` (between-subjects table omits MPR & effect sizes when no `betweenSubjectFactors`), and $\eta^2$, $\eta_p^2$, $\eta_G^2$, $\omega^2$, $\omega_p^2$. |
| `sphericityTests`, `sphericityCorrection{None,GreenhouseGeisser,HuynhFeldt}` | `False`, `None=True`, `GG=False`, `HF=False` | Mauchly sphericity table (`p_S >= 2`) and GG / HF corrected rows in Within Subjects Effects. |
| `homogeneityTests`, `qqPlot`, `qqPlotCi`, `qqPlotCiLevel` | `False`, `False`, `False`, `0.95` | Per-cell Levene's test (`betweenSubjectFactors` required) and standardized residual Q-Q plot (`100,000`-row cap). |
| `contrasts`, `customContrasts`, `contrastCi`, `contrastCiLevel`, `contrastEffectSize` | `[]`, `[]`, `False`, `0.95`, `False` | Planned contrasts (`deviation`, `simple`, `Helmert`, `repeated`, `difference`, `polynomial`, `custom`) with CIs and rescaled Cohen's $d$. |
| `postHocTerms`, `postHocCorrection{Tukey,Scheffe,Bonferroni,Holm,Fdr}`, `postHocEffectSize`, `postHocCi`, `postHocCiLevel`, `postHocSignificanceFlag`, `postHocConditionalTable`, `postHocLetterTable`, `postHocLetterAlpha` | `[]`, `Holm=True` *(others `False`)*, `False`, `False`, `0.95`, `False`, `False`, `False`, `0.05` | Pairwise comparisons (Tukey/Scheffé suppressed for within-subject terms with Maxwell/Field footnote), Bonferroni-adjusted CIs, Cohen's $d$, conditional tables, and CLD. |
| `marginalMeanTerms`, `marginalMeanComparedToZero`, `marginalMeanCiCorrection`, `marginalMeanBootstrap`, `marginalMeanBootstrapSamples` | `[]`, `False`, `"none"`, `False`, `1000` | EMMs in R `expand.grid` order with `"none"` / `"bonferroni"` / `"sidak"` adjustment, optional $t$ test vs. 0, and seeded BCa bootstrap (`seed = 1`). |
| `simpleMainEffectFactor`, `simpleMainEffectModeratorFactor{One,Two}`, `simpleMainEffectErrorTermPooled`, `simpleEffectSize*` | `""`, `""`/`""`, `False`, `False` (`PartialOmega=True`) | Simple main effects with optional Howell pooled error; `simpleEffectSizeCi` is suppressed in RM ANOVA (PR #600). |
| `friedmanWithinFactor`, `conoverTest` | `[]`, `False` | One-way RM Friedman $\chi^2$ / Kendall's $W$ and Conover pairwise post-hoc comparisons. |
| `restrictedModels`, `restrictedAvailableCoefficients`, `restricted*` | `[]`, `False`, `"complement"` | GORICA order-restricted hypotheses on multivariate cell means (`run_rm_order_restrictions_step`). |
| `descriptivePlot*`, `barPlot*`, `rainCloud*` | `descErr=True`/`"ci"`/`0.95`, `barErr=False`/`"ci"`/`0.95`/`zero=True`, `rcHoriz=False` | Long-format Descriptives, Bar, and Raincloud Vega-Lite v6 plots (`emit_anova_common_plots`). *(Pooling flags `descriptivePlotErrorBarPooled`, `normalizeErrorBars*`, and `usePooledStandErrorCITwo` are accepted for QML compatibility.)* |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Readiness & structure checks:** Requires $\ge 1$ RM factor (each $\ge 2$ levels), $\prod k_r \ge 2$, exact match `len(repeatedMeasuresCells) == prod(k_r)`, no empty or duplicate cell columns, and $\ge 3$ complete subjects.
2. **Listwise deletion:** Filters `wide_df` so all RM cells and `covariates` are finite and all `betweenSubjectFactors` are non-null, preserving `base_row_ids`.
3. **Factor ordering:** Within-subject factors preserve exact user-declared `repeatedMeasuresFactors[r].levels` order; between-subject factors preserve `jasp.factor_levels` order. EMM/contrast grids follow R `expand.grid` ordering (first focal variable varies fastest).
4. **Rank & domain guardrails:** Raises `ValueError` on empty between-subject cells under `type3`, $\mathrm{df}_B \le 0$, or insufficient subjects. Friedman emits warning callouts if $> 1$ RM factor is defined; simple main effects emit a warning if `simpleMainEffectFactor` is not in model terms. Soft limits: `500` pairwise comparisons (`rm_posthoc`), `100,000` observations (`anova_qq_plot`), and `50,000` observations (`anova_raincloud_plot`).
5. **D11 safety & `@jasp.step` caching:** All column labels decode via `build_display_map` and node IDs sanitize via `clean_slug`. Core multivariate fit (`_rm_anova_core_step`), Levene (`_rm_levene_step`), Friedman (`_rm_friedman_step`), simple main effects (`_rm_simple_effects_step`), and per-term follow-ups (`_rm_mm_term_step`, `_rm_posthoc_base_step`, `_rm_posthoc_cond_step`, `_rm_contrast_item_step`) are cached independently, with CI/adjustment finalizers outside CAS and seeded MM bootstrap (`_rm_mm_bootstrap_step`, `seed = 1`) marked `cache="always"`.

---

## 4. Output Tables, Plots, Effect Sizes & Footnotes

- **Within Subjects Effects (`within`):** `[Cases, (Sphericity Correction), Sum of Squares, df, Mean Square, F, p, (VS-MPR), (η², η²ₚ, η²G, ω², ω²ₚ)]` with `Residuals` per stratum and `Type I/II/III Sum of Squares` footnote.
- **Between Subjects Effects (`between`):** `[Cases, Sum of Squares, df, Mean Square, F, p, (VS-MPR & effect sizes if betweenSubjectFactors non-empty)]` plus `Residuals`.
- **Assumptions:** `assumptions/sphericity` (*"Test of Sphericity"*, emitted for strata with $p_S \ge 2$: Mauchly's $W$, Approx. $\chi^2$, df, p-value, GG $\varepsilon$, HF $\varepsilon$, LB $\varepsilon$); `assumptions/levene` (one row per RM cell).
- **Descriptives (`descriptives`), Marginal Means (`marginal_means/<term>`), Post Hoc (`posthoc/<term>`, `cond_*`, `cld_*`), Contrasts (`contrasts/*`), Simple Main Effects (`simple_effects`), Friedman (`friedman`) & Conover (`conover`), GORICA (`emit_order_restrictions_report`).**
- **Plots:** Descriptives, Bar, Raincloud, and Standardized Residual Q-Q plots via `emit_anova_common_plots`.

---

## 5. Known Differences vs. `jaspAnova` R & R `afex` / `car` / `emmeans` / `restriktor`

| Area | `jaspAnova` R + `afex` / `car` / `emmeans` | `jasp-anova` (`AnovaRepeatedMeasures`) |
|---|---|---|
| **Effect Size CIs in RM Tables** | `jaspAnova` omits CIs for within/between RM effect sizes and simple main effect sizes (PR #600). | Mirrors `jaspAnova`: `effectSizeCi` and `simpleEffectSizeCi` are accepted in options but suppressed in RM ANOVA Within/Between and Simple Main Effects tables. |
| **Within-Subject Post-Hoc Tukey/Scheffé** | Masks Tukey and Scheffé for within-subject terms per Maxwell (1980) / Field (2012). | Emits blank (`None`) cells for `p_tukey` and `p_scheffe` on within-subject post-hoc tables with the exact Maxwell (1980) / Field (2012) warning footnote, and falls back to Bonferroni-adjusted CIs. |
| **Extreme-Scale Numerical Stability** | `car::Anova` and `mauchly.test` can overflow/underflow determinants and traces near $10^{\pm 155}$. | Normalizes $Y_s = Y / y_{\mathrm{scale}}$ and $C_{\mathrm{norm}} = C_S / (\mathrm{tr}(C_S)/p_S)$ before Mauchly determinants, traces, SSPs, and Satterthwaite SEs. |
| **Descriptives & Bar Plot Error Bars** | `jaspAnova` supports pooled SE / Cousineau–Morey normalized error bars on RM plots. | `emit_anova_common_plots` computes standard cell $t$ CIs / SEs from the long-format cells (pooling/normalization plot flags are accepted for schema compatibility). |
| **RM Bootstrap Marginal Means** | Resamples subjects via `boot::boot` with R RNG stream. | `_rm_mm_bootstrap_step` resamples subjects with NumPy `seed = 1`, computes exact leave-one-subject-out jackknife `jack_B` via hat leverage, and caches in CAS. |
