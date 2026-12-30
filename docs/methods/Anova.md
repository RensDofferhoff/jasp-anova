# Methods Card: Classical ANOVA & ANCOVA (`Anova`, `Ancova`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, WLS/OLS linear-model estimation, Type I/II/III sums of squares, homogeneity corrections, planned contrasts, post-hoc tests, EMMs, simple main effects, Kruskal–Wallis/Dunn nonparametrics, GORIC order-restricted hypotheses, tables, plots, and footnotes in `jasp-anova` (`src/jasp_anova/{anova_ancova.py, _common.py, order_restrictions.py}`) onto **`jasp-stats`** ([Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), and [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `Anova`, `Ancova`
- **Source:** `python/modules/jasp-anova/src/jasp_anova/{anova_ancova.py, _common.py, order_restrictions.py}`
- **Core `jasp-stats` Primitives:** `safe_std`, `safe_var`, `p_adjust`, `vovk_sellke_mpr` ([Ch. 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)), `levene_test`, `mann_whitney_rank_biserial`, `games_howell`, `dunnett_two_sided_p_and_crit`, `bca_ci_from_samples` ([Ch. 02](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md)), `build_design_matrix`, `build_contrast_matrix`, `sum_contrast_matrix`, `helmert_contrast_matrix`, `poly_contrast_matrix` ([Ch. 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md))
- **Reference R Implementation:** `jaspAnova` (`anova.R`, `ancova.R`, `commonAnova.R`, `commonOrdinalRestrictions.R`) + `car::Anova`, `car::leveneTest`, `afex::aov_car`, `emmeans` (`emmeans`, `eff_size`), `multcomp::glht`, `boot::boot.ci`, `restriktor` (`restriktor`, `goric`, `iht`)

---

## 1. Statistical Models, Test Statistics & Formulas

Both `Anova` and `Ancova` share `_run_anova_ancova`, fitting a weighted or ordinary least-squares linear model $y = X\beta + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \sigma^2 W^{-1})$, where $W = \mathrm{diag}(w_1, \dots, w_n)$ ($w_i = 1$ when `wlsWeights` is omitted). Categorical factors are coded with R `contr.sum` (`build_design_matrix(..., contrast="sum", intercept=True)`), expanding to `cell_means` when a factor enters an interaction whose complementary lower-order term is absent. To maintain exact scale invariance across $10^{-200}$ to $10^{200}$, `_fit_linear_model_and_ss` rescales $X_w = W^{1/2} X$ column-wise by `col_scales` and $y_w = W^{1/2} y$ by $y_{\mathrm{scale}} = \max_i \lvert y_{w,i} \rvert$ prior to SVD ($X_{w,s} = U S V^\top$, rank tolerance $\max(n, p)\epsilon_{\mathrm{mach}} s_1$).

### 1.1 Type I, II, and III Sums of Squares (`_fit_linear_model_and_ss`)

Let $P_A$ denote the orthogonal projection onto $\mathrm{range}(A)$ via column-scaled SVD (`orth_basis`), and let model terms $T_1, \dots, T_K$ be sorted by interaction order (`key = len`).

```math
\mathrm{SS}_{\mathrm{res}} = \lVert y_w - P_{X_w} y_w \rVert_2^2,
\qquad
\mathrm{df}_{\mathrm{res}} = n - \mathrm{rank}(X_w),
\qquad
\mathrm{MS}_{\mathrm{res}} = \frac{\mathrm{SS}_{\mathrm{res}}}{\mathrm{df}_{\mathrm{res}}},
\qquad
F_j = \frac{\mathrm{SS}_j / \mathrm{df}_j}{\mathrm{MS}_{\mathrm{res}}}.
\tag{1}
```

- **Type I (sequential):** $\mathrm{SS}_j = \lVert P_{X_{0:j}} y_w \rVert_2^2 - \lVert P_{X_{0:j-1}} y_w \rVert_2^2$, $\mathrm{df}_j = \mathrm{rank}(X_{0:j}) - \mathrm{rank}(X_{0:j-1})$.
- **Type II (hierarchical):** Let $\mathcal{A}_j = \lbrace k : T_j \not\subseteq T_k \rbrace$. Then $\mathrm{SS}_j = \lVert P_{X_{\mathcal{A}_j \cup \lbrace j\rbrace}} y_w \rVert_2^2 - \lVert P_{X_{\mathcal{A}_j}} y_w \rVert_2^2$.
- **Type III (partial drop-one under `contr.sum`):** Requires full column rank (raises `ValueError` on empty cells); $\mathrm{SS}_j = \lVert P_{X_w} y_w \rVert_2^2 - \lVert P_{X_{-j}} y_w \rVert_2^2$, $\mathrm{df}_j = \mathrm{rank}(X_w) - \mathrm{rank}(X_{-j})$.

### 1.2 Effect Sizes & Noncentral $F$ Confidence Intervals (`_enrich_table_with_effect_sizes`)

Setting $\mathrm{SS}_{\mathrm{total}} = \sum_{k=1}^K \mathrm{SS}_k + \mathrm{SS}_{\mathrm{res}}$ (evaluated in $O(1)$ scaled units to avoid overflow/underflow):

```math
\eta^2_i = \frac{\mathrm{SS}_i}{\mathrm{SS}_{\mathrm{total}}},
\qquad
\eta_{p,i}^2 = \eta_{G,i}^2 = \frac{\mathrm{SS}_i}{\mathrm{SS}_i + \mathrm{SS}_{\mathrm{res}}},
\tag{2}
```

```math
\omega^2_i = \max\!\left(0,\, \frac{\mathrm{SS}_i - \mathrm{df}_i \mathrm{MS}_{\mathrm{res}}}{\mathrm{SS}_{\mathrm{total}} + \mathrm{MS}_{\mathrm{res}}}\right),
\qquad
\omega_{p,i}^2 = \max\!\left(0,\, \frac{\mathrm{SS}_i - \mathrm{df}_i \mathrm{MS}_{\mathrm{res}}}{\mathrm{SS}_i + (n - \mathrm{df}_i)\mathrm{MS}_{\mathrm{res}}}\right).
\tag{3}
```

Two-sided $(1 - \alpha)$ CIs for $\eta^2$, $\eta_p^2$, $\omega^2$, and $\omega_p^2$ (`eta_ci_from_es`, matching `effectsize::F_to_eta2`) convert each point estimate $\hat{E} \in [0, 1)$ to an effective ratio $F_{\mathrm{eff}} = (\hat{E}/\mathrm{df}_i) / ((1 - \hat{E})/\mathrm{df}_{\mathrm{res}})$, invert the noncentral $F$ CDF (`scipy.special.ncfdtr` + `brentq`) for $\lambda_L, \lambda_U$, and transform back via $\lambda / (\lambda + \mathrm{df}_{\mathrm{res}})$.

### 1.3 One-Way Homogeneity Corrections, Levene's Test & Follow-Up Formulas

- **Brown–Forsythe & Welch (one-way ANOVA only, `_anova_brown_forsythe_step`, `_anova_welch_step`):** For $k$ groups with sizes $n_g$, means $\bar{y}_g$, and variances $s_g^2$, Brown–Forsythe sets $c_g = (1 - n_g / N) s_g^2$, $F_{\mathrm{BF}} = \sum_g n_g(\bar{y}_g - \bar{y})^2 / \sum_g c_g$, and $\mathrm{df}_2 = (\sum_g c_g)^2 / \sum_g c_g^2/(n_g - 1)$. Welch uses inverse-variance weights $w_g = n_g / s_g^2$, $W = \sum_g w_g$, $\bar{y}_w = \sum_g w_g \bar{y}_g / W$, $\Lambda = \sum_g (1 - w_g/W)^2 / (n_g - 1)$:
```math
F_{\mathrm{Welch}} = \frac{\frac{1}{k - 1}\sum_{g=1}^k w_g(\bar{y}_g - \bar{y}_w)^2}{1 + \frac{2(k - 2)}{k^2 - 1}\Lambda},
\qquad
\mathrm{df}_2 = \frac{k^2 - 1}{3\Lambda}.
\tag{4}
```
- **Levene's test (`_anova_levene_step`):** One-way ANOVA $F$ test on mean-centered absolute full-model raw residuals $\lvert r_i \rvert$ grouped across all combinations of `fixedFactors` (matching `car::leveneTest(..., center = mean)`).
- **EMMs, Planned Contrasts, Post-Hoc & Cohen's $d$ (`_reference_grid_contrasts`, `eff_size_cohen_d_and_ci`):** Equal-weighted cell averages across all factor combinations holding covariates at their sample means $\bar{x}_c$. Linear contrast $c^\top \hat{\beta}$ has scale-safe $\mathrm{SE} = \sqrt{c^\top \widehat{\mathrm{Cov}}(\hat{\beta}) c}$. Matching `emmeans::eff_size`, Cohen's $d$ and its SE use weight rescaling $s_w = \frac{1}{2}\sum\lvert w_j\rvert$ for planned contrasts (`rescale_weights = True`) and $s_w = 1$ for pairwise post-hoc comparisons (`rescale_weights = False`):
```math
d = \frac{\hat{\theta}/s_w}{\hat{\sigma}},
\qquad
\mathrm{SE}_d = \sqrt{\left(\frac{\mathrm{SE}/s_w}{\hat{\sigma}}\right)^2 + \frac{\bigl((w/s_w)^\top (\lvert\hat{\mu}\rvert/\hat{\sigma})\bigr)^2}{2\,\mathrm{df}_{\mathrm{res}}}}.
\tag{5}
```
  Pairwise post-hoc supports Tukey (studentized range $q = \lvert t \rvert \sqrt{2}$), Scheffé ($F = t^2 / r_C$ with $r_C = \mathrm{rank}(C_{\mathrm{pw}})$), Bonferroni, Holm, Šidák ($1 - (1 - p)^m$), FDR (Benjamini–Hochberg), one-way Dunnett (deterministic 32×32 Gauss–Hermite × Gauss–Legendre multivariate $t$ quadrature against level 1, `dunnett_two_sided_p_and_crit`), one-way Games–Howell (`games_howell`), Piepho (2004) Compact Letter Display (`compact_letter_display`), and seeded BCa bootstrapping (`_anova_bootstrap_fits_step`, `seed = 1`, exact leverage jackknife).
- **Simple Main Effects (`_anova_simple_effects_step`):** Fits the reduced linear model within each moderator cell and divides by the **full-model** $\mathrm{MS}_{\mathrm{res}}$ and $\mathrm{df}_{\mathrm{res}}$, with $\eta_p^2 = F d_1 / (F d_1 + \mathrm{df}_{\mathrm{res}})$ and $\omega_p^2 = \max(0, d_1(F - 1)/(d_1(F - 1) + \mathrm{df}_{\mathrm{res}} + d_1 + 1))$.
- **Kruskal–Wallis & Dunn (`_anova_kruskal_factor_step`, `_anova_dunn_factor_step`):** Tie-corrected Kruskal–Wallis $H$, rank $\varepsilon^2 = H(n + 1)/(n^2 - 1)$, rank $\eta^2 = \max(0, (H - k + 1)/(n - k))$ with 1,000-draw seeded percentile bootstrap CIs (`seed = 1`), and Dunn pairwise $z$ tests with Bonferroni/Holm adjustments and Mann–Whitney rank-biserial correlation.
- **Order-Restricted Hypotheses (`order_restrictions.py`):** Evaluates GORIC ($\mathrm{GORIC} = -2\ell(\hat{\beta}_r) + 2 \mathrm{PT}$) via active-set / SLSQP constrained QP (`solve_constrained_qp`), chi-bar-square mixing weights (`compute_chibar_weights`: closed form for $q \le 2$, antithetic dual-NNLS Monte Carlo for $q \ge 3$), complement hypotheses, Informative Hypothesis Tests (`classical`, `global`, `A`, `B`, `C`), and constrained EMMs.
- **Residual Export:** Raw $r_i = y_i - \hat{y}_i$, standardized $r_{\mathrm{std},i} = r_{w,i}/(\hat{\sigma}\sqrt{1 - h_i})$, and externally studentized $r_{\mathrm{stud},i} = r_{\mathrm{std},i}\sqrt{(\mathrm{df}_{\mathrm{res}} - 1)/(\mathrm{df}_{\mathrm{res}} - r_{\mathrm{std},i}^2)}$.

---

## 2. QML Option Mapping & Defaults

`AnovaOptions` and `AncovaOptions` inherit from `_AnovaBaseOptions` (direct QML camelCase field names).

| UI / QML Option (Python Field) | Default | Mathematical Role & Dispatch |
|---|---|---|
| `dependent`, `fixedFactors`, `randomFactors`, `covariates` *(ANCOVA)*, `wlsWeights` | `""`, `[]`, `[]`, `[]`, `""` | Scale response, categorical factors (`min_levels=2`), continuous covariates (`min_numeric_levels=2`), and strictly positive WLS weights. |
| `modelTerms`, `sumOfSquares` | `[]` *(auto)*, `"type3"` | Model terms (defaults to full factorials of `fixedFactors` + `randomFactors` plus covariate main effects) and `"type1"` / `"type2"` / `"type3"` SS. |
| `descriptives`, `vovkSellke` | `False`, `False` | Emits grouped Descriptives table (`fixedFactors`) and `VS-MPR` columns on ANOVA and Levene tables. |
| `effectSizeEstimates`, `effectSize{Eta,PartialEta,Omega,PartialOmega,GeneralEta}Squared`, `effectSizeCi`, `effectSizeCiLevel` | `False`, `Omega=True` *(others `False`)*, `False`, `0.95` | Toggles $\eta^2$, $\eta_p^2$, $\omega^2$, $\omega_p^2$, $\eta_G^2$, and noncentral $F$ CIs (`eta_ci_from_es`; no CI column for $\eta_G^2$). |
| `homogeneityTests`, `homogeneityCorrection{None,Brown,Welch}` | `False`, `None=True`, `Brown=False`, `Welch=False` | Levene's test table (`_anova_levene_step`) and one-way Brown–Forsythe / Welch corrections (ANOVA only). |
| `factorCovariateIndependenceCheck` *(ANCOVA)* | `False` | Fits each covariate on full-factorial `fixedFactors` using `sumOfSquares` and `wlsWeights`. |
| `contrasts`, `customContrasts`, `contrastCi`, `contrastCiLevel`, `contrastEffectSize` | `[]`, `[]`, `False`, `0.95`, `False` | Planned contrasts (`deviation`, `simple`, `Helmert`, `repeated`, `difference`, `polynomial`, `custom`) with CIs and rescaled Cohen's $d$. |
| `postHocTerms`, `postHocType{Standard,Games,Dunnet,Dunn}`, `postHocTypeStandard{EffectSize,Bootstrap,BootstrapSamples}` | `[]`, `Standard=True` *(others `False`)*, `False`, `False`, `1000` | Standard EMM pairwise post-hoc (with optional Cohen's $d$ and seeded BCa bootstrap), one-way Games–Howell, one-way Dunnett, and Dunn (paired with Kruskal–Wallis). |
| `postHocCorrection{Tukey,Scheffe,Bonferroni,Holm,Sidak,Fdr}`, `postHocCi`, `postHocCiLevel`, `postHocSignificanceFlag`, `postHocConditionalTable`, `postHocLetterTable`, `postHocLetterAlpha` | `Tukey=True` *(others `False`)*, `False`, `0.95`, `False`, `False`, `False`, `0.05` | Multiplicity adjustments (first active method sets CI critical value and CLD), conditional interaction tables, significance stars, and Piepho CLD. |
| `marginalMeanTerms`, `marginalMeanComparedToZero`, `marginalMeanCiCorrection`, `marginalMeanBootstrap`, `marginalMeanBootstrapSamples` | `[]`, `False`, `"none"`, `False`, `1000` | Equal-weighted EMMs at 95% CI with `"none"` / `"bonferroni"` / `"sidak"` adjustment, optional $t$ test vs. 0, and BCa bootstrap. |
| `simpleMainEffectFactor`, `simpleMainEffectModeratorFactor{One,Two}`, `simpleEffectSize*` | `""`, `""`/`""`, `False` (`PartialOmega=True`, CI `False`, `0.95`) | Simple main effects tested against full-model $\mathrm{MS}_{\mathrm{res}}$ with $\eta_p^2$ / $\omega_p^2$ and noncentral $F$ CIs. |
| `kruskalWallisFactors`, `kruskalEffectSizeEstimates`, `kruskalEpsilon`, `kruskalEta`, `kruskalCiLevel` | `[]`, `False`, `True`, `False`, `0.95` | Nonparametric one-way Kruskal–Wallis tests with rank $\varepsilon^2$ / rank $\eta^2$ and 1,000-draw percentile bootstrap CIs. |
| `restrictedModels`, `restrictedAvailableCoefficients`, `restrictedModelComparison*`, `restrictedBootstrap*`, `restrictedHeterogeneityCorrection`, `restrictedInterceptInclusion` | `[]`, `False`, `"complement"`, `False`/`1000`/`0.95`, `"none"`, `False` | Order-restricted GORIC/IHT/Constrained EMM workflow (`run_anova_order_restrictions_step`). |
| `qqPlot*`, `descriptivePlot*`, `barPlot*`, `rainCloud*` | `qq=False`, `descErr=True`/`"ci"`/`0.95`, `barErr=False`/`"ci"`/`0.95`/`zero=True`, `rcHoriz=False` | Residual Q-Q plot (`100,000`-row cap), Descriptives interval/multi-series plot, Bar plot, and Raincloud plot (`50,000`-row cap). |
| `residualsSavedToData*`, `predictionsSavedToData*` | `False`, `""`, `"raw"` | Writes `"raw"` / `"standard"` / `"student"` residuals and fitted values as new scale columns aligned to `base_row_ids`. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Listwise deletion:** Retains rows where `dependent`, all `covariates`, and `wlsWeights` (if supplied, requiring $w_i > 0$) are finite, and all `fixedFactors` and `randomFactors` are non-null, preserving `base_row_ids`.
2. **Factor-level ordering (`factor_level_orders`):** Calls `jasp.factor_levels(df.get_column(f))` preserving Arrow `pl.Enum` order (numeric order for numeric factors; lexicographic for raw strings). Validates $\ge 3$ complete observations and $\ge 2$ observed levels per factor (`OptionValidationError`).
3. **Rank, empty-cell & one-way guardrails:**
   - Rejects `Type III` SS if $\mathrm{rank}(X_w) < p$ (`"Your design contains empty cells..."`).
   - Rejects $\mathrm{df}_{\mathrm{res}} \le 0$ (`"Not enough residual degrees of freedom to estimate error variance."`).
   - Rejects Brown–Forsythe or Welch corrections when $> 1$ model term is present; emits `NaN` with zero-variance level footnote if any Welch group has $s_g^2 = 0$.
   - Soft limits (`jasp.check_limit`): `500` pairwise comparisons (`anova_posthoc`), `100,000` observations for Q-Q plots (`anova_qq_plot`), and `50,000` observations for Raincloud plots (`anova_raincloud_plot`).
4. **D11 token safety:** Labels decode via `build_display_map` (`data.display_name` / `jg.decode_label`), interactions join with `" ✻ "`, and all node IDs sanitize via `clean_slug` (`jasp.slug_node_id`).
5. **Granular `@jasp.step` caching:** `_anova_core_step` isolates the core fit from assumption tests (`_anova_levene_step`, `_anova_brown_forsythe_step`, `_anova_welch_step`, `_anova_independence_step`). Multi-item follow-ups loop **outside** the step per item (`_anova_contrast_item_step`, `_anova_mm_term_step`, `_anova_posthoc_term_step`, `_anova_posthoc_cond_term_step`, `_anova_dunnett_factor_step`, `_anova_games_factor_step`, `_anova_kruskal_factor_step`, `_anova_dunn_factor_step`), applying CI levels and p-value display options outside CAS. Seeded bootstrap steps (`_anova_bootstrap_fits_step`, `_anova_kruskal_boot_draws_step`) use `cache="always"` with cooperative `jasp.check_cancelled()`.

---

## 4. Output Tables, Plots, Effect Sizes & Footnotes

- **Main Table (`anova`, *"ANOVA / ANCOVA - `<dep>`"*):** `[Homogeneity Correction (if Brown/Welch), Cases, Sum of Squares, df, Mean Square, F, p, (VS-MPR), (η², η²ₚ, ω², ω²ₚ, η²G + CIs)]`, with `Type I/II/III Sum of Squares` footnote and optional Welch zero-variance warning.
- **Descriptives (`descriptives`), Levene's (`assumptions/levene`), Factor-Covariate Independence (`assumptions/independence_<cov>`).**
- **Contrasts (`contrasts/<type>_<vars>` + `_coefficients` for custom/interaction contrasts):** Rescaled Cohen's $d$ footnote when `contrastEffectSize = True`.
- **Post-Hoc (`posthoc/<term>`, `posthoc/cond_*`, `posthoc/cld_*`, `posthoc/dunnett_*`, `posthoc/games_howell_*`):** Bootstrap replicate count + BCa footnotes; `"Results based on uncorrected means."` on Dunnett and Games–Howell.
- **Marginal Means (`marginal_means/<term>`), Simple Main Effects (`simple_effects`), Kruskal–Wallis (`kruskal`) & Dunn (`dunn/<factor>`), Order-Restricted Hypotheses (`emit_order_restrictions_report`).**
- **Plots (`emit_anova_common_plots`):** Descriptives interval/multi-series plot, Bar plot, interactive Raincloud plot, and interactive Standardized Residual Q-Q plot.

---

## 5. Known Differences vs. `jaspAnova` R & R `car` / `afex` / `emmeans` / `restriktor`

| Area | `jaspAnova` R + `car` / `afex` / `emmeans` / `restriktor` | `jasp-anova` (`Anova`, `Ancova`) |
|---|---|---|
| **Random Factors in Classical ANOVA** | `afex::aov_car` / `car::Anova` builds expected-mean-square error denominators or mixed-model fits for random factors. | `_run_anova_ancova` pools `fixedFactors` and `randomFactors` into `all_facs` inside the OLS/WLS design matrix without separate random-effect EMS error strata (use `MixedModelsLMM` for mixed-effects inference). |
| **Dunnett Post-Hoc Integration** | `multcomp::glht(..., linfct = mcp(..., "Dunnett"))` calls `mvtnorm::pmvt` randomized quasi-Monte Carlo. | `dunnett_two_sided_p_and_crit` evaluates deterministic 32×32 Gauss–Hermite × Gauss–Legendre 2D quadrature with zero Monte Carlo jitter. |
| **Bootstrap Acceleration & Seed** | `boot::boot` + `boot::boot.ci(..., type="bca")` uses empirical influence approximations and R's RNG stream. | `_anova_bootstrap_fits_step` computes exact leave-one-out OLS jackknife draws directly from the hat matrix $h_i$ and caches seeded (`seed = 1`) NumPy draws in CAS. |
| **Extreme-Scale Numerical Stability** | Direct `lm()` / `car::Anova()` / `car::leveneTest()` overflow near $10^{155}$ and underflow near $10^{-160}$. | Column-scales $X_w$ and scalar-scales $y_w$ to $O(1)$ before SVD, SS, effect sizes, SEs, and Levene's test for exact invariance across $10^{-200}$ to $10^{200}$. |
| **Order-Restricted QP & Weights** | `restriktor` relies on `quadprog` and `ic.infer` / multivariate normal simulation. | Pure NumPy/SciPy active-set + SLSQP QP solver (`solve_constrained_qp`) with closed-form ($q \le 2$) and antithetic dual-NNLS ($q \ge 3$) chi-bar-square weights. |
