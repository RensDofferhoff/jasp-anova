# Methods Card: Bayesian Repeated Measures ANOVA (`AnovaRepeatedMeasuresBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, wide-first preprocessing, random-slopes dispatch, tables, plots, and footnotes in `jasp-anova` (`src/jasp_anova/bayesian_rm_anova.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 03: Bayesian ANOVA, ANCOVA & Repeated-Measures Linear Models](../../../../../tmp/jaspbayes-rs/docs/methods/03-anova-lm.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `AnovaRepeatedMeasuresBayesian`
- **Source:** `python/modules/jasp-anova/src/jasp_anova/bayesian_rm_anova.py`, `_common.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 03 Equations `(0.1)`–`(0.3)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.3)`, `(3.1)`–`(3.3)`, `(4.2)`–`(4.3)`; `WORKFLOWS.md` Sections 1, 2, 4
- **Reference R Implementation:** `jaspAnova` + `BayesFactor 0.9.12-4.8` (`anovaBF`, `lmBF`, `nWayAOV`, `ttestBF`)

---

## 1. Statistical Model & Random-Slopes Structure

Given $S \ge 2$ complete subjects measured across $K \ge 1$ within-subject repeated-measures (RM) factors spanning $C = \prod_{k=1}^K L_k \ge 2$ cells ($N = S \cdot C$ total observations), optional between-subject factors, and optional continuous covariates, `AnovaRepeatedMeasuresBayesian` fits the mixed-effects Rouder et al. (2012) hierarchical linear model (Chapter 03, Eq. `(0.1)`–`(0.2)`, `(1.1)`–`(1.3)`):

- **Design parameterization:** Fixed within- and between-subject factors use deterministic normalized Helmert sum-to-zero contrasts $Q_a$ (`@method:design-orthonormal-contrasts`) and Khatri–Rao interaction products (`@method:design-term-block`); subject effects use unreduced indicator columns $I_S$; all continuous covariates (and factor-by-covariate interactions) are mean-centered and merged into a single Zellner-whitened block (`@method:design-cont-whitening`, `@method:design-slice-submodel`, Eq. `(0.2)`).
- **Priors & marginal likelihood:** Independent Cauchy-equivalent scaled inverse $\chi^2(1, r_j^2)$ priors act on each variance block $g_j > 0$ (Eq. `(1.1)`, `@method:lm-log-target`). Marginalizing $(\mu, \beta, b_{\mathrm{subj}}, \sigma^2)$ uses the cancellation-free pattern-collapsed block Schur complement (Eq. `(1.2)`–`(1.3)`, `@method:lm-eval-schur`, `@method:lm-schur-psd-delta`), followed by 1D deterministic quadrature for $m = 1$ (Eq. `(2.1)`) or Laplace / 8-replicate Cranley–Patterson shifted-Halton RQMC for $m \ge 2$ (Eq. `(2.2)`–`(2.3)`, `@method:lm-integrate-submodel`, `@method:lm-laplace-mode`).
- **Implicit `subject` intercept & automatic random slopes:** The random intercept `subject` is always forced into every candidate model (including the null model at index 0) alongside any user-flagged `isNuisance` terms. For $K \ge 2$ RM factors with `legacyResults = False`, `_compute_random_slope_terms` automatically generates all $2^K - 2$ proper non-empty RM-subset $\times$ `subject` random slopes (omitting the highest-order saturated RM $\times$ `subject` term, which is confounded with residual error):
  - **$K = 1$ or `legacyResults = True`:** Dispatches directly to a single parallel Rust call `jaspbayes_rs.anova_bf_wide` (`@method:lm-anova-bf-wide`, `@method:design-enumerate-models`).
  - **$K \ge 2$ and `legacyResults = False`:** Enumerates the candidate fixed-effect model space *first* via `_enumerate_model_space_with_marginality` (preventing marginality on `A:subject` from forcing fixed `A` into every model), attaches per-model random slopes, deduplicates `unique_terms`, and evaluates all models in one streaming scan via parallel `jaspbayes_rs.eval_models_wide` (normalizing $\ln\mathrm{BF}_{m,0} = \ln\mathrm{BF}_{m,\mathrm{int}} - \ln\mathrm{BF}_{0,\mathrm{int}}$ with propagated relative error $\sqrt{e_m^2 + e_0^2}$).
  - **`enforcePrincipleOfMarginalityRandomSlopes` (default `False`):** When `False`, all $2^K - 2$ random slopes enter every candidate model (including the null model); when `True`, a slope `S_sub:subject` enters a candidate model only if its fixed RM subset `S_sub` is present in that model (as a tested or user-nuisance term).

---

## 2. QML Option Mapping & Defaults

`BayesianRMAnovaOptions` binds QML camelCase keys directly (`ConfigDict(extra="ignore")`), unwrapping QML `{value, types}` envelopes, normalizing `modelPrior` casing, and auto-dividing `PercentField` CI values in $(1, 100)$ by $100$.

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `repeatedMeasuresFactors`, `repeatedMeasuresCells` | `[]`, `[]` | RM factor specs `{name, levels}` ($L_k \ge 2$) and wide scale columns in `itertools.product` order ($C = \prod L_k \ge 2$). |
| `betweenSubjectFactors`, `covariates` | `[]`, `[]` | Optional nominal between-subject factors ($\ge 2$ observed levels) and continuous covariates (merged Zellner block). |
| `modelTerms` | `[]` *(auto)* | List of `{components, isNuisance}`; when omitted, `_default_model_terms` builds full factorial of categorical factors + covariate main effects. |
| `bayesFactorOrder`, `bayesFactorType` | `"bestModelTop"`, `"BF10"` | Reference row 0 (`"bestModelTop"` vs. `"nullModelTop"`) and log-space display transform (`"BF10"`, `"BF01"`, `"LogBF10"` via `jasp_graphs.bf_display_value`). |
| `modelsShown`, `numModelsShown` | `"limited"`, `10` | Truncates displayed Model Comparison rows (`"unlimited"` shows all); never truncates BMA posterior selection. |
| `effects`, `effectsType` | `False`, `"allModels"` | Emits Analysis of Effects (`Eq. (3.2)`, `@method:lm-effects-matched`); `"matchedModels"` (Mathôt) activates only when `enforcePrincipleOfMarginalityFixedEffects = True`. |
| `posteriorEstimates`, `credibleInterval`, `criTable` | `False`, `0.95`, `False` | Triggers `sample_model_averaged_posterior` (`sample_models_posterior_wide`, `Eq. (4.2)`–`(4.3)`) for BMA parameter and $R^2$ tables; `credibleInterval` also sets Descriptives & Q-Q CrI width. |
| `modelAveragedPosteriorPlot`, `groupPosterior`, `qqPlot`, `rsqPlot` | `False`, `"grouped"`, `False`, `False` | Emits BMA marginal posterior plots (`"grouped"` per factor vs. `"individual"` per level), BMA $R^2$ plot, and top-model OLS SVD Q-Q plot. |
| `singleModelTerms`, `singleModelEstimates`, `singleModelCriTable` | `[]`, `False`, `False` | Triggers `sample_single_model_posterior` (`sample_posterior_wide`, `n_chains = 4`) for one explicit model (`[[subject], *random_slopes, *singleModelTerms]`, requires non-empty `singleModelTerms`). |
| `singleModelPosteriorPlot`, `singleModelGroupPosterior`, `singleModelQqPlot`, `singleModelRsqPlot` | `False`, `"grouped"`, `False`, `False` | Emits Single Model marginal posterior plots (`"grouped"` vs. `"individual"`), single-model OLS SVD Q-Q plot, and single-model $R^2$ plot. |
| `postHocTerms`, `postHocNullControl` | `[]`, `True` | Pairwise two-sided JZS $t$ tests ($r = \sqrt{2}/2$) per RM (paired) or between-subject (independent) factor (`ttest_bf_from_stat`, `@method:jzs-ttest-bf`); Westfall multiplicity odds when `True` (`Eq. (3.3)`, `@method:lm-post-hoc`). |
| `priorSpecificationMode`, `customPriorSpecification` | `"acrossParameters"`, `[]` | `"perTerm"` resets base fixed/random scales to `0.5`/`1.0`, retains `cauchyPriorScaleCovariates`, and applies per-term `scaleFixedEffects` to non-covariate terms (`inclusionProbability` used when `modelPrior = "custom"`). |
| `cauchyPriorScaleFixedEffects`, `cauchyPriorScaleRandomEffects`, `cauchyPriorScaleCovariates` | `0.5`, `1.0`, `0.354` | Variance-block Cauchy scales $r_j$ (`Eq. (1.1)`); covariate default is JASP's literal QML float `0.354` (not $\sqrt{2}/4$). |
| `modelPrior` | `"uniform"` | Candidate model prior family: `"uniform"`, `"betaBinomial"`, `"Wilson"`, `"Castillo"`, `"Bernoulli"`, or `"custom"` (`Eq. (3.1)`, `WORKFLOWS.md` Section 4), applied outside CAS. |
| `betaBinomialParameterA`, `betaBinomialParameterB`, `wilsonParameterLambda`, `castilloParameterU`, `bernoulliParameter` | `1.0`, `1.0`, `1.0`, `1.0`, `0.5` | Model-prior hyperparameters (`Wilson` $\to \mathrm{BetaBin}(1, \max(\lambda p, 10^{-6}))$; `Castillo` $u \ge 1 \to \mathrm{BetaBin}(1, \max(p^u, 10^{-6}))$). |
| `integrationMethod`, `samplingMethodNumericAccuracy`, `samplesNumericAccuracy` | `"automatic"`, `"auto"`, `10000` | `"automatic"` $\to$ 1D quad ($m = 1$) / 8-rep RQMC ($m \ge 2$, `10000` draws when `"auto"`); `"laplace"` $\to$ Laplace approximation (`rel_error = NaN`, Eq. `(2.2)`). |
| `samplingMethodMCMC`, `samplesMCMC` | `"auto"`, `1000` | Auto allocates `10000` iterations for BMA (`mcmc_iters_bma`) and `1000` for Single Model Inference (`mcmc_iters_smi`); `"manual"` uses `samplesMCMC` ($\ge 100$) for both. |
| `legacyResults`, `hideNuisanceParameters` | `False`, `True` | `legacyResults = True` omits RM random slopes for $K \ge 2$; `hideNuisanceParameters = True` hides user nuisance terms and `subject` in non-null model labels (random slopes are always omitted from row labels). |
| `enforcePrincipleOfMarginalityFixedEffects`, `enforcePrincipleOfMarginalityRandomSlopes` | `True`, `False` | Controls hereditary pruning of fixed interactions (also gates matched-models effects) and per-model random-slope inclusion. |
| `setSeed`, `seed` | `False`, `1` | Deterministic `eff_seed = seed if setSeed else 42` passed to Rust integration, posterior samplers, and Q-Q helper. |
| `descriptives` | `False` | Emits wide cell-pooled Descriptives table (`Mean`, `SD`, `N`, Student $t$ CrI at `credibleInterval`). |
| `descriptivePlotHorizontalAxis`, `descriptivePlotSeparateLines`, `descriptivePlotSeparatePlot`, `descriptivePlotCi`, `descriptivePlotCiLevel`, `descriptivePlotYAxisLabel` | `""`, `""`, `""`, `True`, `0.95`, `""` | Wide cell-pooled Descriptives Plot (`multi_series_interval` / `descriptives_interval`) with optional separate lines, separate panels, and Student $t$ CI bars. |
| `barPlotHorizontalAxis`, `barPlotSeparatePlots`, `barPlotErrorBars`, `barPlotErrorBarType`, `barPlotCiInterval`, `barPlotHorizontalZeroFix`, `labelYAxisTwo` | `""`, `""`, `False`, `"ci"`, `0.95`, `True`, `""` | Wide cell-pooled Bar Plot with optional Student $t$ `"ci"` or `± 1 SE` (`"se"`) error bars and optional zero baseline. |
| `rainCloudHorizontalAxis`, `rainCloudSeparatePlots`, `rainCloudHorizontalDisplay`, `rainCloudYAxisLabel` | `""`, `""`, `False`, `""` | Lazy long-format Raincloud Plot (optional separate panels and horizontal orientation), guarded at `rm_raincloud_plot = 50,000`. |

---

## 3. Wide-First Zero-Melt Data Pipeline, Missingness & Guardrails

1. **Readiness check:** Requires $\ge 1$ RM factor, $C = \prod L_k \ge 2$, `len(repeatedMeasuresCells) == C`, and every cell slot assigned. Otherwise emits an empty `model_comparison` table and an info callout (`setup_hint`).
2. **Exact cell ordering & zero-melt Rust streaming:** `repeatedMeasuresCells` maps to `itertools.product(*[f.levels for f in rm_factors])` — **first RM factor varies slowest, last varies fastest**. `_wide_arrays_from_df` passes contiguous `float64` cell vectors, `uint32` between-subject level codes, and `float64` covariates directly into `jaspbayes_rs` (`@method:design-streaming-wide`, Eq. `(0.3)`), folding all $S$ subjects into a single `PatternCluster::Collapsed` ($M = 1$) in $< 1\text{ MB}$ working RAM. Long reshaping (`_prepare_long_dataframe`) runs lazily **only** for Q-Q residual plots and Raincloud plots.
3. **Strict listwise subject deletion & validation (`_prepare_wide_dataframe`):**
   - Rejects duplicate column assignments across RM cells, between-subject factors, and covariates (`ValueError`).
   - Checks all RM cells and covariates for `±Inf` *before* row filtering; any infinite value raises `ValueError`.
   - Drops any subject row with a null in any active column (`rm_cells`, `between_factors`, `covariates`) or `NaN` in numeric columns, guaranteeing a complete balanced $S \times C$ design.
   - Enforces $n_{\text{subjects}} \ge 2$, $\ge 2$ observed levels per between-subject factor, non-zero global response variance across all RM cells ($\min_{s,c} y_{s,c} \neq \max_{s,c} y_{s,c}$ in $O(1)$ extra memory), and $\ge 1$ non-nuisance model term.
4. **Factor-level preservation:** RM factors preserve `f.levels` order; between-subject factors preserve Arrow/Polars `pl.Enum` order via `jasp.factor_levels(col)` across Rust models, post-hocs, descriptives, and plots (never alphabetically re-sorted).
5. **View narrowing (`_narrow_rm_view_if_complete`):** For Single Model Inference and per-factor Post-Hoc steps, checks whether unused between-subject/covariate columns are free of nulls, `NaN`, and `±Inf`; if complete, narrows `DatasetView` to required columns only so unrelated edits hit CAS without changing listwise subject selection.
6. **Soft limits & `@jasp.step` caching boundaries:**
   - Soft caps (`jasp.check_limit` / `max_rows`): `rm_factor_levels = 50` (max observed between-subject levels), `rm_model_space = 100` (enumerated models), `rm_post_hoc = 500` (pairwise comparisons $\binom{L}{2}$, `report.optional`), `rm_qq_plot = 100,000` ($S \cdot C$ observations, `cache = "never"`, `report.optional`), and `rm_raincloud_plot = 50,000` ($S \cdot C$ observations, `cache = "never"`, `report.optional`).
   - `fit_bayesian_rm_anova`, `sample_single_model_posterior`, and `sample_model_averaged_posterior` use `@jasp.step(cache="always")` (freezing seeded RQMC/MCMC draws). **`_apply_rm_model_priors` runs outside CAS**, so changing `modelPrior`, prior hyperparameters, `bayesFactorOrder`, `bayesFactorType`, `modelsShown`, or `effectsType` hits 100% cache on Rust BF evaluation.

---

## 4. Tables, Plots & Auxiliary Formulas

### Tables & Exact Footnote Triggers (8 Tables)
1. **Model Comparison (`model_comparison`):** `[Models, P(M), P(M|data), BFₘ, BF, error %]`. Row 0 shows `0.0` (`LogBF10`) or `1.0` (`BF10`/`BF01`) with blank (`None`) `error %`; other rows show relative BF vs. row 0 and propagated `error %` $= 100\sqrt{e_m^2 + e_{\mathrm{ref}}^2}$ (blank when non-finite, e.g., Laplace). Footnotes: `fn_nuisance` (*"All models include `<nuisance_user>`[, and random slopes for all repeated measures factors]."*), `fn_legacy_warn` ($K \ge 2$, `legacyResults = True`), and `fn_trunc` (`modelsShown = "limited"` with omitted rows).
2. **Analysis of Effects (`analysis_of_effects`):** `[Effects, P(incl), P(excl), P(incl|data), P(excl|data), BF_incl]`, computed in exact log-space (`Eq. (3.2)`). Footnote `fn_effects` cites Sebastiaan Mathôt's matched-models rule when `effectsType = "matchedModels"` and `enforcePrincipleOfMarginalityFixedEffects = True`, else *"Effects are computed across all models."*
3. **Model Averaged Posterior Summary (`model_averaged_posterior_summary`):** `[Variable, Level, Mean, SD, Lower, Upper]` at `credibleInterval` (excluding `sig2` and subject intercepts/slopes via `_is_subject_param`); footnote `fn_rm_bma_omitted` triggers when `omitted_mass > 1e-3`.
4. **Model Averaged $R^2$ (`model_averaged_r2`):** Single row `[Mean, Lower, Upper]` at `credibleInterval`; footnote `fn_rm_r2_omitted` triggers when `omitted_mass > 1e-3`.
5. **Single Model Posterior Summary (`single_model_posterior_summary`):** Same 6 columns for `singleModelTerms` (+ `subject` + optional random slopes).
6. **Single Model $R^2$ (`single_model_r2`):** Single row `[Mean, Lower, Upper]` for the single model.
7. **Post Hoc Comparisons (`post_hoc/{factor_name}`):** Emitted per factor via `jasp_bayes.emit_westfall_post_hoc_table` with columns `["", "", Prior Odds, Posterior Odds, BF_U, error %]`, inverting both `Prior Odds` and `BF_U` cleanly for `BF01`, and attaching Westfall footnote `fn_ph_{factor_name}` when `postHocNullControl = True`.
8. **Descriptives (`descriptives`):** `[RM factors..., Between-subject factors..., Mean, SD, N, Lower, Upper]` using Student $t$ CrI $\bar{y} \pm t_{1 - \alpha/2, n - 1} (s / \sqrt{n})$ at `credibleInterval` (half-width `0` if $n \le 1$).

### Post-Hoc, Collapsed Posterior & Density Curves
- **Wide-array post-hoc $t$ tests (`compute_rm_post_hoc`):** For a within-subject RM factor, averages each subject across cells sharing level $l$, forms paired differences $d_{s,ij}$, and calls `jaspbayes_rs.ttest_bf_from_stat` ($n_1 = S, n_2 = \text{None}, r = \sqrt{2}/2$, two-sided; rejects zero paired SD). For a between-subject factor, averages each subject across all $C$ RM cells, computes pooled two-sample $t$ (requiring $n_1, n_2 \ge 2$ and $s_p^2 > 0$), and calls `ttest_bf_from_stat` ($n_1, n_2, r = \sqrt{2}/2$). Westfall multiplicity sets $P(H_0) = 0.5^{2/L}$ if `postHocNullControl = True` (else $0.5$), $\mathrm{Prior\ Odds} = (1 - P(H_0))/P(H_0)$, and $\mathrm{Posterior\ Odds} = \exp(\ln\mathrm{Prior\ Odds} + \ln\mathrm{BF}_{10,U})$ (Eq. `(3.3)`).
- **Collapsed posterior, Cochran $R^2$ & adaptive BMA budget:** Dispatches to $O(1)$ in $S$ collapsed Hybrid-MH and exact $O(1)$ Cochran Gelman $R^2$ (Eq. `(4.2)`–`(4.3)`, `@method:lm-collapsed-posterior`, `@method:lm-cochran-r2`) with `n_chains = 4` for Single Model Inference (`sample_posterior_wide`) and `n_chains = 2` for BMA (`sample_models_posterior_wide`). BMA selects models via `select_bma_models(target_mass=0.999, min_prob=1e-5, max_models=512)` (`WORKFLOWS.md` Section 2) and allocates per-model iterations and seeds adaptively:

```math
S_m = \max\!\bigl(400,\; \min\!\bigl(S_{\mathrm{BMA}},\; \mathrm{round}(4\, w_m\, S_{\mathrm{BMA}})\bigr)\bigr),
\qquad
\text{seed}_m = \text{eff\_seed} + 17 m.
```

- **Exact BMA moments & quantiles vs. Gaussian-mixture density curves:** Conditional parameter means and SDs use exact law-of-total-variance mixture moments over active models containing each parameter, while medians and CrIs use **exact weighted empirical MCMC quantiles** (`weighted_empirical_quantiles`, `WORKFLOWS.md` Section 2; same for BMA $R^2$). Parameter labels split `"mu"` $\to$ `("Intercept", "")` and interactions into `"A ✻ B"` / `"L1 & L2"` (`_split_param_name`). For smooth rendering (`_eval_summary_density`, `_build_rsq_plot`), plotted curves evaluate a moment-matched Gaussian mixture $\sum_k w_k \mathcal{N}(x; \mu_k, \max(\sigma_k, \epsilon)^2)$ over 160 points ($\epsilon = 10^{-4}$) for parameters and 200 points clipped to $[0, 1]$ ($\epsilon = 10^{-3}$, zero-anchored at $0$ and $1$) for $R^2$, while retaining exact empirical CrI markers.

### Diagnostic Q-Q & Wide Cell-Pooled Plots
- **OLS SVD hat-matrix Q-Q plot (`_compute_ols_residuals_with_cri`, `qq_plot_with_cri`):** Fits sum-to-zero OLS on the melted design of the highest-posterior (`qqPlot`) or user-specified (`singleModelQqPlot`) model via rank-revealing thin SVD ($s_j > 10^{-10} s_0$), computes residuals $e = y - U_k U_k^\top y$, $\hat{\sigma}^2 = \max(\lVert e \rVert^2 / \max(N - r, 1), 10^{-12})$, leverages $h_{ii} = \lVert U_{k,i\cdot} \rVert^2$, and pointwise normal intervals $e_i \pm z_{1-\alpha/2}\sqrt{\hat{\sigma}^2 h_{ii}}$, standardized by $(e - \bar{e})/s_e$ against Blom/Filliben theoretical quantiles ($a = 0.375$ if $N \le 10$ else $0.5$).
- **Chan's parallel variance pooling (`_wide_cell_summary`, `_pool_cell_summary`):** Summarizes wide cells once into $O(1)$ in $S$ sufficient triples $(n_c, \bar{y}_c, M_{2,c})$ and pools exactly across any subset of factors for the Descriptives table, Descriptives Plot, and Bar Plot:

```math
n = \sum_c n_c,
\qquad
\bar{y} = \frac{\sum_c n_c \bar{y}_c}{n},
\qquad
M_2 = \sum_c \bigl(M_{2,c} + n_c (\bar{y}_c - \bar{y})^2\bigr),
\qquad
s = \sqrt{\frac{M_2}{n - 1}}.
```

---

## 5. Known Differences vs. `jaspAnova` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspAnova` R + `BayesFactor 0.9.12-4.8` | `jasp-anova` + `jaspBayesCore` |
|---|---|---|
| **Data Layout & Schur Reduction** | Melts RM data to long format and forms dense $O((Sk)^3)$ matrices in `BayesFactor::lmBF` / `anovaBF`. | Zero-melt streaming wide path (`build_from_wide`) + PSD pattern-collapsed Schur complement ($M = 1$, Eq. `(0.3)`, `(1.3)`): $O(1)$ memory and $O(1)$ per-eval time in $S$. |
| **Integration & Default Seed** | Crude Monte Carlo importance sampling ($O(N^{-1/2})$ error) with unseeded R RNG when `setSeed = False`. | Deterministic 1D quadrature ($m = 1$) and 8-replicate shifted-Halton RQMC ($m \ge 2$, 10×–380× smaller error, Ch. 03 Sec. 6); deterministic `eff_seed = 42` frozen in CAS when `setSeed = False`. |
| **Posterior Sampling & $R^2$** | Dense Gibbs over all $S \cdot k$ subject intercepts/slopes via `BayesFactor::posterior`. | $O(1)$ in $S$ collapsed Hybrid-MH in $u = \ln g$ space + exact $O(1)$ Cochran Gelman $R^2$ (Eq. `(4.2)`–`(4.3)`), adaptive BMA budget (`n_chains = 2` BMA, `4` SMI). |
| **Extreme-Fit `BF_M` / `BF_incl`** | Linear-scale $1 - P(M \mid \text{data})$ subtraction can underflow or produce `NaN`/`Inf` when one model dominates. | Strictly log-space `logsumexp` posteriors, leave-one-out `BF_M`, and all/matched `BF_incl` (Eq. `(3.2)`). |
| **Residual Q-Q Plot Intervals** | Derived from Bayesian MCMC posterior predictive residuals. | Fast OLS SVD residuals with hat-matrix normal intervals $e_i \pm z_{1-\alpha/2}\sqrt{\hat{\sigma}^2 h_{ii}}$ on the top-posterior (or single) model. |
| **Posterior Density Curves** | Non-parametric KDE over raw posterior MCMC draws. | Exact weighted empirical MCMC quantiles for tables and CrI markers; smooth Gaussian-mixture curves for density plots (`_eval_summary_density`, `_build_rsq_plot`). |
| **`postHocNullControl = False`** | Unchecking null control omits or restricts Westfall-adjusted post-hoc output. | Still emits the Post Hoc Comparisons table with `Prior Odds = 1` ($P(H_0) = 0.5$), no `, U` header suffix, and no Westfall footnote. |
| **Single Model Random Slopes** | Reflects random-slope marginality settings in single-model specification. | Attaches `subject` and (for $K \ge 2$, `legacyResults = False`) all $2^K - 2$ RM random slopes regardless of `enforcePrincipleOfMarginalityRandomSlopes`; omits them only when `legacyResults = True`. |
| **Minimum $S$ & Covariate Scale** | Allows degenerate edge checks downstream; `BayesFactor` default covariate scale is $\sqrt{2}/4 \approx 0.353553$. | Enforces $n_{\text{subjects}} \ge 2$ complete subjects upfront; uses JASP's literal QML default `cauchyPriorScaleCovariates = 0.354`. |
