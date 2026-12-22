# Methods Card: Bayesian ANOVA & ANCOVA (`AnovaBayesian`, `AncovaBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, guardrails, tables, plots, and footnotes in `jasp-anova` (`src/jasp_anova/{bayesian_anova.py, _common.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 03: Bayesian ANOVA, ANCOVA & Repeated-Measures Linear Models](../../../../../tmp/jaspbayes-rs/docs/methods/03-anova-lm.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis IDs:** `AnovaBayesian`, `AncovaBayesian`
- **Source:** `python/modules/jasp-anova/src/jasp_anova/{bayesian_anova.py, _common.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 03 Equations `(0.1)`–`(0.3)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.3)`, `(3.1)`–`(3.3)`, `(4.1)`–`(4.2)`
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Sections 1–2, 4)
- **Reference R Implementation:** `jaspAnova` + `BayesFactor 0.9.12-4.8` (`lmBF`, `anovaBF`, `nWayAOV`, `ttestBF`)

---

## 1. Statistical Model & Analysis Scope

Both `AnovaBayesian` and `AncovaBayesian` evaluate candidate models under the Rouder, Morey, Speckman, & Province (2012) multi-g hierarchical normal linear model (Chapter 03, Eq. `(1.1)`–`(1.2)`, `@method:lm-log-target`):
```math
y = \mu\mathbf{1}_N + X\beta + \varepsilon, \qquad
\varepsilon \sim \mathcal{N}(0, \sigma^2 I_N), \qquad
p(\mu, \sigma^2) \propto \frac{1}{\sigma^2}, \qquad
\beta_j \mid g_j, \sigma^2 \stackrel{\text{ind}}{\sim} \mathcal{N}(0, g_j \sigma^2 I_{p_j}), \qquad
g_j \stackrel{\text{ind}}{\sim} \mathrm{Inv\text{-}}\chi^2(1, r_j^2).
```

- **Design parameterization & marginal likelihood:** Fixed factors use deterministic normalized Helmert sum-to-zero contrasts $Q_a$ (`Eq. (0.1)`, `@method:design-orthonormal-contrasts`, `@method:design-term-block`); random factors use unreduced $I_a$ indicators; responses are normalized to unit-norm centered residuals (`Eq. (0.3)`, `@method:design-streaming-table`) for exact shift/scale invariance. Each candidate model dispatches individually to `jaspbayes_rs.lm_bf` (`@method:lm-bf`, `@method:lm-integrate-submodel`), selecting 1D eigendecomposition quadrature (`Eq. (1.2)`, `(2.1)`, `@method:lm-eval-eigen-1d`), dense positive-sum Cholesky (`Eq. (1.2)`, `@method:lm-eval-dense`), or cancellation-free single-grouping-factor block Schur (`Eq. (1.3)`, `@method:lm-eval-schur`, `@method:lm-schur-psd-delta`), with $m \ge 2$ blocks integrated via Laplace (`Eq. (2.2)`, `@method:lm-laplace-mode`) or 8-replicate Cranley–Patterson shifted-Halton Student $t_5$ RQMC (`Eq. (2.3)`).
- **`AnovaBayesian`:** Categorical `fixedFactors` and `randomFactors` only. `cauchyPriorScaleCovariates` is hidden in QML and ignored in Python (internally fixed to `0.354`).
- **`AncovaBayesian`:** Extends `AnovaBayesian` with continuous `covariates` (sample-mean centered; covariate-only designs with no factors are permitted). Matching `BayesFactor::nWayAOV`, **all** continuous terms in a submodel (covariate main effects and `factor:covariate` interactions) merge into a **single Zellner-whitened block** sharing $g_c$ and scale $r_c$ (`Eq. (0.2)`, `@method:design-slice-submodel`, `@method:design-cont-whitening`, default `cauchyPriorScaleCovariates = 0.354`). Under `priorSpecificationMode = "perTerm"`, covariate-containing rows in `customPriorSpecification` are skipped and retain `cauchyPriorScaleCovariates`.
- **Candidate model space:** `_enumerate_models` enumerates valid subsets of non-nuisance terms (mirroring `Eq. (3.1)` / `@method:design-enumerate-models`), forcing all `isNuisance` terms into every candidate model including the null model at index `0`.

---

## 2. QML Option Mapping & Defaults

`BayesianAnovaOptions` and `BayesianAncovaOptions` bind QML camelCase keys directly (`extra="ignore"`), unwrap `{value, types}` envelopes, normalize `modelPrior` casing, and auto-divide `PercentField` CI values in $(1, 100)$ by $100$.

| UI / QML Option (Python Field) | Default | Mathematical Role & Engine Dispatch |
|---|---|---|
| `dependent`, `fixedFactors`, `randomFactors`, `covariates` *(ANCOVA only)* | `""`, `[]`, `[]`, `[]` | Single scale outcome, categorical fixed/random factors ($\ge 2$ observed levels each), and continuous covariates (`coerce_single_str` / `coerce_str_list`). |
| `modelTerms` | `[]` *(auto)* | List of `{components, isNuisance}`; when omitted, `default_model_terms` creates all factor main effects and interactions up to full order plus covariate main effects (all `isNuisance = False`). |
| `singleModelTerms` | `[]` | Explicit term list for Single Model Inference; automatically merged and deduplicated with all `isNuisance` terms before calling `_posterior_sample_step`. |
| `bayesFactorOrder`, `bayesFactorType` | `"bestModelTop"`, `"BF10"` | Reference model at row 0 (`"bestModelTop"` vs. `"nullModelTop"`) and log-space display transform (`"BF10"`, `"BF01"`, `"LogBF10"` via `jasp_graphs.bf_display_value`). |
| `modelsShown`, `numModelsShown`, `hideNuisanceParameters` | `"limited"`, `10`, `True` | Truncates displayed Model Comparison rows (`"unlimited"` shows all) without truncating BMA; omits nuisance term names from non-null model labels when `True`. |
| `effects`, `effectsType` | `False`, `"allModels"` | Emits `Analysis of Effects` across all models or Sebastiaan Mathôt's `"matchedModels"` (`Eq. (3.2)`, `@method:lm-effects-matched`; forced to `"allModels"` if fixed marginality is off). |
| `posteriorEstimates`, `criTable`, `credibleInterval` | `False`, `False`, `0.95` | Triggers BMA posterior sampling (`select_bma_models` + `_posterior_sample_step`) for parameter summary and Gelman $R^2$ tables; `credibleInterval` controls BMA, SMI, Q-Q, and Descriptives CrIs. |
| `modelAveragedPosteriorPlot`, `groupPosterior`, `qqPlot`, `rsqPlot` | `False`, `"grouped"`, `False`, `False` | BMA marginal posterior density plots (`"grouped"` per factor vs. `"individual"` per level), posterior predictive residual Q-Q plot, and posterior $R^2$ density plot. |
| `singleModelEstimates`, `singleModelCriTable`, `singleModelPosteriorPlot`, `singleModelGroupPosterior`, `singleModelQqPlot`, `singleModelRsqPlot` | `False`, `False`, `False`, `"grouped"`, `False`, `False` | Single Model Inference tables and plots evaluated on `[*nuisance_safe, *singleModelTerms]` whenever `singleModelTerms` is non-empty. |
| `postHocTerms`, `postHocNullControl` | `[]`, `True` | Pairwise two-sided JZS independent $t$ tests ($r = \sqrt{2}/2$, `paired = False`) per selected **fixed** factor (`@method:lm-post-hoc`, `Eq. (3.3)`); Westfall (1997) odds correction when `True`. |
| `priorSpecificationMode`, `customPriorSpecification` | `"acrossParameters"`, `[]` | `"acrossParameters"` uses shared $r$ scales; `"perTerm"` resets shared fixed/random scales to `0.5`/`1.0` and applies `scaleFixedEffects` per non-covariate term (`inclusionProbability` used by `modelPrior = "custom"`). |
| `cauchyPriorScaleFixedEffects`, `cauchyPriorScaleRandomEffects`, `cauchyPriorScaleCovariates` | `0.5`, `1.0`, `0.354` | Block Cauchy scales $r_j$ (`Eq. (1.1)`); ANCOVA covariate default is the literal JASP QML float `0.354` (not $\sqrt{2}/4 \approx 0.353553$). |
| `modelPrior`, `betaBinomialParameter{A,B}`, `wilsonParameterLambda`, `castilloParameterU`, `bernoulliParameter` | `"uniform"`, `1.0`, `1.0`, `1.0`, `1.0`, `0.5` | Candidate model prior weights via `jasp_bayes.compute_model_prior_weights` (`uniform`, `betaBinomial`, `Wilson`, `Castillo`, `Bernoulli`, `custom`; `WORKFLOWS.md` Section 4). |
| `integrationMethod`, `samplingMethodNumericAccuracy`, `samplesNumericAccuracy` | `"automatic"`, `"auto"`, `10000` | `"automatic"` $\to$ 1D quad / 8-rep RQMC (`10000` draws when `"auto"`, else `samplesNumericAccuracy >= 100`); `"laplace"` $\to$ Eq. `(2.2)` (`rel_error = NaN`, passes `10000` to CAS key). |
| `samplingMethodMCMC`, `samplesMCMC` | `"auto"`, `1000` | Posterior draws per model (`n_chains = 4`): `"auto"` uses **`10000`** for BMA (`mcmc_iters_bma`) and **`1000`** for SMI (`mcmc_iters_smi`); `"manual"` uses `samplesMCMC >= 100` for both. |
| `enforcePrincipleOfMarginalityFixedEffects`, `setSeed`, `seed` | `True`, `False`, `1` | Controls hereditary pruning in `_enumerate_models`, `"custom"` priors, and matched effects; effective seed is `seed` if `setSeed = True`, else **`42`**. *(RM fields `enforcePrincipleOfMarginalityRandomSlopes` and `legacyResults` are accepted and ignored.)* |
| `descriptives`, `descriptivePlot*`, `barPlot*`, `rainCloud*` | `False`, CI `True`/`0.95`, Bar err `False`/`"ci"`/`0.95`/zero `True`, Raincloud horiz `False` | Grouped Descriptives table (requires non-empty `fixedFactors`) and common Vega-Lite v6 Descriptives, Bar, and Raincloud plots (`emit_anova_common_plots`). |

---

## 3. Preprocessing, Level Ordering, Guardrails & Caching

1. **Empty selection guard:** If `dependent` is empty or both `all_facs` and `covs` are empty, emits an empty `model_comparison` table and an info callout (`setup_hint`). In `AncovaBayesian`, covariate-only designs (`covs` non-empty, `all_facs` empty) proceed normally.
2. **Strict listwise filtering:** Selects `[dependent, *fixedFactors, *randomFactors, *covariates]` and retains rows where `dependent` and all covariates satisfy `is_finite()` and all factors satisfy `is_not_null()`, preserving original `base_row_ids` for interactive point selection on Q-Q and Raincloud plots.
3. **Factor-level preservation:** `factor_level_orders` calls `jasp.factor_levels(col, observed_only=True)` on `df_clean`, preserving Arrow `pl.Enum` category order (numeric order for numeric columns; lexicographic for raw strings) without alphabetical re-sorting. Explicit `factor_levels` are forwarded to `lm_bf`, `sample_posterior`, `post_hoc_comparisons`, tables, and plot axes.
4. **D11-safe internal identifiers:** `_det_safe_id` maps fixed factors, random factors, and covariates to deterministic, order-independent `F_<blake2b4>`, `R_<blake2b4>`, and `C_<blake2b4>` tokens (4-byte BLAKE2b hex) prior to Rust dispatch. All rendered labels decode via `build_display_map` (`data.display_name` / `jg.decode_label`), interaction terms join with `" ✻ "` (`" & "` for levels), and node/footnote IDs sanitize via `clean_slug`.
5. **Validation & overridable soft caps:** Raises `ValueError` if `df_clean.height < 3`, any factor has `< 2` observed unique levels, `modelTerms` is empty, or all terms are nuisance (`tested_safe` empty). Soft limits (`jasp.check_limit`): `models <= 100` (`banova_model_space`), `observations <= 100,000` for BMA and SMI Q-Q plots (`banova_qq_plot`, `banova_single_qq_plot`), and `observations <= 50,000` for Raincloud plots (`anova_raincloud_plot`, inside `report.optional`).
6. **Per-model & per-factor CAS caching:** `_slice_model_inputs` canonicalizes term order (`_canon_model_terms`) and slices only active columns/scales before invoking `@jasp.step(cache="always")` `_single_model_bf_step` (`jaspbayes_rs.lm_bf`) and `_posterior_sample_step` (`jaspbayes_rs.sample_posterior`, `n_chains = 4`), and `@jasp.step(cache="auto")` `_bayes_posthoc_step` (`jaspbayes_rs.post_hoc_comparisons`) per factor. Toggling model priors, ordering, or display tables reuses cached BFs and posterior draws with zero recomputation.

---

## 4. Tables, Plots & Auxiliary Formulas

### Report Tables & Exact Footnote Triggers (8 Tables)
1. **`model_comparison` (*Model Comparison*):** Columns `[Models, P(M), P(M|data), BFₘ, BF symbol, error %]`. Posterior probabilities and linear `BFₘ` come from log-space `jasp_bayes.compute_model_posteriors`. Models sort descending by `(post_prob, log_bf10)` (with null moved to row 0 under `nullModelTop`). Row 0 reports `1.0` (`0.0` under `LogBF10`) and blank `error %`; row $m > 0$ reports relative BF against row 0 and quadrature error $100\sqrt{e_m^2 + e_{\mathrm{ref}}^2}$ where $e_m = \sqrt{e_{m,\mathrm{raw}}^2 + e_{0,\mathrm{raw}}^2}$ ($e_0 = 0$; blank if non-finite such as under `laplace`). Footnotes: `fn_nuis` (*"All models include `<nuis>`."*) when nuisance terms exist; `fn_trunc` (*"Table displays the top `<k>` of `<M>` models."*) when truncated.
2. **`analysis_of_effects` (*Analysis of Effects*):** Columns `[Effects, P(incl), P(excl), P(incl|data), P(excl|data), BF_incl symbol]`. Partitions models across all models or Mathôt matched models (`Eq. (3.2)`, excluding strict higher-order interactions containing the effect and pairing each included model with its exact stripped counterpart). Reports **unrenormalized** marginal sums $P(\mathrm{incl})$ and $P(\mathrm{excl})$ (so $P(\mathrm{incl}) + P(\mathrm{excl}) < 1$ under matched models with interactions) and log-space $\ln\mathrm{BF}_{\mathrm{incl}} = (\ln P(\mathrm{incl} \mid y) - \ln P(\mathrm{excl} \mid y)) - (\ln P(\mathrm{incl}) - \ln P(\mathrm{excl}))$. Footnote `fn_eff` documents Mathôt matched-model vs. all-model scope.
3. **`model_averaged_posterior_summary` (*Model Averaged Posterior Summary*):** Columns `[Variable, Level, Mean, SD, Lower, Upper]` at `credibleInterval`, omitting `sig2` and `g_*`. Attaches `fn_bma_omitted` whenever `omitted_mass > 1e-3` ($0.1\%$).
4. **`model_averaged_r2` (*Model Averaged R²*):** Columns `[Mean, Lower, Upper]` at `credibleInterval`. Attaches `fn_r2_omitted` whenever `omitted_mass > 1e-3`.
5. **`single_model_posterior_summary` (*Single Model Posterior Summary*):** Same columns as Table 3 for `[*nuisance_safe, *singleModelTerms]` (when `singleModelTerms` is non-empty).
6. **`single_model_r2` (*Single Model R²*):** Same columns as Table 4 for the specified single model.
7. **`post_hoc/<slug>` (*Post Hoc Comparisons — `<factor>`*):** Emitted per selected fixed factor via `jasp_bayes.emit_westfall_post_hoc_table` with columns `["", "", Prior Odds, Posterior Odds, BF_U symbol, error %]` (`Eq. (3.3)`, inverting odds and BF cleanly under `BF01`). Attaches `fn_ph_<slug>` (`WESTFALL_POST_HOC_FOOTNOTE`) and appends `, U` to the BF header when `postHocNullControl = True`.
8. **`descriptives` (*Descriptives - `<dependent>`*):** Emitted when `descriptives = True` and `fixedFactors` is non-empty via `compute_grouped_descriptives`: `[<fixedFactors...>, N, Mean, SD, SE, Coefficient of variation, Lower, Upper]` with Jeffreys-prior equal-tailed credible interval at `credibleInterval`:
```math
\bar{y}_c \pm t_{1 - \alpha/2,\, n_c - 1}\,\frac{s_c}{\sqrt{n_c}}
\qquad (\text{blank when } n_c \le 1).
```

### Conditional BMA Mixing, Weighted KDE & Posterior Predictive Q-Q Residuals
- **Conditional-on-inclusion BMA (`_mix_model_posteriors`):** Selects active models via `jasp_bayes.select_bma_models` (`target_mass = 0.999`, `min_prob = 1e-5`, `max_models = 512`, retaining the top model for every term with inclusion mass $\ge 10^{-4}$). For each parameter $\theta$ present in active subset $\mathcal{A}_\theta$, conditional weights $\tilde{w}_m = w_m / \sum_{j \in \mathcal{A}_\theta} w_j$ yield exact law-of-total-variance moments:
```math
\bar{\mu}_\theta = \sum_{m \in \mathcal{A}_\theta} \tilde{w}_m \mu_m, \qquad
\mathrm{SD}_\theta = \sqrt{\sum_{m \in \mathcal{A}_\theta} \tilde{w}_m \bigl(\sigma_m^2 + \mu_m^2\bigr) - \bar{\mu}_\theta^2},
```
  while equal-tailed median and CrI bounds use exact `weighted_empirical_quantiles` over raw posterior draws (unconditional weights $w_m$ over all retained models for Gelman $R^2$).
- **Posterior density & $R^2$ plots (`_emit_marginal_posterior_plots`, `_build_rsq_plot`):** Evaluates `weighted_empirical_kde` (Silverman bandwidth using Kish effective sample size $n_{\mathrm{eff}} = 1 / \sum w_i^2$) on a 160-point grid (`grouped` overlaid curves + staggered mean/CrI rules, or `individual` `jg.marginal_posterior`) and a 200-point grid in $[0, 1]$ with `reflect_bounds = (0.0, 1.0)` for $R^2$ (clamping boundary densities at `0`/`1` and skipping degenerate null point mass at $R^2 = 0$ in fallback mode).
- **Posterior predictive Q-Q residuals (`_compute_posterior_predictive_residuals`, `qq_plot_with_cri`):** Draws $800$ samples allocated across models by $\mathrm{Multinomial}(800, w)$ (weight `[1.0]` for SMI). For each model, forms the full one-hot/centered covariate design matrix $Z$ aligned with `summaries`, takes thin SVD $Z = U S V^\top$ keeping $s_j > 10^{-10} s_0$ ($U_k \in \mathbb{R}^{N \times r}$), and samples orthogonal-projection residuals using each model's posterior mean $\bar{\mu}$ and $\bar{\sigma}^2$:
```math
\hat{y}^{(d)} = Z\bar{\mu} + U_k \epsilon^{(d)}, \qquad
\epsilon^{(d)} \sim \mathcal{N}\!\bigl(0,\, \bar{\sigma}^2 I_r\bigr), \qquad
r^{(d)} = y - \hat{y}^{(d)}.
```
  Mean residuals and pointwise equal-tailed CrI quantiles are standardized by residual mean/SD and plotted against Blom/Filliben normal quantiles ($a = 0.375$ if $n \le 10$, else $0.5$) with an IQR reference line. Common Descriptives (`"ci"`), Bar (`"ci"`/`"se"`), and Raincloud plots render via `emit_anova_common_plots`.

---

## 5. Known Differences vs. `jaspAnova` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspAnova` R + `BayesFactor 0.9.12-4.8` | `jasp-anova` + `jaspBayesCore` |
|---|---|---|
| **Marginal Likelihood Integration** | Crude Monte Carlo importance sampling for $m \ge 2$ ($O(N^{-1/2})$ error) and adaptive `stats::integrate` for $m = 1$. | Deterministic multi-mode 1D quadrature (`Eq. (2.1)`) and 8-replicate Cranley–Patterson shifted-Halton Student $t_5$ RQMC (`Eq. (2.3)`), yielding 10×–380× lower error at equal draws. |
| **Posterior Sampler Dispatch** | Dense conjugate Gibbs sampler (`BayesFactor::posterior`) across all models. | Dispatches pure fixed/continuous models (`k_max == 0`) to the exact $O(1)$ in $N$ collapsed Hybrid-MH sampler (`@method:lm-collapsed-posterior`, `Eq. (4.2)`); uses dense conjugate Gibbs (`@method:lm-gibbs-posterior`, `Eq. (4.1)`) when random factors are present. |
| **Default RNG Seeding** | Unseeded R session RNG when `setSeed = FALSE`. | Deterministic `eff_seed = 42` frozen in CAS (`cache="always"`) when `setSeed = False`. |
| **Log-Space Odds & `BFₘ` Display** | Linear-scale R arithmetic for `BFₘ` and `BF_incl`; displays `log(BFₘ)` under `LogBF10`. | Cancellation-free log-space `logsumexp` / leave-one-out `BFₘ` and `BF_incl`; `BFₘ` column always displays linear `BFₘ` (even under `bayesFactorType = "LogBF10"`). |
| **Model Ordering & BMA Subsetting** | Sorts by posterior probability; averages across all models in `jaspAnova`. | Deterministic descending `(post_prob, log_bf10)` sort; `select_bma_models` caps BMA sampling at 99.9% cumulative mass ($\le 512$ models) with `fn_bma_omitted` / `fn_r2_omitted` disclosure above `0.1%` omitted mass. |
| **`postHocNullControl = False`** | Suppresses post-hoc table output when null control is unchecked. | Still emits the uncorrected pairwise table (`Prior Odds = 1`, `Posterior Odds = BF`, no `, U` header suffix, no Westfall footnote). |
| **Residual Q-Q Credible Bars** | Computes residuals from per-draw MCMC parameter vectors. | Uses 800 fast SVD orthogonal-projection draws $y - (Z\bar{\mu} + U_k\epsilon)$ from each model's posterior mean $\bar{\mu}$ and $\bar{\sigma}^2$. |
| **Documented Implementation Caveats** | `perTerm` interaction scales match regardless of component order; `NA`/`Inf` cells formatted by R. | (1) Under `priorSpecificationMode = "perTerm"`, `rscale_effects` keys store unsorted `item.components` order (`term_key(sc)`) while `_slice_model_inputs` filters against canonically sorted safe-ID keys, so interaction overrides whose safe IDs are not lexicographically sorted silently fall back to default $r$ scales. (2) `sanitize_row` converts non-finite (`NaN`/`±Inf`) table values to blank (`None`). |
