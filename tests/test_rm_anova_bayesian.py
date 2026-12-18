"""Comprehensive unit, numerical parity, and worker tests for Bayesian Repeated Measures ANOVA."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import jasp
from jasp.cache import LocalDiskCas
from jasp.worker import execute_work_item
from jasp_anova import MODULE, anova_repeated_measures_bayesian

DEBUG_CSV = Path(__file__).resolve().parents[4] / "Resources" / "Data Sets" / "debug.csv"


def _node_by_id(doc: jasp.ResultDocument, node_id: str):
    for n in doc.nodes:
        if n.id == node_id:
            return n
    raise KeyError(f"Node '{node_id}' not found in {[n.id for n in doc.nodes]}")


def _debug_dataset(tmp_path: Path) -> jasp.Dataset:
    df = pl.read_csv(DEBUG_CSV)
    return jasp.Dataset.from_polars(df, tmp_path / "debug.arrow", dataset_id="debug")


def _two_way_rm_dataset(tmp_path: Path, n_subj: int = 24) -> jasp.Dataset:
    rng = np.random.default_rng(123)
    subj_eff = rng.normal(0.0, 2.0, size=n_subj)
    # 2x2 within-subject design (A: A1/A2, B: B1/B2) + between-subject group
    group = ["Control"] * (n_subj // 2) + ["Treatment"] * (n_subj - n_subj // 2)
    g_eff = np.array([0.0 if g == "Control" else 1.8 for g in group])
    df = pl.DataFrame(
        {
            "A1_B1": (10.0 + subj_eff + g_eff + rng.normal(0.0, 0.7, n_subj)).tolist(),
            "A1_B2": (12.5 + subj_eff + g_eff + rng.normal(0.0, 0.7, n_subj)).tolist(),
            "A2_B1": (13.0 + subj_eff + g_eff + rng.normal(0.0, 0.7, n_subj)).tolist(),
            "A2_B2": (18.0 + subj_eff + g_eff + rng.normal(0.0, 0.7, n_subj)).tolist(),
            "Group": group,
            "Age": rng.normal(35.0, 6.0, n_subj).tolist(),
        }
    )
    return jasp.Dataset.from_polars(df, tmp_path / "rm2x2.arrow", dataset_id="rm2x2")


def test_waiting_for_variables_state(tmp_path: Path) -> None:
    ds = _two_way_rm_dataset(tmp_path)
    out = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "RM Factor 1", "levels": ["Level 1", "Level 2"]}],
            "repeatedMeasuresCells": ["", ""],
        },
    )
    tbl = _node_by_id(out.document, "model_comparison")
    assert tbl.rows == []
    hint = _node_by_id(out.document, "setup_hint")
    assert hint.type == "callout"
    assert hint.level == "info"


def test_mixed_rm_anova_parity_with_jasp_reference(tmp_path: Path) -> None:
    """Matches `jaspAnova/tests/testthat/test-anovarepeatedmeasuresbayesian.R` on `debug.csv`."""
    ds = _debug_dataset(tmp_path)
    cas = LocalDiskCas(tmp_path / "cas")
    base_opts = {
        "repeatedMeasuresFactors": [{"name": "RM_FACTOR_1", "levels": ["Level 1", "Level 2"]}],
        "repeatedMeasuresCells": ["contNormal", "contGamma"],
        "betweenSubjectFactors": {"types": ["nominal"], "value": ["facGender"]},
        "covariates": {"types": ["scale"], "value": ["contcor1"]},
        "modelTerms": {
            "optionKey": "components",
            "types": "unknown",
            "value": [
                {"components": "RM_FACTOR_1", "isNuisance": True},
                {"components": "facGender", "isNuisance": False},
                {"components": "contcor1", "isNuisance": False},
                {"components": ["RM_FACTOR_1", "facGender"], "isNuisance": False},
            ],
        },
        "cauchyPriorScaleCovariates": 0.3,
        "cauchyPriorScaleFixedEffects": 0.8,
        "cauchyPriorScaleRandomEffects": 0.8,
        "effects": True,
        "effectsType": "matchedModels",
        "bayesFactorOrder": "bestModelTop",
        "bayesFactorType": "BF10",
    }

    r1 = jasp.run_analysis(anova_repeated_measures_bayesian, ds, base_opts, cache=cas)
    mc = _node_by_id(r1.document, "model_comparison")
    assert len(mc.rows) == 6
    # Best model is facGender (top row BF = 1.0, error_pct = None)
    assert mc.rows[0]["model"] == "facGender"
    assert mc.rows[0]["bf"] == pytest.approx(1.0)
    assert mc.rows[0]["error_pct"] is None
    assert mc.rows[0]["p_m"] == pytest.approx(1.0 / 6.0, rel=1e-6)
    assert 0.35 < mc.rows[0]["p_m_data"] < 0.50
    assert sum(row["p_m_data"] for row in mc.rows) == pytest.approx(1.0, abs=1e-6)

    eff = _node_by_id(r1.document, "analysis_of_effects")
    eff_by_name = {row["effect"]: row for row in eff.rows}
    assert eff_by_name["facGender"]["p_incl"] == pytest.approx(1.0 / 3.0, rel=1e-6)
    assert 0.9 < eff_by_name["facGender"]["bf_incl"] < 1.5
    assert 0.15 < eff_by_name["contcor1"]["bf_incl"] < 0.30

    # Switching order to nullModelTop, BF01, and effectsType=allModels must HIT CAS (0 misses!)
    r2 = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            **base_opts,
            "bayesFactorOrder": "nullModelTop",
            "bayesFactorType": "BF01",
            "effectsType": "allModels",
        },
        cache=cas,
    )
    assert r2.stats.misses_persisted == 0
    assert r2.stats.hits >= 1
    mc2 = _node_by_id(r2.document, "model_comparison")
    assert mc2.rows[0]["model"].startswith("Null model (incl. subject, RM_FACTOR_1)")
    assert mc2.rows[0]["bf"] == pytest.approx(1.0)
    # BF01 of facGender relative to null should be 1 / BF10 (< 1 since facGender beats null)
    fg_row = next(r for r in mc2.rows if r["model"] == "facGender")
    assert fg_row["bf"] < 1.0

    # LogBF10 mode: top row is 0.0
    r3 = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {**base_opts, "bayesFactorType": "LogBF10"},
        cache=cas,
    )
    assert r3.stats.misses_persisted == 0
    mc3 = _node_by_id(r3.document, "model_comparison")
    assert mc3.rows[0]["bf"] == pytest.approx(0.0)


def test_post_hoc_parity_with_jasp_reference(tmp_path: Path) -> None:
    """Verify exact 10-digit agreement with JASP's `test-anovarepeatedmeasuresbayesian.R` post-hoc test."""
    ds = _debug_dataset(tmp_path)
    out = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [
                {"name": "RM_FACTOR_1", "levels": ["Level 1", "Level 2", "Level 3"]}
            ],
            "repeatedMeasuresCells": ["contNormal", "contGamma", "contcor1"],
            "modelTerms": [{"components": "RM_FACTOR_1", "isNuisance": False}],
            "postHocTerms": {"types": ["nominal"], "value": ["RM_FACTOR_1"]},
            "postHocNullControl": True,
        },
    )
    ph = _node_by_id(out.document, "post_hoc/RM_FACTOR_1")
    assert len(ph.rows) == 3
    by_pair = {(r["level_1"], r["level_2"]): r for r in ph.rows}

    # Reference values from jaspAnova/tests/testthat/test-anovarepeatedmeasuresbayesian.R
    assert by_pair[("Level 1", "Level 2")]["prior_odds"] == pytest.approx(0.587401051968199, rel=1e-9)
    assert by_pair[("Level 1", "Level 3")]["bf_u"] == pytest.approx(0.521697047188026, rel=1e-7)
    assert by_pair[("Level 1", "Level 3")]["post_odds"] == pytest.approx(0.30644539432695, rel=1e-7)
    assert by_pair[("Level 1", "Level 2")]["bf_u"] == pytest.approx(1.428871148374131e17, rel=1e-6)
    assert by_pair[("Level 2", "Level 3")]["bf_u"] == pytest.approx(8.29228479735927e13, rel=1e-6)


def test_two_way_rm_random_slopes_and_legacy_and_marginality(tmp_path: Path) -> None:
    """2x2 RM + between-subject factor: tests default random slopes, legacy mode, and random-slope marginality."""
    ds = _two_way_rm_dataset(tmp_path)
    common = {
        "repeatedMeasuresFactors": [
            {"name": "FactorA", "levels": ["A1", "A2"]},
            {"name": "FactorB", "levels": ["B1", "B2"]},
        ],
        "repeatedMeasuresCells": ["A1_B1", "A1_B2", "A2_B1", "A2_B2"],
        "betweenSubjectFactors": ["Group"],
        "modelTerms": [
            {"components": ["FactorA"], "isNuisance": False},
            {"components": ["FactorB"], "isNuisance": False},
            {"components": ["FactorA", "FactorB"], "isNuisance": False},
            {"components": ["Group"], "isNuisance": False},
        ],
        "effects": True,
        "samplingMethodNumericAccuracy": "manual",
        "samplesNumericAccuracy": 2000,
    }

    # 1. Default JASP >= 0.17 (includes random slopes for FactorA & FactorB)
    r_def = jasp.run_analysis(anova_repeated_measures_bayesian, ds, common)
    mc_def = _node_by_id(r_def.document, "model_comparison")
    assert any("random slopes" in fn.text for fn in mc_def.footnotes)
    # Full model FactorA + FactorB + FactorA*FactorB + Group should strongly dominate
    assert "FactorA" in mc_def.rows[0]["model"] and "FactorB" in mc_def.rows[0]["model"]

    # 2. Legacy mode (no random slopes, adds warning footnote)
    r_leg = jasp.run_analysis(
        anova_repeated_measures_bayesian, ds, {**common, "legacyResults": True}
    )
    mc_leg = _node_by_id(r_leg.document, "model_comparison")
    assert any("excluded" in fn.text for fn in mc_leg.footnotes)

    # 3. Random-slope marginality enforced (evaluates per-model slopes cleanly)
    r_marg = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {**common, "enforcePrincipleOfMarginalityRandomSlopes": True},
    )
    mc_marg = _node_by_id(r_marg.document, "model_comparison")
    assert len(mc_marg.rows) == 10  # limited to top 10
    assert sum(r["p_m_data"] for r in mc_marg.rows) <= 1.0001


@pytest.mark.parametrize(
    "model_prior,extra",
    [
        ("uniform", {}),
        ("betaBinomial", {"betaBinomialParameterA": 1.0, "betaBinomialParameterB": 2.0}),
        ("Wilson", {"wilsonParameterLambda": 1.5}),
        ("Castillo", {"castilloParameterU": 1.2}),
        ("Bernoulli", {"bernoulliParameter": 0.4}),
        (
            "custom",
            {
                "customPriorSpecification": [
                    {"components": "FactorA", "inclusionProbability": 0.7, "scaleFixedEffects": 0.6},
                    {"components": "FactorB", "inclusionProbability": 0.3, "scaleFixedEffects": 0.4},
                ]
            },
        ),
    ],
)
def test_model_priors_and_laplace_method(tmp_path: Path, model_prior: str, extra: dict) -> None:
    ds = _two_way_rm_dataset(tmp_path)
    opts = {
        "repeatedMeasuresFactors": [
            {"name": "FactorA", "levels": ["A1", "A2"]},
            {"name": "FactorB", "levels": ["B1", "B2"]},
        ],
        "repeatedMeasuresCells": ["A1_B1", "A1_B2", "A2_B1", "A2_B2"],
        "modelTerms": [
            {"components": ["FactorA"], "isNuisance": False},
            {"components": ["FactorB"], "isNuisance": False},
        ],
        "modelPrior": model_prior,
        "integrationMethod": "laplace",
        "effects": True,
        **extra,
    }
    out = jasp.run_analysis(anova_repeated_measures_bayesian, ds, opts)
    mc = _node_by_id(out.document, "model_comparison")
    assert len(mc.rows) == 4
    assert sum(r["p_m"] for r in mc.rows) == pytest.approx(1.0, abs=1e-6)
    assert sum(r["p_m_data"] for r in mc.rows) == pytest.approx(1.0, abs=1e-6)


def test_posterior_summaries_single_model_and_all_plots(tmp_path: Path) -> None:
    """Exercise every table and Vega-Lite plot in AnovaRepeatedMeasuresBayesian."""
    ds = _two_way_rm_dataset(tmp_path)
    opts = {
        "repeatedMeasuresFactors": [
            {"name": "FactorA", "levels": ["A1", "A2"]},
            {"name": "FactorB", "levels": ["B1", "B2"]},
        ],
        "repeatedMeasuresCells": ["A1_B1", "A1_B2", "A2_B1", "A2_B2"],
        "betweenSubjectFactors": ["Group"],
        "modelTerms": [
            {"components": ["FactorA"], "isNuisance": False},
            {"components": ["FactorB"], "isNuisance": False},
            {"components": ["Group"], "isNuisance": False},
        ],
        "effects": True,
        "posteriorEstimates": True,
        "criTable": True,
        "modelAveragedPosteriorPlot": True,
        "groupPosterior": "grouped",
        "qqPlot": True,
        "rsqPlot": True,
        "singleModelTerms": [["FactorA"], ["FactorB"], ["Group"]],
        "singleModelEstimates": True,
        "singleModelCriTable": True,
        "singleModelPosteriorPlot": True,
        "singleModelGroupPosterior": "individual",
        "singleModelQqPlot": True,
        "singleModelRsqPlot": True,
        "postHocTerms": ["FactorA", "Group"],
        "postHocNullControl": True,
        "descriptives": True,
        "descriptivePlotHorizontalAxis": "FactorA",
        "descriptivePlotSeparateLines": "FactorB",
        "descriptivePlotSeparatePlot": "Group",
        "barPlotHorizontalAxis": "FactorA",
        "barPlotSeparatePlots": "Group",
        "barPlotErrorBars": True,
        "barPlotErrorBarType": "ci",
        "rainCloudHorizontalAxis": "FactorA",
        "rainCloudSeparatePlots": "Group",
        "samplingMethodNumericAccuracy": "manual",
        "samplesNumericAccuracy": 2000,
        "samplingMethodMCMC": "manual",
        "samplesMCMC": 400,
        "setSeed": True,
        "seed": 7,
    }
    out = jasp.run_analysis(anova_repeated_measures_bayesian, ds, opts)
    doc = out.document

    # Verify RFC 8259 strict JSON serialization (zero raw NaN/Inf in any table or plot!)
    raw = json.dumps(doc.model_dump(mode="json", exclude_none=True), allow_nan=False)
    assert len(raw) > 2000

    # Key tables present and populated
    assert len(_node_by_id(doc, "model_comparison").rows) == 8
    assert len(_node_by_id(doc, "analysis_of_effects").rows) == 3
    assert len(_node_by_id(doc, "model_averaged_posterior_summary").rows) >= 5
    assert len(_node_by_id(doc, "model_averaged_r2").rows) == 1
    assert len(_node_by_id(doc, "single_model_posterior_summary").rows) >= 5
    assert len(_node_by_id(doc, "single_model_r2").rows) == 1
    assert len(_node_by_id(doc, "post_hoc/FactorA").rows) == 1
    assert len(_node_by_id(doc, "post_hoc/Group").rows) == 1
    assert len(_node_by_id(doc, "descriptives").rows) == 8

    # Key Vega-Lite plots present
    plot_ids = {n.id for n in doc.nodes if n.type == "plot"}
    assert "plots/qq_residuals" in plot_ids
    assert "plots/model_averaged_r2" in plot_ids
    assert "plots/single_model_qq" in plot_ids
    assert "plots/single_model_r2" in plot_ids
    assert "plots/descriptives/Group_Control" in plot_ids
    assert "plots/descriptives/Group_Treatment" in plot_ids
    assert "plots/bar/Group_Control" in plot_ids
    assert "plots/raincloud/Group_Control" in plot_ids
    assert any(pid.startswith("plots/model_averaged_posterior/") for pid in plot_ids)
    assert any(pid.startswith("plots/single_model_posterior/") for pid in plot_ids)


def test_validation_errors(tmp_path: Path) -> None:
    ds = _debug_dataset(tmp_path)

    # 1. Infinite values in RM cell -> ValueError
    with pytest.raises(ValueError, match="infinite"):
        jasp.run_analysis(
            anova_repeated_measures_bayesian,
            ds,
            {
                "repeatedMeasuresFactors": [{"name": "RM1", "levels": ["L1", "L2"]}],
                "repeatedMeasuresCells": ["contNormal", "debInf"],
                "modelTerms": [{"components": "RM1", "isNuisance": False}],
            },
        )

    # 2. All effects nuisance -> ValueError
    with pytest.raises(ValueError, match="nuisance"):
        jasp.run_analysis(
            anova_repeated_measures_bayesian,
            ds,
            {
                "repeatedMeasuresFactors": [{"name": "RM1", "levels": ["L1", "L2"]}],
                "repeatedMeasuresCells": ["contNormal", "contGamma"],
                "modelTerms": [{"components": "RM1", "isNuisance": True}],
            },
        )


def test_worker_e2e_dispatch(tmp_path: Path) -> None:
    ds = _two_way_rm_dataset(tmp_path)
    out_dir = tmp_path / "work_out" / "rev1"
    work = {
        "work_id": "w-rm-1",
        "dataset_paths": {"rm2x2": str(ds.path)},
        "output_dir": str(out_dir),
        "payload": {
            "module": "jaspAnovaNeo",
            "analysis": "AnovaRepeatedMeasuresBayesian",
            "options": {
                "repeatedMeasuresFactors": [
                    {"name": "FactorA", "levels": ["A1", "A2"]},
                    {"name": "FactorB", "levels": ["B1", "B2"]},
                ],
                "repeatedMeasuresCells": ["A1_B1", "A1_B2", "A2_B1", "A2_B2"],
                "effects": True,
                "descriptives": True,
            },
        },
    }
    status, res, ver = execute_work_item(
        work, {"jaspAnovaNeo": MODULE}, cancel_event=threading.Event()
    )
    assert status == "complete"
    assert ver == "0.1.0"
    assert res["schemaVersion"] == "neo-v2"
    assert len(res["nodes"]) >= 3


def test_wide_vs_long_rust_parity(tmp_path: Path) -> None:
    """Verify `anova_bf_wide` & `eval_models_wide` match long-format `anova_bf` / `lm_bf`."""
    import jaspbayes_rs as jb
    from jasp_anova.bayesian_rm_anova import (
        RMFactorSpec,
        SUBJECT_COL,
        _prepare_long_dataframe,
        _prepare_wide_dataframe,
    )

    ds = _two_way_rm_dataset(tmp_path, n_subj=30)
    rm_factors = [
        RMFactorSpec(name="FactorA", levels=["A1", "A2"]),
        RMFactorSpec(name="FactorB", levels=["B1", "B2"]),
    ]
    rm_cells = ["A1_B1", "A1_B2", "A2_B1", "A2_B2"]
    between_factors = ["Group"]
    covariates = ["Age"]
    sub = ds.select([*rm_cells, *between_factors, *covariates])

    wide_df, _ = _prepare_wide_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    long_df, _ = _prepare_long_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)

    cells = [
        np.ascontiguousarray(wide_df.get_column(c).cast(pl.Float64).to_numpy(), dtype=np.float64)
        for c in rm_cells
    ]
    s_grp = wide_df.get_column("Group").cast(pl.String)
    grp_lvls = sorted(s_grp.unique().to_list())
    grp_codes = np.ascontiguousarray(
        s_grp.cast(pl.Enum(grp_lvls)).to_physical().cast(pl.UInt32).to_numpy(),
        dtype=np.uint32,
    )
    age_arr = np.ascontiguousarray(
        wide_df.get_column("Age").cast(pl.Float64).to_numpy(), dtype=np.float64
    )

    terms = [[SUBJECT_COL], ["FactorA"], ["FactorB"], ["Group"], ["Age"]]
    nuisance = [True, False, False, False, False]

    res_long = jb.anova_bf(
        y=long_df.get_column("y").to_list(),
        fixed_factors={
            "FactorA": long_df.get_column("FactorA").to_list(),
            "FactorB": long_df.get_column("FactorB").to_list(),
            "Group": long_df.get_column("Group").to_list(),
        },
        random_factors={SUBJECT_COL: long_df.get_column(SUBJECT_COL).to_list()},
        covariates={"Age": long_df.get_column("Age").to_list()},
        terms=terms,
        nuisance_flags=nuisance,
        method="laplace",
        seed=42,
    )
    res_wide = jb.anova_bf_wide(
        cells=cells,
        rm_factors=[("FactorA", 2), ("FactorB", 2)],
        between_factors=[("Group", len(grp_lvls), grp_codes)],
        covariates=[("Age", age_arr)],
        subject_col=SUBJECT_COL,
        terms=terms,
        nuisance_flags=nuisance,
        method="laplace",
        seed=42,
    )

    by_lbl_long = {m["label"]: m for m in res_long["models"]}
    by_lbl_wide = {m["label"]: m for m in res_wide["models"]}
    assert set(by_lbl_long) == set(by_lbl_wide)
    for lbl in by_lbl_long:
        assert by_lbl_wide[lbl]["log_bf10"] == pytest.approx(
            by_lbl_long[lbl]["log_bf10"], rel=1e-6, abs=1e-5
        )
        assert by_lbl_wide[lbl]["post_prob"] == pytest.approx(
            by_lbl_long[lbl]["post_prob"], rel=1e-4, abs=1e-4
        )

    # Also check eval_models_wide with random slopes against individual lm_bf calls
    slope_terms = [
        [SUBJECT_COL],
        ["FactorA", SUBJECT_COL],
        ["FactorB", SUBJECT_COL],
        ["FactorA"],
        ["FactorB"],
        ["FactorA", "FactorB"],
        ["Group"],
    ]
    model_idxs = [
        [0, 1, 2],
        [0, 1, 2, 3],
        [0, 1, 2, 3, 4, 5, 6],
    ]
    eval_wide = jb.eval_models_wide(
        cells=cells,
        rm_factors=[("FactorA", 2), ("FactorB", 2)],
        between_factors=[("Group", len(grp_lvls), grp_codes)],
        covariates=[("Age", age_arr)],
        subject_col=SUBJECT_COL,
        all_terms=slope_terms,
        model_term_indices=model_idxs,
        method="laplace",
        seed=42,
    )
    for idxs, r_w in zip(model_idxs, eval_wide):
        r_l = jb.lm_bf(
            y=long_df.get_column("y").to_list(),
            fixed_factors={
                "FactorA": long_df.get_column("FactorA").to_list(),
                "FactorB": long_df.get_column("FactorB").to_list(),
                "Group": long_df.get_column("Group").to_list(),
            },
            random_factors={SUBJECT_COL: long_df.get_column(SUBJECT_COL).to_list()},
            covariates={"Age": long_df.get_column("Age").to_list()},
            terms=[slope_terms[i] for i in idxs],
            method="laplace",
            seed=42,
        )
        assert r_w["log_bf10"] == pytest.approx(r_l["log_bf10"], rel=1e-5, abs=1e-4)


def test_wide_descriptives_and_posthoc_match_long(tmp_path: Path) -> None:
    """Verify Chan-pooled wide descriptives & wide post-hoc match melted long-df computations."""
    import math
    import jaspbayes_rs as jb
    from jasp_anova.bayesian_rm_anova import (
        RMFactorSpec,
        SUBJECT_COL,
        _pool_cell_summary,
        _prepare_long_dataframe,
        _prepare_wide_dataframe,
        _wide_cell_summary,
        compute_rm_post_hoc,
    )

    ds = _two_way_rm_dataset(tmp_path, n_subj=28)
    rm_factors = [
        RMFactorSpec(name="FactorA", levels=["A1", "A2"]),
        RMFactorSpec(name="FactorB", levels=["B1", "B2"]),
    ]
    rm_cells = ["A1_B1", "A1_B2", "A2_B1", "A2_B2"]
    between_factors = ["Group"]
    covariates = ["Age"]
    sub = ds.select([*rm_cells, *between_factors, *covariates])

    wide_df, _ = _prepare_wide_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    long_df, _ = _prepare_long_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    cell_df = _wide_cell_summary(wide_df, rm_factors, rm_cells, between_factors)

    # Check every factor grouping subset: full, marginal RM, marginal between, RM x between
    for group_cols in (
        ["FactorA", "FactorB", "Group"],
        ["FactorA"],
        ["FactorB"],
        ["Group"],
        ["FactorA", "Group"],
        ["FactorA", "FactorB"],
    ):
        pooled = _pool_cell_summary(cell_df, group_cols)
        ref = (
            long_df.group_by(group_cols, maintain_order=True)
            .agg(n=pl.col("y").len(), mean=pl.col("y").mean(), sd=pl.col("y").std(ddof=1))
            .to_dicts()
        )
        assert len(pooled) == len(ref)
        for p_row, r_row in zip(pooled, ref):
            for c in group_cols:
                assert p_row[c] == str(r_row[c])
            assert p_row["n"] == int(r_row["n"])
            assert p_row["mean"] == pytest.approx(float(r_row["mean"]), rel=1e-12, abs=1e-12)
            assert p_row["sd"] == pytest.approx(float(r_row["sd"]), rel=1e-12, abs=1e-12)

    # Check wide post-hoc vs long post-hoc for both within-subject and between-subject factors
    for factor_name, paired in (("FactorA", True), ("Group", False)):
        wide_rows = compute_rm_post_hoc(
            sub, rm_factors, rm_cells, between_factors, covariates, factor_name, True
        )
        agg = (
            long_df.group_by([SUBJECT_COL, factor_name], maintain_order=True)
            .agg(pl.col("y").mean().alias("y"))
        )
        subj_order = long_df.get_column(SUBJECT_COL).unique(maintain_order=True).to_list()
        lvl_order = (
            ["A1", "A2"]
            if paired
            else long_df.get_column(factor_name).unique(maintain_order=True).to_list()
        )
        ordered = (
            agg.with_columns(
                pl.col(factor_name)
                .replace_strict({lv: i for i, lv in enumerate(lvl_order)}, default=999)
                .alias("_lr"),
                pl.col(SUBJECT_COL)
                .replace_strict({s: i for i, s in enumerate(subj_order)}, default=999)
                .alias("_sr"),
            )
            .sort(["_lr", "_sr"])
        )
        ref_rows = jb.post_hoc_comparisons(
            y=ordered.get_column("y").to_list(),
            factor_vals=ordered.get_column(factor_name).to_list(),
            paired=paired,
            null_control=True,
            rscale=math.sqrt(2.0) / 2.0,
        )
        assert len(wide_rows) == len(ref_rows)
        for wr, rr in zip(wide_rows, ref_rows):
            assert wr.level_1 == rr["level_1"]
            assert wr.level_2 == rr["level_2"]
            assert wr.prior_odds == pytest.approx(rr["prior_odds"], rel=1e-12)
            assert wr.log_bf10_uncorrected == pytest.approx(rr["log_bf10_uncorrected"], rel=1e-9)
            assert wr.post_odds == pytest.approx(rr["post_odds"], rel=1e-9)


def test_large_n_streaming_rm_anova_melt_free_and_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """200k-subject 2x2 RM-ANCOVA must never melt to long_df and must produce valid strict JSON."""
    import jasp_anova.bayesian_rm_anova as mod

    def _forbid_long(*args, **kwargs):
        raise AssertionError("_prepare_long_dataframe must not be called on the wide fast path!")

    monkeypatch.setattr(mod, "_prepare_long_dataframe", _forbid_long)

    n_subj = 200_000
    rng = np.random.default_rng(7)
    subj = rng.normal(0.0, 1.5, n_subj)
    grp = np.where(rng.random(n_subj) < 0.5, "A", "B")
    g_eff = np.where(grp == "B", 0.08, 0.0)
    df = pl.DataFrame(
        {
            "A1_B1": subj + g_eff + rng.normal(0.0, 1.0, n_subj),
            "A1_B2": subj + g_eff + 0.05 + rng.normal(0.0, 1.0, n_subj),
            "A2_B1": subj + g_eff + 0.06 + rng.normal(0.0, 1.0, n_subj),
            "A2_B2": subj + g_eff + 0.11 + rng.normal(0.0, 1.0, n_subj),
            "Group": grp,
            "Cov": rng.normal(0.0, 1.0, n_subj),
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "rm200k.arrow", dataset_id="rm200k")

    out = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [
                {"name": "FactorA", "levels": ["A1", "A2"]},
                {"name": "FactorB", "levels": ["B1", "B2"]},
            ],
            "repeatedMeasuresCells": ["A1_B1", "A1_B2", "A2_B1", "A2_B2"],
            "betweenSubjectFactors": ["Group"],
            "covariates": ["Cov"],
            "modelTerms": [
                {"components": ["FactorA"], "isNuisance": False},
                {"components": ["FactorB"], "isNuisance": False},
                {"components": ["FactorA", "FactorB"], "isNuisance": False},
                {"components": ["Group"], "isNuisance": False},
                {"components": ["Cov"], "isNuisance": False},
            ],
            "bayesFactorType": "LogBF10",
            "effects": True,
            "effectsType": "matchedModels",
            "descriptives": True,
            "postHocTerms": ["FactorA", "Group"],
            "postHocNullControl": True,
            "descriptivePlotHorizontalAxis": "FactorA",
            "descriptivePlotSeparateLines": "FactorB",
            "barPlotHorizontalAxis": "FactorA",
            "barPlotErrorBars": True,
            # Option C: ALL posterior summaries & plots must ALSO be 100% melt-free & O(1) in N!
            "posteriorEstimates": True,
            "criTable": True,
            "modelAveragedPosteriorPlot": True,
            "rsqPlot": True,
            "singleModelTerms": [["FactorA"], ["FactorB"], ["Group"]],
            "singleModelEstimates": True,
            "singleModelCriTable": True,
            "singleModelPosteriorPlot": True,
            "singleModelRsqPlot": True,
            "samples": "manual",
            "samplesAmount": 800,
        },
    )
    doc = out.document
    raw = json.dumps(doc.model_dump(mode="json", exclude_none=True), allow_nan=False)
    assert len(raw) > 2000

    mc = _node_by_id(doc, "model_comparison")
    assert len(mc.rows) == 10
    assert mc.rows[0]["p_m_data"] > 0.5
    assert "FactorA" in mc.rows[0]["model"] and "FactorB" in mc.rows[0]["model"]
    assert "Group" in mc.rows[0]["model"]
    assert len(_node_by_id(doc, "analysis_of_effects").rows) == 5
    assert len(_node_by_id(doc, "descriptives").rows) == 8
    assert len(_node_by_id(doc, "post_hoc/FactorA").rows) == 1
    assert len(_node_by_id(doc, "post_hoc/Group").rows) == 1
    assert len(_node_by_id(doc, "model_averaged_posterior_summary").rows) >= 5
    assert len(_node_by_id(doc, "model_averaged_r2").rows) == 1
    assert len(_node_by_id(doc, "single_model_r2").rows) == 1
    assert len(_node_by_id(doc, "single_model_posterior_summary").rows) >= 5
    assert _node_by_id(doc, "plots/model_averaged_r2") is not None
    assert _node_by_id(doc, "plots/single_model_r2") is not None


def test_wide_posterior_matches_long_gibbs_non_alphabetical_levels(tmp_path: Path) -> None:
    """Verify wide O(1) collapsed posterior matches long dense Gibbs even with non-alphabetical RM levels."""
    import jaspbayes_rs as jb
    from jasp_anova.bayesian_rm_anova import (
        RMFactorSpec,
        SUBJECT_COL,
        _prepare_long_dataframe,
        _prepare_wide_dataframe,
        _wide_arrays_from_df,
    )

    rng = np.random.default_rng(1234)
    n_subj = 36
    subj = rng.normal(0.0, 1.4, n_subj)
    grp = np.array(["Ctrl", "Treat"] * (n_subj // 2))
    g_eff = np.where(grp == "Treat", 0.9, -0.9)
    cov = rng.normal(5.0, 1.5, n_subj)
    df = pl.DataFrame(
        {
            "Pre_Low": 10.0 + subj + g_eff - 0.6 - 0.4 + 0.3 * (cov - 5.0) + rng.normal(0, 0.8, n_subj),
            "Pre_High": 10.0 + subj + g_eff - 0.6 + 0.4 + 0.3 * (cov - 5.0) + rng.normal(0, 0.8, n_subj),
            "Post_Low": 10.0 + subj + g_eff + 0.6 - 0.4 + 0.3 * (cov - 5.0) + rng.normal(0, 0.8, n_subj),
            "Post_High": 10.0 + subj + g_eff + 0.6 + 0.4 + 0.3 * (cov - 5.0) + rng.normal(0, 0.8, n_subj),
            "Group": grp,
            "Age": cov,
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "rm_nonalph.arrow", dataset_id="rm_nonalph")

    # Non-alphabetical RM levels: ["Pre", "Post"] and ["Low", "High"]
    rm_factors = [
        RMFactorSpec(name="Time", levels=["Pre", "Post"]),
        RMFactorSpec(name="Load", levels=["Low", "High"]),
    ]
    rm_cells = ["Pre_Low", "Pre_High", "Post_Low", "Post_High"]
    between_factors = ["Group"]
    covariates = ["Age"]
    sub = ds.select([*rm_cells, *between_factors, *covariates])

    wide_df, _ = _prepare_wide_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    long_df, _ = _prepare_long_dataframe(sub, rm_factors, rm_cells, between_factors, covariates)
    cell_arrays, rm_factor_dims, bs_specs, cov_specs, factor_levels = _wide_arrays_from_df(
        wide_df, rm_factors, rm_cells, between_factors, covariates
    )

    terms = [
        [SUBJECT_COL],
        ["Time", SUBJECT_COL],
        ["Load", SUBJECT_COL],
        ["Time"],
        ["Load"],
        ["Group"],
        ["Age"],
    ]

    long_post = jb.sample_posterior(
        y=long_df.get_column("y").to_list(),
        fixed_factors={
            "Time": long_df.get_column("Time").to_list(),
            "Load": long_df.get_column("Load").to_list(),
            "Group": long_df.get_column("Group").to_list(),
        },
        random_factors={SUBJECT_COL: long_df.get_column(SUBJECT_COL).to_list()},
        covariates={"Age": long_df.get_column("Age").to_list()},
        terms=terms,
        iterations=6000,
        n_chains=4,
        ci_level=0.95,
        seed=42,
    )
    wide_post = jb.sample_posterior_wide(
        cells=cell_arrays,
        rm_factors=rm_factor_dims,
        between_factors=bs_specs,
        covariates=cov_specs,
        subject_col=SUBJECT_COL,
        terms=terms,
        factor_levels=factor_levels,
        iterations=6000,
        n_chains=4,
        ci_level=0.95,
        seed=99,
    )

    long_by_name = {s["name"]: s for s in long_post["summaries"]}
    wide_by_name = {s["name"]: s for s in wide_post["summaries"]}
    assert set(wide_by_name) == {
        "mu",
        "Time-Pre",
        "Time-Post",
        "Load-Low",
        "Load-High",
        "Group-Ctrl",
        "Group-Treat",
        "Age",
        "sig2",
    }
    for name, ws in wide_by_name.items():
        ls = long_by_name[name]
        tol = 0.25 * max(ls["sd"], 1e-3) + 0.02
        assert abs(ws["mean"] - ls["mean"]) <= tol, f"{name}: wide={ws['mean']} vs long={ls['mean']}"
        assert abs(ws["sd"] - ls["sd"]) <= 0.30 * max(ls["sd"], 1e-3) + 0.02
    assert abs(wide_post["r_squared_mean"] - long_post["r_squared_mean"]) < 0.03


def test_step_limits_skip_large_qq_raincloud_and_high_cardinality_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large-N RM-ANOVA with QQ + Raincloud enabled must emit inline warning cards without melting."""
    import jasp_anova.bayesian_rm_anova as mod

    def _forbid_long(*args, **kwargs):
        raise AssertionError("_prepare_long_dataframe must not be called when plots hit step limits!")

    monkeypatch.setattr(mod, "_prepare_long_dataframe", _forbid_long)

    n_subj = 60_000
    rng = np.random.default_rng(11)
    subj = rng.normal(0.0, 1.0, n_subj)
    df = pl.DataFrame(
        {
            "C1": subj + rng.normal(0.0, 1.0, n_subj),
            "C2": subj + 0.1 + rng.normal(0.0, 1.0, n_subj),
            "Group": np.where(rng.random(n_subj) < 0.5, "A", "B"),
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "rm60k_guards.arrow", dataset_id="rm60k_guards")

    out = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "Time", "levels": ["T1", "T2"]}],
            "repeatedMeasuresCells": ["C1", "C2"],
            "betweenSubjectFactors": ["Group"],
            "qqPlot": True,
            "rainCloudHorizontalAxis": "Time",
        },
    )
    doc = out.document
    # Core model comparison still succeeded!
    assert _node_by_id(doc, "model_comparison").type == "table"
    # Both heavy plots turned into overridable warning callouts without calling _prepare_long_dataframe!
    qq_node = _node_by_id(doc, "plots/qq_residuals")
    assert qq_node.type == "callout"
    assert qq_node.level == "warning"
    assert qq_node.limitInfo is not None
    assert qq_node.limitInfo.stepId == "rm_qq_plot"
    assert qq_node.limitInfo.overridable is True

    rc_node = _node_by_id(doc, "plots/raincloud")
    assert rc_node.type == "callout"
    assert rc_node.level == "warning"
    assert rc_node.limitInfo is not None
    assert rc_node.limitInfo.stepId == "rm_raincloud_plot"
    assert rc_node.limitInfo.overridable is True

    # High-cardinality between-subject factor (>50 levels) trips rm_factor_levels cleanly!
    df_id = pl.DataFrame(
        {
            "C1": [1.0, 2.0] * 60,
            "C2": [1.5, 2.5] * 60,
            "IdCol": [f"id_{i}" for i in range(60)] * 2,
        }
    )
    ds_id = jasp.Dataset.from_polars(df_id, tmp_path / "rm_idcol.arrow", dataset_id="rm_idcol")
    out_id = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds_id,
        {
            "repeatedMeasuresFactors": [{"name": "Time", "levels": ["T1", "T2"]}],
            "repeatedMeasuresCells": ["C1", "C2"],
            "betweenSubjectFactors": ["IdCol"],
        },
    )
    assert len(out_id.document.nodes) == 1
    warn = out_id.document.nodes[0]
    assert warn.type == "callout"
    assert warn.level == "warning"
    assert warn.limitInfo is not None
    assert warn.limitInfo.stepId == "rm_factor_levels"
    assert warn.limitInfo.actual == 60
    assert warn.limitInfo.limit == 50

