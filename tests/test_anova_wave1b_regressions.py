"""Targeted Wave 1B regression tests for `jasp-anova` (P0/P1/P2 fixes)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_anova.anova_ancova import ancova, anova
from jasp_anova.bayesian_anova import anova_bayesian
from jasp_anova.bayesian_rm_anova import anova_repeated_measures_bayesian
from jasp_anova.rm_anova import anova_repeated_measures


def _node(doc: jasp.Document, nid: str):
    return next(n for n in doc.nodes if n.id == nid)


def _by_title(doc: jasp.Document, title: str):
    return next(n for n in doc.nodes if n.title == title)


def _make_enum_factorial_df() -> pl.DataFrame:
    rng = np.random.default_rng(2026)
    dose_lvls = ["Placebo", "Low", "High"]
    sex_lvls = ["Male", "Female"]
    arm_lvls = ["Zebra", "Alpha"]
    dose_col: list[str] = []
    sex_col: list[str] = []
    arm_col: list[str] = []
    y_col: list[float] = []
    cov_col: list[float] = []
    means = {"Placebo": 10.0, "Low": 14.0, "High": 18.0}
    for d in dose_lvls:
        for s in sex_lvls:
            for i in range(12):
                a = arm_lvls[i % 2]
                c = float(rng.normal(0.0, 1.0))
                val = means[d] + (2.0 if s == "Female" else 0.0) + (5.0 if a == "Alpha" else 0.0) + 1.2 * c + float(rng.normal(0.0, 1.0))
                dose_col.append(d)
                sex_col.append(s)
                arm_col.append(a)
                cov_col.append(c)
                y_col.append(val)
    return pl.DataFrame(
        {
            "y": y_col,
            "cov": cov_col,
            "dose": pl.Series("dose", dose_col, dtype=pl.Enum(dose_lvls)),
            "sex": pl.Series("sex", sex_col, dtype=pl.Enum(sex_lvls)),
            "arm": pl.Series("arm", arm_col, dtype=pl.Enum(arm_lvls)),
        }
    )


def test_anova_p0_1_preserves_enum_level_order_classical_and_bayesian(tmp_path: Path) -> None:
    """Anova-Py-P0-1: Arrow `pl.Enum` order is preserved in contrasts, post-hocs, descriptives, KW/Dunn, and Rust Bayesian calls."""
    df = _make_enum_factorial_df()
    ds = jasp.Dataset.from_polars(df, tmp_path / "enum_fac.arrow")

    # 1. Classical ANOVA: Helmert contrast on dose=['Placebo','Low','High'], Simple on arm=['Zebra','Alpha']
    res = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "y",
            "fixedFactors": ["dose", "arm"],
            "descriptives": True,
            "contrasts": [
                {"variable": ["dose"], "contrast": "Helmert"},
                {"variable": ["arm"], "contrast": "simple"},
            ],
            "postHocTerms": [["dose"], ["arm"]],
            "postHocTypeStandard": True,
            "kruskalWallisFactors": ["dose"],
            "postHocTypeDunn": True,
            "marginalMeanTerms": [["dose"]],
            "marginalMeanComparedToZero": True,
        },
    )
    jt.assert_valid_document(res.document)

    # Helmert contrast must compare Placebo vs (Low, High) < 0, and Low vs High < 0
    hc = _by_title(res.document, "Helmert Contrast - dose")
    assert [r["comparison"] for r in hc.rows] == ["Placebo - Low, High", "Low - High"]
    assert hc.rows[0]["estimate"] < 0.0
    assert hc.rows[1]["estimate"] < 0.0

    # Simple contrast on arm=['Zebra', 'Alpha'] compares Alpha - Zebra > 0
    sc = _by_title(res.document, "Simple Contrast - arm")
    assert sc.rows[0]["comparison"] == "Alpha - Zebra"
    assert sc.rows[0]["estimate"] > 0.0

    # Post-hoc comparisons follow Enum order (Placebo < Low < High, Zebra < Alpha)
    ph_dose = _by_title(res.document, "Post Hoc Comparisons - dose")
    assert [(r["contrast_a"], r["contrast_b"]) for r in ph_dose.rows] == [
        ("Placebo", "Low"),
        ("Placebo", "High"),
        ("Low", "High"),
    ]
    assert all(r["estimate"] < 0.0 for r in ph_dose.rows)

    ph_arm = _by_title(res.document, "Post Hoc Comparisons - arm")
    assert [(r["contrast_a"], r["contrast_b"]) for r in ph_arm.rows] == [("Zebra", "Alpha")]
    assert ph_arm.rows[0]["estimate"] < 0.0

    # Dunn's post-hoc also follows Enum order
    dunn = _by_title(res.document, "Dunn's Post Hoc Comparisons - dose")
    assert [r["comparison"] for r in dunn.rows] == [
        "Placebo - Low",
        "Placebo - High",
        "Low - High",
    ]

    # Descriptives & Marginal Means preserve Enum order AND P1-1 emits df column!
    mm = _by_title(res.document, "Marginal Means - dose")
    mm_fac_key = mm.columns[0].key
    assert [r[mm_fac_key] for r in mm.rows] == ["Placebo", "Low", "High"]
    col_keys = [c.key for c in mm.columns]
    assert "df" in col_keys
    assert col_keys.index("t_ratio") < col_keys.index("df") < col_keys.index("p")
    assert mm.rows[0]["df"] == pytest.approx(float(df.height - 6), rel=1e-9)

    # 2. ANCOVA Marginal Means also emits df column when marginalMeanComparedToZero=True (Anova-Py-P1-1)
    res_anc = jasp.run_analysis(
        ancova,
        ds,
        {
            "dependent": "y",
            "fixedFactors": ["dose"],
            "covariates": ["cov"],
            "marginalMeanTerms": [["dose"]],
            "marginalMeanComparedToZero": True,
        },
    )
    mm_anc = _by_title(res_anc.document, "Marginal Means - dose")
    anc_keys = [c.key for c in mm_anc.columns]
    assert "df" in anc_keys
    assert anc_keys.index("t_ratio") < anc_keys.index("df") < anc_keys.index("p")
    assert mm_anc.rows[0]["df"] == pytest.approx(float(df.height - 4), rel=1e-9)

    # 3. Bayesian ANOVA passes factor_levels & levels into jaspbayes_rs
    res_b = jasp.run_analysis(
        anova_bayesian,
        ds,
        {
            "dependent": "y",
            "fixedFactors": ["arm"],
            "posteriorEstimates": True,
            "postHocTerms": [["arm"]],
            "descriptives": True,
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 400,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_b.document)
    desc_b = _node(res_b.document, "descriptives")
    desc_b_key = desc_b.columns[0].key
    assert [r[desc_b_key] for r in desc_b.rows] == ["Zebra", "Alpha"]
    post_b = _node(res_b.document, "model_averaged_posterior_summary")
    arm_lvls_post = [r["level"] for r in post_b.rows if r["variable"] == "arm"]
    assert arm_lvls_post == ["Zebra", "Alpha"]
    ph_b = _by_title(res_b.document, "Post Hoc Comparisons \u2014 arm")
    assert [(r["level_1"], r["level_2"]) for r in ph_b.rows] == [("Zebra", "Alpha")]


def test_rm_anova_p0_2_gen_eta_excludes_covariates_and_brm_p0_1_p2_1(tmp_path: Path) -> None:
    """Anova-Py-P0-2 (RM gen_eta excludes covariate SS), Anova-Py-P0-1 & P2-1 (Bayesian RM Enum order, plot title, Null random slopes)."""
    rng = np.random.default_rng(77)
    n_subj = 32
    arms = ["Sham"] * (n_subj // 2) + ["Active"] * (n_subj // 2)
    base = rng.normal(10.0, 2.5, size=n_subj)
    subj_eff = rng.normal(0.0, 2.0, size=n_subj)
    arm_shift = np.array([0.0 if a == "Sham" else 3.0 for a in arms])
    m1 = 10.0 + subj_eff + arm_shift + 0.8 * base + rng.normal(0.0, 1.0, size=n_subj)
    m2 = 12.0 + subj_eff + arm_shift + 0.8 * base + rng.normal(0.0, 1.0, size=n_subj)
    m3 = 14.0 + subj_eff + arm_shift + 0.9 * base + rng.normal(0.0, 1.0, size=n_subj)
    m4 = 16.0 + subj_eff + arm_shift + 0.9 * base + rng.normal(0.0, 1.0, size=n_subj)

    df = pl.DataFrame(
        {
            "m1": m1,
            "m2": m2,
            "m3": m3,
            "m4": m4,
            "baseline": base,
            "arm": pl.Series("arm", arms, dtype=pl.Enum(["Sham", "Active"])),
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "rm_enum.arrow")

    # 1. Classical RM-ANOVA with covariate: gen_eta = ss_eff / (ss_eff + ss_err_within + ss_err_between)
    res_rm = jasp.run_analysis(
        anova_repeated_measures,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "Session", "levels": ["M1", "M2", "M3"]}],
            "repeatedMeasuresCells": ["m1", "m2", "m3"],
            "covariates": ["baseline"],
            "effectSizeEstimates": True,
            "effectSizeGeneralEtaSquared": True,
        },
    )
    jt.assert_valid_document(res_rm.document)
    w_rows = {r["cases"].replace("\u2009", " "): r for r in _node(res_rm.document, "within").rows}
    b_rows = {r["cases"].replace("\u2009", " "): r for r in _node(res_rm.document, "between").rows}
    ss_err_all = w_rows["Residuals"]["sum_sq"] + b_rows["Residuals"]["sum_sq"]
    for term_name in ("Session", "Session ✻ baseline"):
        ss_t = w_rows[term_name]["sum_sq"]
        expected_ges = ss_t / (ss_t + ss_err_all)
        assert w_rows[term_name]["gen_eta"] == pytest.approx(expected_ges, rel=1e-12)

    # 2. Bayesian 1-way RM with between-subject Enum arm=['Sham','Active']: order + Descriptives Plot title
    res_b1 = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "Session", "levels": ["M1", "M2", "M3"]}],
            "repeatedMeasuresCells": ["m1", "m2", "m3"],
            "betweenSubjectFactors": ["arm"],
            "posteriorEstimates": True,
            "postHocTerms": ["arm"],
            "descriptives": True,
            "descriptivePlotHorizontalAxis": "Session",
            "descriptivePlotSeparateLines": "arm",
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 400,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_b1.document)
    # Descriptives Plot title includes '— Dependent' (Anova-Py-P2-1)
    assert _node(res_b1.document, "plots/descriptives").title == "Descriptives Plot — Dependent"
    # Post-hoc arm preserves Enum order ('Sham', 'Active')
    ph_arm = _by_title(res_b1.document, "Post Hoc Comparisons \u2014 arm")
    assert [(r["level_1"], r["level_2"]) for r in ph_arm.rows] == [("Sham", "Active")]
    # Posterior summary arm preserves Enum order
    post_rm = _node(res_b1.document, "model_averaged_posterior_summary")
    assert [r["level"] for r in post_rm.rows if r["variable"] == "arm"] == ["Sham", "Active"]
    # 1-way RM has NO random slopes -> Null row does NOT say 'and random slopes'
    mc1 = _node(res_b1.document, "model_comparison")
    null_lbl_1 = next(r["model"] for r in mc1.rows if r["model"].startswith("Null model"))
    assert "random slopes" not in null_lbl_1

    # 3. Bayesian 2-way RM (2x2) with random slopes: Null row includes 'and random slopes' (Anova-Py-P2-1)
    res_b2 = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [
                {"name": "A", "levels": ["A1", "A2"]},
                {"name": "B", "levels": ["B1", "B2"]},
            ],
            "repeatedMeasuresCells": ["m1", "m2", "m3", "m4"],
            "legacyResults": False,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 500,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_b2.document)
    mc2 = _node(res_b2.document, "model_comparison")
    null_lbl_2 = next(r["model"] for r in mc2.rows if r["model"].startswith("Null model"))
    assert null_lbl_2 == "Null model (incl. subject and random slopes)"


def test_anova_ancova_declarative_column_constraints(tmp_path: Path) -> None:
    """Declarative Var/Vars constraints accept filtered 2-level Enum and reject 1-level factors / constant covariates."""
    enum5 = pl.Enum(["F1", "F2", "F3", "F4", "F5"])
    df = pl.DataFrame(
        {
            "y": [10.0, 11.0, 9.5, 10.5, 14.0, 15.0, 13.5, 14.5],
            "fac_2obs": pl.Series("fac_2obs", ["F4", "F4", "F4", "F4", "F2", "F2", "F2", "F2"], dtype=enum5),
            "fac_1obs": pl.Series("fac_1obs", ["F2"] * 8, dtype=enum5),
            "cov_const": [3.0] * 8,
            "cov_ok": [1.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 4.5],
            "w_const": [1.0] * 8,
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "anova_constraints.arrow")

    # 5-declared-level Enum with 2 observed levels passes ANOVA
    res = jasp.run_analysis(anova, ds, {"dependent": "y", "fixedFactors": ["fac_2obs"]})
    assert res.document.status == "complete"

    # 1 observed level in fixedFactors -> OptionValidationError(option="fixedFactors", code="min_levels")
    with pytest.raises(jasp.OptionValidationError) as exc_fac:
        jasp.run_analysis(anova, ds, {"dependent": "y", "fixedFactors": ["fac_1obs"]})
    assert exc_fac.value.errors[0].option == "fixedFactors"
    assert exc_fac.value.errors[0].code == "min_levels"

    # Constant covariate in ANCOVA -> OptionValidationError(option="covariates", code="min_numeric_levels")
    with pytest.raises(jasp.OptionValidationError) as exc_cov:
        jasp.run_analysis(
            ancova,
            ds,
            {"dependent": "y", "fixedFactors": ["fac_2obs"], "covariates": ["cov_const"]},
        )
    assert exc_cov.value.errors[0].option == "covariates"
    assert exc_cov.value.errors[0].code == "min_numeric_levels"

    # Constant WLS weights in ANCOVA -> OptionValidationError(option="wlsWeights", code="min_numeric_levels")
    with pytest.raises(jasp.OptionValidationError) as exc_wls:
        jasp.run_analysis(
            ancova,
            ds,
            {
                "dependent": "y",
                "fixedFactors": ["fac_2obs"],
                "covariates": ["cov_ok"],
                "wlsWeights": "w_const",
            },
        )
    assert exc_wls.value.errors[0].option == "wlsWeights"
    assert exc_wls.value.errors[0].code == "min_numeric_levels"


def test_bayesian_anova_seeded_joint_rsq_nondegenerate_and_smooth_boundary(tmp_path: Path) -> None:
    """Seeded 2-level Bayesian ANOVA computes true joint Gelman R² (no Classic 0.99 seed-reset needle) with smooth x=0 boundary."""
    rng = np.random.default_rng(605)
    y = np.concatenate([rng.normal(98.5, 11.8, size=24), rng.normal(111.7, 11.8, size=24)])
    df = pl.DataFrame(
        {
            "Response (ms)": y,
            "Arm (\u03b1/\u03b2)": pl.Series(
                "Arm (\u03b1/\u03b2)",
                ["Zebra"] * 24 + ["Alpha"] * 24,
                dtype=pl.Enum(["Zebra", "Alpha"]),
            ),
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "banova_seeded_r2.arrow")
    res = jasp.run_analysis(
        anova_bayesian,
        ds,
        {
            "dependent": "Response (ms)",
            "fixedFactors": ["Arm (\u03b1/\u03b2)"],
            "modelTerms": [{"components": ["Arm (\u03b1/\u03b2)"], "isNuisance": False}],
            "criTable": True,
            "rsqPlot": True,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 1000,
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 400,
            "setSeed": True,
            "seed": 605,
        },
    )
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    r2_row = _node(res.document, "model_averaged_r2").rows[0]
    assert 0.0 < r2_row["ci_lo"] < r2_row["mean"] < r2_row["ci_hi"] < 0.7
    # Classic 0.99 collapsed CrI width to ~0.004 via repeated .setSeedJASP inside loop; true width is ~0.35
    assert (r2_row["ci_hi"] - r2_row["ci_lo"]) > 0.15

    r2_spec = _node(res.document, "plots/model_averaged_r2").spec
    ds_rows = next(
        rows
        for rows in r2_spec.get("datasets", {}).values()
        if isinstance(rows, list) and len(rows) >= 100 and "density" in rows[0]
    )
    peak_d = max(r["density"] for r in ds_rows)
    assert 1.5 < peak_d < 15.0  # smooth posterior density (NOT Classic's ~380 needle)
    if ds_rows[0]["x"] <= 1e-6:
        assert ds_rows[0]["density"] == 0.0
        # Smooth logit-bounded KDE decays gradually near 0 (no reflective vertical cliff)
        assert ds_rows[1]["density"] < 0.25 * peak_d

