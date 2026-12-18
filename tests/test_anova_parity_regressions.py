"""Permanent offline regression tests verifying empirical & theoretical parity with upstream jaspAnova."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_anova import (
    MODULE,
    ancova,
    ancova_bayesian,
    anova,
    anova_bayesian,
    anova_repeated_measures,
    anova_repeated_measures_bayesian,
    manova,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEBUG_CSV = FIXTURES_DIR / "debug.csv"


def _load_ds(tmp_path: Path, name: str) -> jasp.Dataset:
    df = pl.read_csv(FIXTURES_DIR / name, null_values=["NA", "NaN"])
    return jasp.Dataset.from_polars(df, tmp_path / f"{name}.arrow", dataset_id=name.replace(".", "_"))


def _node(doc: jasp.ResultDocument, node_id: str):
    for n in doc.nodes:
        if n.id == node_id:
            return n
    raise KeyError(f"Node '{node_id}' not found in {[n.id for n in doc.nodes]}")


def test_qml_defaults_residuals_export_and_per_term_rscale(tmp_path: Path) -> None:
    ds = _load_ds(tmp_path, "debug.csv")

    # Synced classical defaults match QML Display / DescriptivePlots
    out_def = jasp.run_analysis(
        anova,
        ds,
        {"dependent": "contNormal", "fixedFactors": ["facExperim"], "effectSizeEstimates": True},
    )
    tbl = _node(out_def.document, "anova")
    col_keys = [c.key for c in tbl.columns]
    assert "omega" in col_keys
    assert "eta" not in col_keys

    # Export residuals supports QML literals "standard" and "student"
    for rtype in ("raw", "standard", "student"):
        res_exp = jasp.run_analysis(
            anova,
            ds,
            {
                "dependent": "contNormal",
                "fixedFactors": ["facFive"],
                "residualsSavedToData": True,
                "residualsSavedToDataColumn": f"res_{rtype}",
                "residualsSavedToDataType": rtype,
            },
        )
        jt.assert_valid_document(res_exp.document)
        assert len(res_exp.data_outputs["columns"]) == 1

    # ANCOVA Bayesian accepts "perTerm", resets fixed=0.5 / random=1.0, and ignores covariate in rscaleEffects
    res_anc_pt = jasp.run_analysis(
        ancova_bayesian,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facExperim"],
            "covariates": ["contcor1"],
            "priorSpecificationMode": "perTerm",
            "cauchyPriorScaleFixedEffects": 1.75,
            "cauchyPriorScaleCovariates": 0.354,
            "customPriorSpecification": [
                {"components": ["facExperim"], "inclusionProbability": 0.5, "scaleFixedEffects": 0.4},
                {"components": ["contcor1"], "inclusionProbability": 0.5, "scaleFixedEffects": 1.9},
            ],
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 2000,
        },
    )
    jt.assert_valid_document(res_anc_pt.document)
    mc = _node(res_anc_pt.document, "model_comparison")
    assert len(mc.rows) == 4

    # If custom scaleFixedEffects on covariate were NOT ignored, changing 1.9 -> 0.2 would alter BF10
    res_anc_pt2 = jasp.run_analysis(
        ancova_bayesian,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facExperim"],
            "covariates": ["contcor1"],
            "priorSpecificationMode": "perTerm",
            "cauchyPriorScaleFixedEffects": 0.25,
            "cauchyPriorScaleCovariates": 0.354,
            "customPriorSpecification": [
                {"components": ["facExperim"], "inclusionProbability": 0.5, "scaleFixedEffects": 0.4},
                {"components": ["contcor1"], "inclusionProbability": 0.5, "scaleFixedEffects": 0.2},
            ],
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 2000,
        },
    )
    mc2 = _node(res_anc_pt2.document, "model_comparison")
    for r1, r2 in zip(mc.rows, mc2.rows):
        assert r1["p_m_data"] == pytest.approx(r2["p_m_data"], rel=1e-9, abs=1e-9)


def test_custom_contrasts_scaling_deviation_and_poly8_labels(tmp_path: Path) -> None:
    ds_dbg = _load_ds(tmp_path, "debug.csv")

    # 1. PR #574 custom contrast weight scaling invariance in classical ANOVA (test-anova.R:74)
    res_c = jasp.run_analysis(
        anova,
        ds_dbg,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive"],
            "modelTerms": [{"components": ["facFive"]}],
            "contrastCi": True,
            "contrastEffectSize": True,
            "contrasts": [
                {"variable": ["facFive"], "contrast": "custom"},
                {"variable": ["facFive"], "contrast": "deviation"},
            ],
            "customContrasts": [
                {
                    "value": "facFive",
                    "values": [
                        {"isContrast": False, "levels": ["1", "2", "3", "4", "5"], "name": "facFive", "values": ["1", "2", "3", "4", "5"]},
                        {"isContrast": True, "levels": ["1", "2", "3", "4", "5"], "name": "Contrast 1", "values": [1, 0, 1, -2, 0]},
                        {"isContrast": True, "levels": ["1", "2", "3", "4", "5"], "name": "Contrast 2", "values": [0.5, 0, 0.5, -1, 0]},
                    ],
                }
            ],
        },
    )
    jt.assert_valid_document(res_c.document)
    cust_rows = _node(res_c.document, "contrasts/custom_facFive").rows
    assert len(cust_rows) == 2
    assert cust_rows[0]["estimate"] == pytest.approx(2.0 * cust_rows[1]["estimate"], rel=1e-9)
    assert cust_rows[0]["t_ratio"] == pytest.approx(cust_rows[1]["t_ratio"], rel=1e-9)
    assert cust_rows[0]["cohen_d"] == pytest.approx(cust_rows[1]["cohen_d"], rel=1e-9)
    assert cust_rows[0]["cohen_d_lo"] == pytest.approx(cust_rows[1]["cohen_d_lo"], rel=1e-9)
    assert cust_rows[0]["cohen_d_hi"] == pytest.approx(cust_rows[1]["cohen_d_hi"], rel=1e-9)
    assert cust_rows[0]["cohen_d"] == pytest.approx(0.245812978460509, rel=1e-6)
    assert cust_rows[0]["cohen_d_lo"] == pytest.approx(-0.298104627927848, rel=1e-5)
    assert cust_rows[0]["cohen_d_hi"] == pytest.approx(0.789730668164067, rel=1e-5)

    coef_rows = _node(res_c.document, "contrasts/custom_facFive_coefficients").rows
    assert len(coef_rows) == 5

    # Deviation contrast labels & estimates match anova/contrast-deviation.table.json
    dev_rows = _node(res_c.document, "contrasts/deviation_facFive").rows
    assert dev_rows[0]["comparison"] == "2 - 1, 2, 3, 4, 5"
    assert dev_rows[0]["estimate"] == pytest.approx(-0.1951391346099997, rel=1e-6)
    assert dev_rows[0]["se"] == pytest.approx(0.21151793718248812, rel=1e-6)
    assert dev_rows[3]["comparison"] == "5 - 1, 2, 3, 4, 5"

    # Polynomial contrast up to degree 8 labels (sextic/septic/octic)
    rng = np.random.default_rng(1)
    df9 = pl.DataFrame(
        {
            "y": rng.normal(0.0, 1.0, 27),
            "G9": [f"L{i + 1}" for i in range(9)] * 3,
        }
    )
    ds9 = jasp.Dataset.from_polars(df9, tmp_path / "g9.arrow", dataset_id="g9")
    res9 = jasp.run_analysis(
        anova,
        ds9,
        {"dependent": "y", "fixedFactors": ["G9"], "contrasts": [{"variable": ["G9"], "contrast": "polynomial"}]},
    )
    poly_comps = [r["comparison"] for r in _node(res9.document, "contrasts/polynomial_G9").rows]
    assert poly_comps == ["linear", "quadratic", "cubic", "quartic", "quintic", "sextic", "septic", "octic"]

    # 2. RM-ANOVA custom contrast scaling invariance on AnovaMixedEffects.csv (test-anovarepeatedmeasures.R:541)
    ds_mix = _load_ds(tmp_path, "AnovaMixedEffects.csv")
    res_rm_c = jasp.run_analysis(
        anova_repeated_measures,
        ds_mix,
        {
            "repeatedMeasuresFactors": [
                {"name": "Looks", "levels": ["Attractive", "Average", "Ugly"]},
                {"name": "Charisma", "levels": ["High", "Some", "None"]},
            ],
            "repeatedMeasuresCells": [
                "att_high", "att_some", "att_none",
                "av_high", "av_some", "av_none",
                "ug_high", "ug_some", "ug_none",
            ],
            "betweenSubjectFactors": ["gender"],
            "withinModelTerms": [
                {"components": ["Looks"]},
                {"components": ["Charisma"]},
                {"components": ["Looks", "Charisma"]},
            ],
            "betweenModelTerms": [{"components": ["gender"]}],
            "poolErrorTermFollowup": True,
            "contrastCi": True,
            "contrastEffectSize": True,
            "contrasts": [{"variable": ["Looks"], "contrast": "custom"}],
            "customContrasts": [
                {
                    "value": "Looks",
                    "values": [
                        {"isContrast": False, "levels": ["Attractive", "Average", "Ugly"], "name": "Looks", "values": ["Attractive", "Average", "Ugly"]},
                        {"isContrast": True, "levels": ["Attractive", "Average", "Ugly"], "name": "Contrast 1", "values": [1, 1, -2]},
                        {"isContrast": True, "levels": ["Attractive", "Average", "Ugly"], "name": "Contrast 2", "values": [0.5, 0.5, -1]},
                    ],
                }
            ],
        },
    )
    jt.assert_valid_document(res_rm_c.document)
    rm_cust = _node(res_rm_c.document, "contrasts/custom_Looks").rows
    assert len(rm_cust) == 2
    assert rm_cust[0]["estimate"] == pytest.approx(2.0 * rm_cust[1]["estimate"], rel=1e-9)
    assert rm_cust[0]["t_ratio"] == pytest.approx(rm_cust[1]["t_ratio"], rel=1e-9)
    assert rm_cust[0]["cohen_d"] == pytest.approx(rm_cust[1]["cohen_d"], rel=1e-9)
    assert rm_cust[0]["cohen_d_lo"] == pytest.approx(rm_cust[1]["cohen_d_lo"], rel=1e-9)
    assert rm_cust[0]["cohen_d_hi"] == pytest.approx(rm_cust[1]["cohen_d_hi"], rel=1e-9)
    assert rm_cust[0]["cohen_d"] == pytest.approx(3.47404865014088, rel=1e-6)
    assert rm_cust[0]["cohen_d_lo"] == pytest.approx(2.27663565308223, rel=1e-5)
    assert rm_cust[0]["cohen_d_hi"] == pytest.approx(4.67146164719954, rel=1e-5)


def test_welch_zero_variance_sme_missing_cell_kruskal_ci_and_posthoc_parity(tmp_path: Path) -> None:
    # 1. Welch zero-variance NaN + exact footnote (test-anova.R:486)
    df_zv = pl.DataFrame(
        {
            "group": ["A"] * 3 + ["B"] * 4 + ["C"] * 5 + ["D"] * 3,
            "value": [2.3, 2.1, 2.8, 3.0, 3.0, 3.0, 3.0, 4.0, 3.0, 5.0, 4.0, 2.0, 3.6, 4.5, 5.1],
        }
    )
    ds_zv = jasp.Dataset.from_polars(df_zv, tmp_path / "zv.arrow", dataset_id="zv")
    res_zv = jasp.run_analysis(
        anova,
        ds_zv,
        {
            "dependent": "value",
            "fixedFactors": ["group"],
            "homogeneityCorrectionWelch": True,
        },
    )
    jt.assert_valid_document(res_zv.document)
    tbl_zv = _node(res_zv.document, "anova")
    welch_row = next(r for r in tbl_zv.rows if "Welch" in (r.get("correction") or ""))
    assert welch_row["f_val"] is None
    assert welch_row["p"] is None
    assert any(
        fn.text == "The Welch correction could not be computed because 'value' has zero variance after grouping on the following level(s) of 'group': B"
        for fn in tbl_zv.footnotes
    )

    # 2. SME missing level check inside subset even when moderator cell has >= 2 obs
    df_sme_miss = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "F": ["f1", "f2", "f1", "f2", "f3", "f1", "f2", "f3"],
            "M": ["m1", "m1", "m2", "m2", "m2", "m3", "m3", "m3"],
        }
    )
    ds_sme_miss = jasp.Dataset.from_polars(df_sme_miss, tmp_path / "smem.arrow", dataset_id="smem")
    res_sm = jasp.run_analysis(
        anova,
        ds_sme_miss,
        {
            "dependent": "y",
            "fixedFactors": ["F", "M"],
            "modelTerms": [{"components": ["F"]}, {"components": ["M"]}],
            "simpleMainEffectFactor": "F",
            "simpleMainEffectModeratorFactorOne": "M",
        },
    )
    se_tbl = _node(res_sm.document, "simple_effects")
    assert se_tbl.rows[0]["f_val"] is None  # M=m1 lacks level f3!
    assert any("missing cells" in fn.text for fn in se_tbl.footnotes)

    # 3. Post-Hoc Cohen's d CIs + Scheffe CI + BCa Bootstrap + Kruskal seeded CIs + Dunn rbs
    ds = _load_ds(tmp_path, "debug.csv")
    res_ph = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["contBinom"],
            "postHocTerms": ["contBinom"],
            "postHocTypeStandardEffectSize": True,
            "postHocCi": True,
            "postHocCorrectionTukey": True,
            "postHocCorrectionScheffe": True,
            "postHocCorrectionBonferroni": True,
            "postHocCorrectionHolm": True,
            "postHocCorrectionSidak": True,
        },
    )
    ph_row = _node(res_ph.document, "posthoc/contBinom").rows[0]
    assert ph_row["cohen_d"] == pytest.approx(0.15401876311257967, rel=1e-6)
    assert ph_row["cohen_d_lo"] == pytest.approx(-0.2486469095001807, rel=1e-5)
    assert ph_row["cohen_d_hi"] == pytest.approx(0.55668443572534, rel=1e-5)

    res_sch = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive"],
            "postHocTerms": ["facFive"],
            "postHocCi": True,
            "postHocCorrectionTukey": False,
            "postHocCorrectionScheffe": True,
        },
    )
    sch_row = _node(res_sch.document, "posthoc/facFive").rows[0]
    res_bonf = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive"],
            "postHocTerms": ["facFive"],
            "postHocCi": True,
            "postHocCorrectionTukey": False,
            "postHocCorrectionBonferroni": True,
        },
    )
    bonf_row = _node(res_bonf.document, "posthoc/facFive").rows[0]
    # Scheffe CI is strictly wider than Bonferroni CI for 5 groups (k=5, df1=4 -> sqrt(4*F) > t_bonf)
    assert (sch_row["ci_hi"] - sch_row["ci_lo"]) > (bonf_row["ci_hi"] - bonf_row["ci_lo"])

    # Bootstrapped Marginal Means + Adjusted p + Kruskal CIs + Dunn rbs
    res_kw = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive", "facExperim"],
            "modelTerms": [{"components": ["facExperim"]}, {"components": ["facFive"]}],
            "marginalMeanTerms": ["facFive"],
            "marginalMeanComparedToZero": True,
            "marginalMeanCiCorrection": "bonferroni",
            "marginalMeanBootstrap": True,
            "marginalMeanBootstrapSamples": 40,
            "kruskalWallisFactors": ["facFive", "facExperim"],
            "kruskalEffectSizeEstimates": True,
            "kruskalEpsilon": True,
            "kruskalEta": True,
            "postHocTypeDunn": True,
        },
    )
    mm_tbl = _node(res_kw.document, "marginal_means/facFive")
    assert "bias" in [c.key for c in mm_tbl.columns]
    assert "p" in [c.key for c in mm_tbl.columns]

    kw_rows = {r["factor"]: r for r in _node(res_kw.document, "kruskal").rows}
    assert kw_rows["facFive"]["statistic"] == pytest.approx(3.396, rel=1e-4)
    assert kw_rows["facFive"]["epsilon_sq"] == pytest.approx(0.034303030303, rel=1e-5)
    assert 0.0 < kw_rows["facFive"]["lowerEpsiCI"] < kw_rows["facFive"]["upperEpsiCI"]
    assert kw_rows["facFive"]["upperEtaCI"] > 0.05

    dunn_tbl = _node(res_kw.document, "dunn/facFive")
    assert "rbs" in [c.key for c in dunn_tbl.columns]
    assert len(dunn_tbl.footnotes) == 2

    # 1-way Dunnett has NO df column
    res_dn = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facFive"],
            "postHocTerms": ["facFive"],
            "postHocTypeStandard": False,
            "postHocTypeDunnet": True,
        },
    )
    dn_tbl = _node(res_dn.document, "posthoc/dunnett_facFive")
    assert "df" not in [c.key for c in dn_tbl.columns]
    assert len(dn_tbl.rows) == 4


def test_rm_anova_sphericity_w2_finley_omega_pooled_followup_and_sme(tmp_path: Path) -> None:
    # 1. Finley partialOmega & Bakeman genEta on AnovaRepeatedMeasuresOneWay.csv
    ds_1w = _load_ds(tmp_path, "AnovaRepeatedMeasuresOneWay.csv")
    res_1w = jasp.run_analysis(
        anova_repeated_measures,
        ds_1w,
        {
            "repeatedMeasuresFactors": [{"name": "Animal", "levels": ["Stick Insect", "Kangaroo Testicle", "Fish Eye", "Witchetty Grub"]}],
            "repeatedMeasuresCells": ["Stick Insect", "Kangaroo Testicle", "Fish Eye", "Witchetty Grub"],
            "effectSizeEstimates": True,
            "effectSizeEtaSquared": True,
            "effectSizePartialEtaSquared": True,
            "effectSizeOmegaSquared": True,
            "effectSizePartialOmegaSquared": True,
            "effectSizeGeneralEtaSquared": True,
        },
    )
    w_row = _node(res_1w.document, "within").rows[0]
    assert w_row["partial_omega"] == pytest.approx(0.2387851769295065, rel=1e-6)
    assert w_row["omega"] == pytest.approx(0.2387851769295065, rel=1e-6)
    assert w_row["gen_eta"] == pytest.approx(0.32742491383554867, rel=1e-6)
    assert w_row["eta"] == pytest.approx(0.32742491383554867, rel=1e-6)

    # 2. Field Ch 8 AnovaRepeatedMeasures.csv: Mauchly 2nd-order w2 & pooled follow-up Satterthwaite df
    ds_field = _load_ds(tmp_path, "AnovaRepeatedMeasures.csv")
    res_f = jasp.run_analysis(
        anova_repeated_measures,
        ds_field,
        {
            "repeatedMeasuresFactors": [
                {"name": "Drink", "levels": ["Beer", "Wine", "Water"]},
                {"name": "Imagery", "levels": ["Positive", "Neutral", "Negative"]},
            ],
            "repeatedMeasuresCells": [
                "beerpos", "beerneut", "beerneg",
                "winepos", "wineneut", "wineneg",
                "waterpos", "waterneu", "waterneg",
            ],
            "sphericityTests": True,
            "sphericityCorrectionGreenhouseGeisser": True,
            "sphericityCorrectionHuynhFeldt": True,
            "poolErrorTermFollowup": True,
            "postHocTerms": ["Drink", "Imagery", ["Drink", "Imagery"]],
            "postHocEffectSize": True,
            "postHocCi": True,
            "postHocCorrectionTukey": True,
            "postHocCorrectionBonferroni": True,
            "postHocCorrectionHolm": True,
        },
    )
    jt.assert_valid_document(res_f.document)
    sph_rows = {r["cases"].replace("\u2009", " "): r for r in _node(res_f.document, "assumptions/sphericity").rows}
    assert sph_rows["Drink ✻ Imagery"]["mauchly_w"] == pytest.approx(0.5950439937962511, rel=1e-6)
    assert sph_rows["Drink ✻ Imagery"]["p"] == pytest.approx(0.43565866578659324, rel=1e-7)

    ph_drink = _node(res_f.document, "posthoc/Drink")
    assert ph_drink.rows[0]["df"] == pytest.approx(38.0, rel=1e-9)
    assert ph_drink.rows[0]["se"] == pytest.approx(2.6133727918014067, rel=1e-6)
    assert ph_drink.rows[0]["cohen_d"] == pytest.approx(0.36222144389678135, rel=1e-6)
    assert ph_drink.rows[0]["cohen_d_lo"] == pytest.approx(-0.3222031832695852, rel=1e-5)
    assert ph_drink.rows[0]["cohen_d_hi"] == pytest.approx(1.0466460710631478, rel=1e-5)
    # Tukey suppressed on within factor + footnote emitted
    assert ph_drink.rows[0]["p_tukey"] is None
    assert any("Maxwell" in fn.text for fn in ph_drink.footnotes)

    ph_int = _node(res_f.document, "posthoc/Drink_Imagery").rows
    by_pair = {(r["contrast_a"], r["contrast_b"]): r for r in ph_int}
    bp_wn = by_pair[("Beer, Positive", "Wine, Neutral")]
    assert bp_wn["df"] == pytest.approx(82.63165357758548, rel=1e-6)
    assert bp_wn["se"] == pytest.approx(3.3235074476200546, rel=1e-6)
    bp_bn = by_pair[("Beer, Positive", "Beer, Neutral")]
    assert bp_bn["df"] == pytest.approx(96.26939558210094, rel=1e-6)
    assert bp_bn["se"] == pytest.approx(2.3432558445923863, rel=1e-6)
    assert bp_bn["cohen_d"] == pytest.approx(1.1435848443027, rel=1e-6)
    assert bp_bn["cohen_d_lo"] == pytest.approx(0.14334318808250002, rel=1e-5)

    # 3. Mixed-effects contrasts on AnovaMixedEffects.csv (contrast-1.table.json)
    ds_mix = _load_ds(tmp_path, "AnovaMixedEffects.csv")
    res_mc = jasp.run_analysis(
        anova_repeated_measures,
        ds_mix,
        {
            "repeatedMeasuresFactors": [
                {"name": "Looks", "levels": ["Attractive", "Average", "Ugly"]},
                {"name": "Charisma", "levels": ["High", "Some", "None"]},
            ],
            "repeatedMeasuresCells": [
                "att_high", "att_some", "att_none",
                "av_high", "av_some", "av_none",
                "ug_high", "ug_some", "ug_none",
            ],
            "betweenSubjectFactors": ["gender"],
            "withinModelTerms": [{"components": ["Looks"]}, {"components": ["Charisma"]}, {"components": ["Looks", "Charisma"]}],
            "betweenModelTerms": [{"components": ["gender"]}],
            "poolErrorTermFollowup": True,
            "contrasts": [
                {"variable": ["Looks"], "contrast": "repeated"},
                {"variable": ["Charisma"], "contrast": "difference"},
            ],
        },
    )
    c_ch = _node(res_mc.document, "contrasts/difference_Charisma").rows
    assert c_ch[0]["se"] == pytest.approx(1.0861265036325214, rel=1e-6)
    assert c_ch[1]["se"] == pytest.approx(0.9406131438693348, rel=1e-6)
    assert c_ch[0]["df"] == pytest.approx(36.0, rel=1e-6)
    c_lk = _node(res_mc.document, "contrasts/repeated_Looks").rows
    assert c_lk[0]["se"] == pytest.approx(0.9040603, rel=1e-5)
    assert c_lk[0]["df"] == pytest.approx(36.0, rel=1e-6)

    # 4. PR #595 Pooled Simple Main Effects + PR #600 CI suppression
    rng = np.random.default_rng(2614)
    n_s = 24
    grp = ["ctrl"] * 12 + ["treat"] * 12
    subj = rng.normal(0.0, 1.0, n_s)
    slope_a = rng.normal(0.0, 0.8, n_s)
    cells = ["a1b1", "a1b2", "a2b1", "a2b2", "a3b1", "a3b2"]
    df_sme = pl.DataFrame(
        {
            "group": grp,
            **{
                c: (subj + slope_a * int(c[1]) + 1.2 * np.array([g == "treat" for g in grp]) * int(c[1] == "3") + rng.normal(0.0, 0.5, n_s)).tolist()
                for c in cells
            },
        }
    )
    ds_sme = jasp.Dataset.from_polars(df_sme, tmp_path / "rm_sme.arrow", dataset_id="rm_sme")
    res_se_p = jasp.run_analysis(
        anova_repeated_measures,
        ds_sme,
        {
            "repeatedMeasuresFactors": [{"name": "A", "levels": ["a1", "a2", "a3"]}, {"name": "B", "levels": ["b1", "b2"]}],
            "repeatedMeasuresCells": cells,
            "betweenSubjectFactors": ["group"],
            "simpleMainEffectFactor": "group",
            "simpleMainEffectModeratorFactorOne": "A",
            "simpleMainEffectErrorTermPooled": True,
            "simpleEffectSizeEstimates": True,
            "simpleEffectSizePartialEtaSquared": True,
            "simpleEffectSizeCi": True,
        },
    )
    res_se_u = jasp.run_analysis(
        anova_repeated_measures,
        ds_sme,
        {
            "repeatedMeasuresFactors": [{"name": "A", "levels": ["a1", "a2", "a3"]}, {"name": "B", "levels": ["b1", "b2"]}],
            "repeatedMeasuresCells": cells,
            "betweenSubjectFactors": ["group"],
            "simpleMainEffectFactor": "group",
            "simpleMainEffectModeratorFactorOne": "A",
            "simpleMainEffectErrorTermPooled": False,
        },
    )
    se_p = _node(res_se_p.document, "simple_effects")
    se_u = _node(res_se_u.document, "simple_effects")
    # PR #600: CIs suppressed in RM SME
    se_keys = [c.key for c in se_p.columns]
    assert "partial_eta" in se_keys
    assert "partial_eta_lo" not in se_keys
    # PR #595: Pooled Satterthwaite df combines Error:id and Error:id:A -> F and p differ from unpooled slice!
    assert se_p.rows[0]["f_val"] != pytest.approx(se_u.rows[0]["f_val"], rel=1e-4)
    assert se_p.rows[0]["p"] != pytest.approx(se_u.rows[0]["p"], rel=1e-4)


def test_rm_friedman_k2_crossed_error_and_manova_footnotes(tmp_path: Path) -> None:
    # 1. Friedman works with k=2 levels and emits Conover r_rb
    rng = np.random.default_rng(7)
    df_k2 = pl.DataFrame({"T1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "T2": [2.2, 3.1, 4.5, 5.2, 6.1, 7.3]})
    ds_k2 = jasp.Dataset.from_polars(df_k2, tmp_path / "k2.arrow", dataset_id="k2")
    res_k2 = jasp.run_analysis(
        anova_repeated_measures,
        ds_k2,
        {
            "repeatedMeasuresFactors": [{"name": "Time", "levels": ["T1", "T2"]}],
            "repeatedMeasuresCells": ["T1", "T2"],
            "friedmanWithinFactor": ["Time"],
            "conoverTest": True,
        },
    )
    fr_tbl = _node(res_k2.document, "friedman")
    assert fr_tbl.rows[0]["df"] == 1
    assert fr_tbl.rows[0]["chi_sq"] == pytest.approx(6.0, rel=1e-6)
    con_tbl = _node(res_k2.document, "conover")
    assert "rbs" in [c.key for c in con_tbl.columns]
    assert any("Grouped by subject." in fn.text for fn in fr_tbl.footnotes)

    # 2. Crossed 2x2 RM Friedman raises block-design note cleanly
    df_2x2 = pl.DataFrame(
        {
            "A1B1": rng.normal(0.0, 1.0, 8).tolist(),
            "A1B2": rng.normal(0.0, 1.0, 8).tolist(),
            "A2B1": rng.normal(0.0, 1.0, 8).tolist(),
            "A2B2": rng.normal(0.0, 1.0, 8).tolist(),
        }
    )
    ds_2x2 = jasp.Dataset.from_polars(df_2x2, tmp_path / "rm2x2.arrow", dataset_id="rm2x2")
    res_cross = jasp.run_analysis(
        anova_repeated_measures,
        ds_2x2,
        {
            "repeatedMeasuresFactors": [{"name": "A", "levels": ["a1", "a2"]}, {"name": "B", "levels": ["b1", "b2"]}],
            "repeatedMeasuresCells": ["A1B1", "A1B2", "A2B1", "A2B2"],
            "friedmanWithinFactor": ["A"],
        },
    )
    note_cross = _node(res_cross.document, "friedman_error")
    assert "Not an unreplicated complete block design" in note_cross.content

    # 3. MANOVA ignores randomFactors + Box's M & MV Shapiro explanatory footnotes on small N
    df_man = pl.DataFrame(
        {
            "Y1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "Y2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 8.0, 7.0],
            "G": ["g1", "g1", "g1", "g1", "g2", "g2", "g2", "g2"],
            "R": ["r1", "r2"] * 4,
        }
    )
    ds_man = jasp.Dataset.from_polars(df_man, tmp_path / "man.arrow", dataset_id="man")
    res_m1 = jasp.run_analysis(
        manova,
        ds_man,
        {"dependent": ["Y1", "Y2"], "fixedFactors": ["G"], "randomFactors": ["R"], "boxMTest": True, "shapiroTest": True},
    )
    res_m2 = jasp.run_analysis(
        manova,
        ds_man,
        {"dependent": ["Y1", "Y2"], "fixedFactors": ["G"], "boxMTest": True, "shapiroTest": True},
    )
    assert _node(res_m1.document, "manova/Pillai").rows == _node(res_m2.document, "manova/Pillai").rows
    sh_tbl = _node(res_m1.document, "assumptions/shapiro")
    assert len(sh_tbl.footnotes) == 1


def test_order_restrictions_goric_iht_and_rm_gorica_complement(tmp_path: Path) -> None:
    # 1. ZelazoKolb1972 3-group GORIC & IHT (test-anova.R:542)
    df_zk = pl.read_csv(FIXTURES_DIR / "ZelazoKolb1972.csv", null_values=["NA", "NaN"])
    ds_zk3 = jasp.Dataset.from_polars(
        df_zk.filter(pl.col("Group") != "Control"), tmp_path / "zk3.arrow", dataset_id="zk3"
    )
    res_zk3 = jasp.run_analysis(
        anova,
        ds_zk3,
        {
            "dependent": "Age",
            "fixedFactors": ["Group"],
            "modelTerms": [{"components": ["Group"]}],
            "restrictedAvailableCoefficients": True,
            "restrictedModels": [
                {
                    "name": "Model 1",
                    "syntax": "GroupActive < GroupPassive\nGroupPassive < GroupNo",
                    "summary": True,
                    "informedHypothesisTest": True,
                }
            ],
        },
    )
    jt.assert_valid_document(res_zk3.document)
    mc = _node(res_zk3.document, "order_restrictions/model_comparison").rows[0]
    assert mc["loglik"] == pytest.approx(-29.53484200703366, rel=1e-6)
    assert mc["penalty"] == pytest.approx(2.8418214754190387, rel=2e-3)
    assert mc["goric"] == pytest.approx(64.7533269649054, rel=2e-3)

    # 2. ZelazoKolb1972 4-group exact analytic chibar IHT (test-anova.R:594)
    ds_zk4 = _load_ds(tmp_path, "ZelazoKolb1972.csv")
    res_zk4 = jasp.run_analysis(
        anova,
        ds_zk4,
        {
            "dependent": "Age",
            "fixedFactors": ["Group"],
            "modelTerms": [{"components": ["Group"]}],
            "restrictedModels": [
                {
                    "name": "Model 1",
                    "syntax": "GroupActive < GroupPassive\nGroupPassive < GroupControl\nGroupControl < GroupNo",
                    "summary": True,
                    "informedHypothesisTest": True,
                }
            ],
        },
    )
    iht_rows = {(r["typeName"], r["test"]): r for r in _node(res_zk4.document, "order_restrictions/m1/iht").rows}
    assert iht_rows[("Type global", "F")]["stat"] == pytest.approx(6.426665809720661, rel=1e-6)
    assert iht_rows[("Type global", "F")]["pvalue"] == pytest.approx(0.030858145063434206, rel=2e-3)
    assert iht_rows[("Type global", "LRT")]["stat"] == pytest.approx(6.701268021485461, rel=1e-6)
    assert iht_rows[("Type global", "Score")]["stat"] == pytest.approx(5.560565780504423, rel=1e-6)
    assert iht_rows[("Type C", "t")]["stat"] == pytest.approx(0.3807388744348793, rel=1e-6)

    # 3. AngerManagement GORIC comparison vs unconstrained (test-anova.R:636)
    ds_am = _load_ds(tmp_path, "AngerManagement.csv")
    res_am = jasp.run_analysis(
        anova,
        ds_am,
        {
            "dependent": "Anger",
            "fixedFactors": ["Group"],
            "modelTerms": [{"components": ["Group"]}],
            "restrictedModelComparison": "unconstrained",
            "restrictedModelComparisonReference": "Model 2",
            "restrictedModels": [
                {"name": "Model 1", "syntax": "GroupNo = GroupPhysical\nGroupPhysical = GroupBehavioral\nGroupBehavioral = GroupBoth"},
                {"name": "Model 2", "syntax": "GroupNo < GroupPhysical\nGroupPhysical = GroupBehavioral\nGroupBehavioral < GroupBoth"},
                {"name": "Model 3", "syntax": "GroupNo < GroupPhysical\nGroupPhysical < GroupBehavioral\nGroupBehavioral < GroupBoth"},
            ],
        },
    )
    am_mc = {r["modelNames"]: r for r in _node(res_am.document, "order_restrictions/model_comparison").rows}
    assert am_mc["Model 1"]["goric"] == pytest.approx(190.8023380054526, rel=1e-6)
    assert am_mc["Model 3"]["goric.weights"] == pytest.approx(0.8491089005305184, rel=3e-3)

    # 4. RM-ANOVA GORICA + Complement + EMMs on debug.csv (test-anovarepeatedmeasures.R:877)
    ds_dbg = _load_ds(tmp_path, "debug.csv")
    res_rm_or = jasp.run_analysis(
        anova_repeated_measures,
        ds_dbg,
        {
            "repeatedMeasuresFactors": [
                {"name": "fac1", "levels": ["l1", "l2"]},
                {"name": "fac2", "levels": ["a", "b"]},
            ],
            "repeatedMeasuresCells": ["contNormal", "contGamma", "contcor1", "contcor2"],
            "betweenSubjectFactors": ["facGender", "facExperim"],
            "betweenModelTerms": [
                {"components": ["facGender"]},
                {"components": ["facExperim"]},
                {"components": ["facGender", "facExperim"]},
            ],
            "restrictedBootstrap": False,
            "restrictedInterceptInclusion": True,
            "restrictedModelComparison": "complement",
            "restrictedModelComparisonReference": "complement",
            "restrictedModelComparisonWeights": True,
            "restrictedMarginalMeanTerms": [["fac1", "fac2"], ["facGender", "facExperim"]],
            "restrictedAvailableCoefficients": True,
            "restrictedModels": [
                {
                    "name": "Model 1",
                    "syntax": "contNormal..Intercept. < 0\ncontcor2.facGenderm.facExperimexperimental > 0",
                    "summary": True,
                    "marginalMean": True,
                }
            ],
        },
    )
    jt.assert_valid_document(res_rm_or.document)
    rm_mc = {r["modelNames"]: r for r in _node(res_rm_or.document, "order_restrictions/model_comparison").rows}
    assert rm_mc["Model 1"]["loglik"] == pytest.approx(9.323822903425656, rel=1e-5)
    assert rm_mc["Model 1"]["penalty"] == pytest.approx(14.99215591668525, rel=2e-3)
    assert rm_mc["Model 1"]["gorica"] == pytest.approx(11.33666602651919, rel=2e-3)
    assert rm_mc["Complement"]["penalty"] == pytest.approx(15.507844083314751, rel=2e-3)
    assert rm_mc["Complement"]["gorica.weights"] == pytest.approx(0.5997383689089103, rel=1e-2)
    assert _node(res_rm_or.document, "order_restrictions/m1/mm_fac1_fac2") is not None


def test_bayesian_conditional_bma_custom_prior_error_pct_and_rm_fixes(tmp_path: Path) -> None:
    ds = _load_ds(tmp_path, "debug.csv")

    # 1. Coherent conditional-given-marginality custom model priors sum to 1.000
    res_cp = jasp.run_analysis(
        anova_bayesian,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["contBinom", "facGender"],
            "modelPrior": "custom",
            "customPriorSpecification": [
                {"components": ["contBinom"], "inclusionProbability": 0.1, "scaleFixedEffects": 0.5},
                {"components": ["facGender"], "inclusionProbability": 0.2, "scaleFixedEffects": 0.5},
                {"components": ["contBinom", "facGender"], "inclusionProbability": 0.3, "scaleFixedEffects": 0.5},
            ],
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 2000,
        },
    )
    mc_cp = {r["model"]: r["p_m"] for r in _node(res_cp.document, "model_comparison").rows}
    assert mc_cp["Null model"] == pytest.approx(0.72, abs=1e-9)
    assert mc_cp["facGender"] == pytest.approx(0.18, abs=1e-9)
    assert mc_cp["contBinom"] == pytest.approx(0.08, abs=1e-9)
    assert mc_cp["contBinom + facGender"] == pytest.approx(0.014, abs=1e-9)
    assert mc_cp["contBinom + facGender + contBinom ✻ facGender"] == pytest.approx(0.006, abs=1e-9)

    # 2. AncovaBayesian Conditional BMA, bestModelTop error %, R2 without SD, QQ CrIs, BF01 post-hoc odds
    res_anc = jasp.run_analysis(
        ancova_bayesian,
        ds,
        {
            "dependent": "contcor2",
            "fixedFactors": ["facGender"],
            "covariates": ["contcor1"],
            "modelTerms": [
                {"components": ["contcor1"]},
                {"components": ["facGender"]},
                {"components": ["contcor1", "facGender"]},
            ],
            "posteriorEstimates": True,
            "criTable": True,
            "qqPlot": True,
            "singleModelTerms": [["contcor1"], ["facGender"], ["contcor1", "facGender"]],
            "singleModelCriTable": True,
            "singleModelQqPlot": True,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 3000,
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 4000,
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(res_anc.document)
    est = _node(res_anc.document, "model_averaged_posterior_summary").rows
    est_by_key = {(r["variable"], r["level"]): r for r in est}
    fg_f = est_by_key[("facGender", "f")]
    assert fg_f["mean"] == pytest.approx(0.0937, abs=0.025)
    assert fg_f["sd"] == pytest.approx(0.0731, abs=0.02)
    int_f = est_by_key[("contcor1 \u2009✻\u2009 facGender", "f")] if ("contcor1 \u2009✻\u2009 facGender", "f") in est_by_key else est_by_key[("contcor1 ✻ facGender", "f")]
    assert int_f["sd"] > 0.05  # conditional BMA: no collapse to 0!
    assert int_f["ci_lo"] < 0.0 < int_f["ci_hi"]

    r2_bma = _node(res_anc.document, "model_averaged_r2")
    assert [c.key for c in r2_bma.columns] == ["mean", "ci_lo", "ci_hi"]
    r2_sm = _node(res_anc.document, "single_model_r2")
    assert [c.key for c in r2_sm.columns] == ["mean", "ci_lo", "ci_hi"]
    assert "lower" in json.dumps(_node(res_anc.document, "plots/qq_residuals").spec)
    assert "lower" in json.dumps(_node(res_anc.document, "plots/single_model_qq").spec)

    # bestModelTop error % on Null row & BF01 post hoc odds
    res_err_ph = jasp.run_analysis(
        ancova_bayesian,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facGender", "facFive"],
            "covariates": ["contGamma"],
            "modelTerms": [
                {"components": ["facGender"], "isNuisance": False},
                {"components": ["facFive"], "isNuisance": True},
                {"components": ["contGamma"], "isNuisance": False},
            ],
            "bayesFactorOrder": "bestModelTop",
            "bayesFactorType": "BF01",
            "postHocTerms": ["facFive"],
            "postHocNullControl": True,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 3000,
        },
    )
    mc_rows = _node(res_err_ph.document, "model_comparison").rows
    null_row = next(r for r in mc_rows if "Null" in r["model"])
    if mc_rows[0]["model"] != null_row["model"]:
        assert null_row["error_pct"] > 0.0

    ph_bf01 = _node(res_err_ph.document, "post_hoc/facFive").rows[0]
    assert ph_bf01["prior_odds"] == pytest.approx(1.0 / 0.31950791077289437, rel=1e-6)
    assert ph_bf01["post_odds"] == pytest.approx(ph_bf01["prior_odds"] * ph_bf01["bf_u"], rel=1e-5)

    # 3. AnovaRepeatedMeasuresBayesian: interaction Level labels, Effects BF01, postHocNullControl=False
    res_rm_b = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "RM_Factor_1", "levels": ["Level 1", "Level 2"]}],
            "repeatedMeasuresCells": ["contNormal", "contGamma"],
            "betweenSubjectFactors": ["facGender"],
            "covariates": ["contcor1"],
            "modelTerms": [
                {"components": ["RM_Factor_1"], "isNuisance": True},
                {"components": ["facGender"], "isNuisance": True},
                {"components": ["contcor1"], "isNuisance": True},
                {"components": ["contcor1", "facGender"], "isNuisance": False},
                {"components": ["contcor1", "RM_Factor_1"], "isNuisance": False},
            ],
            "effects": True,
            "bayesFactorType": "BF01",
            "posteriorEstimates": True,
            "criTable": True,
            "postHocTerms": ["facGender"],
            "postHocNullControl": False,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 2000,
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 2000,
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(res_rm_b.document)
    eff_tbl = _node(res_rm_b.document, "analysis_of_effects")
    assert eff_tbl.columns[-1].label == "BFₑₓcₗ"
    # BF_excl = 1 / BF_incl -> P(incl|data)/P(excl|data) inverted vs P(incl)/P(excl)
    e0 = eff_tbl.rows[0]
    expected_bf_excl = ((1.0 - e0["p_incl_data"]) / e0["p_incl_data"]) / ((1.0 - e0["p_incl"]) / e0["p_incl"])
    assert e0["bf_incl"] == pytest.approx(expected_bf_excl, rel=1e-5)

    est_rm = _node(res_rm_b.document, "model_averaged_posterior_summary").rows
    lvl_strs = {r["level"] for r in est_rm}
    assert "f & contcor1" in lvl_strs
    assert "Level 1 & contcor1" in lvl_strs

    ph_rm_nc = _node(res_rm_b.document, "post_hoc/facGender")
    assert ph_rm_nc.rows[0]["prior_odds"] == pytest.approx(1.0, rel=1e-9)
    assert ph_rm_nc.columns[-2].label == "BF₀₁"
    assert ph_rm_nc.footnotes == []


def test_rm_covariate_gating_bakeman_gen_eta_and_games_howell_expansion(tmp_path: Path) -> None:
    ds = _load_ds(tmp_path, "debug.csv")

    # 1. Covariate-only RM Between table omits effect-size/MPR columns + Bakeman genEta denominator
    res_cov = jasp.run_analysis(
        anova_repeated_measures,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "Measure", "levels": ["N", "G"]}],
            "repeatedMeasuresCells": ["contNormal", "contGamma"],
            "covariates": ["contcor1"],
            "betweenSubjectFactors": [],
            "effectSizeEstimates": True,
            "effectSizeEtaSquared": True,
            "effectSizeGeneralEtaSquared": True,
            "vovkSellke": True,
            "qqPlot": True,
        },
    )
    jt.assert_valid_document(res_cov.document)
    bet_cols = [c.key for c in _node(res_cov.document, "between").columns]
    assert "eta" not in bet_cols
    assert "mpr" not in bet_cols

    # Classic JASP / afex::aov_car(observed = NULL) excludes continuous covariate SS from gen_eta denominator
    w_by_c = {r["cases"].replace("\u2009", " "): r for r in _node(res_cov.document, "within").rows}
    b_by_c = {r["cases"].replace("\u2009", " "): r for r in _node(res_cov.document, "between").rows}
    ss_m = w_by_c["Measure"]["sum_sq"]
    ss_errs = w_by_c["Residuals"]["sum_sq"] + b_by_c["Residuals"]["sum_sq"]
    assert w_by_c["Measure"]["gen_eta"] == pytest.approx(ss_m / (ss_m + ss_errs), rel=1e-12)

    # 2. Interaction postHocTerms expands unique variables for Dunnett & Games-Howell + BCa bootstrap posthoc
    res_gh = jasp.run_analysis(
        anova,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["contBinom", "facExperim"],
            "postHocTerms": [["contBinom", "facExperim"]],
            "postHocTypeStandard": True,
            "postHocTypeStandardEffectSize": True,
            "postHocTypeStandardBootstrap": True,
            "postHocTypeStandardBootstrapSamples": 30,
            "postHocTypeDunnet": True,
            "postHocTypeGames": True,
            "postHocConditionalTable": True,
            "postHocSignificanceFlag": True,
        },
    )
    jt.assert_valid_document(res_gh.document)
    assert _node(res_gh.document, "posthoc/dunnett_contBinom") is not None
    assert _node(res_gh.document, "posthoc/dunnett_facExperim") is not None
    assert _node(res_gh.document, "posthoc/games_howell_contBinom") is not None
    assert _node(res_gh.document, "posthoc/games_howell_facExperim") is not None
    assert _node(res_gh.document, "posthoc/cond_contBinom_facExperim_contBinom") is not None

    # 3. Auto MCMC RM Bayesian (10k BMA + 1k SMI + QQ CrI bars)
    res_auto = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "RM1", "levels": ["L1", "L2"]}],
            "repeatedMeasuresCells": ["contNormal", "contGamma"],
            "posteriorEstimates": True,
            "criTable": True,
            "qqPlot": True,
            "singleModelTerms": [["RM1"]],
            "singleModelCriTable": True,
            "singleModelQqPlot": True,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 1000,
            "samplingMethodMCMC": "auto",
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(res_auto.document)
    assert "lower" in json.dumps(_node(res_auto.document, "plots/qq_residuals").spec)
    assert "lower" in json.dumps(_node(res_auto.document, "plots/single_model_qq").spec)


def test_real_qml_wrapped_custom_contrasts_on_encoded_dataset(tmp_path: Path) -> None:
    """Verify QML ContrastsList `{value: {types: ['nominal'], value: [token]}}` unwraps on D11 data."""
    dbg = pl.read_csv(DEBUG_CSV, null_values=["NA", "NaN"])
    enc_ds, d2t = jt.make_encoded_dataset(dbg, tmp_path / "qml_contrasts")
    out = jasp.run_analysis(
        anova,
        enc_ds,
        {
            "dependent": {"types": ["scale"], "value": d2t["contNormal"]},
            "fixedFactors": {"types": ["nominal"], "value": [d2t["facExperim"]]},
            "contrasts": [
                {"variable": {"types": ["nominal"], "value": [d2t["facExperim"]]}, "contrast": "custom"}
            ],
            "customContrasts": [
                {
                    "value": {"types": ["nominal"], "value": [d2t["facExperim"]]},
                    "values": [
                        {"isContrast": False, "levels": ["control", "experimental"]},
                        {"isContrast": True, "name": "Exp vs Ctrl", "values": [-1, 1]},
                    ],
                }
            ],
            "contrastCi": True,
        },
    )
    jt.assert_valid_document(out.document)
    jt.assert_no_leaked_tokens(out.document)
    ctbl = next(n for n in out.document.nodes if "contrast" in n.id)
    assert len(ctbl.rows) >= 1


def test_qml_components_list_optionkey_dicts_anova_ancova_rm(tmp_path: Path) -> None:
    """Regression: Qt QML ComponentsList emits `{optionKey, types, value}` dicts for list fields."""
    dbg = _load_ds(tmp_path, "debug.csv")
    qml_dict = {"optionKey": "variable", "types": ["nominal"], "value": ["facGender"]}
    qml_empty = {"optionKey": "variable", "types": [], "value": []}

    out_anova = jasp.run_analysis(
        anova,
        dbg,
        {
            "dependent": {"types": ["scale"], "value": "contNormal"},
            "fixedFactors": {"types": ["nominal"], "value": ["facGender"]},
            "restrictedMarginalMeanTerms": qml_empty,
            "restrictedModelTerms": qml_dict,
            "restrictedModels": qml_empty,
            "customContrasts": qml_empty,
            "rainCloudAvailableFactors": qml_dict,
        },
    )
    jt.assert_valid_document(out_anova.document)
    assert len(_node(out_anova.document, "anova").rows) >= 1

    out_ancova = jasp.run_analysis(
        ancova,
        dbg,
        {
            "dependent": {"types": ["scale"], "value": "contNormal"},
            "fixedFactors": {"types": ["nominal"], "value": ["facGender"]},
            "covariates": {"types": ["scale"], "value": ["contGamma"]},
            "restrictedMarginalMeanTerms": qml_empty,
            "restrictedModelTerms": qml_dict,
            "rainCloudAvailableFactors": qml_dict,
        },
    )
    jt.assert_valid_document(out_ancova.document)
    assert len(_node(out_ancova.document, "anova").rows) >= 1

    rm_ds = _load_ds(tmp_path, "AnovaRepeatedMeasures.csv")
    out_rm = jasp.run_analysis(
        anova_repeated_measures,
        rm_ds,
        {
            "repeatedMeasuresFactors": [{"name": "RM Factor 1", "levels": ["Level 1", "Level 2"]}],
            "repeatedMeasuresCells": ["beerpos", "beerneg"],
            "restrictedMarginalMeanTerms": qml_empty,
            "restrictedModelTerms": qml_empty,
            "withinComponents": qml_empty,
            "betweenComponents": qml_empty,
            "postHocAvailableTerms": qml_empty,
            "friedmanAvailableFactors": qml_empty,
            "rainCloudAvailableFactors": qml_empty,
        },
    )
    jt.assert_valid_document(out_rm.document)
    assert len(out_rm.document.nodes) >= 1
