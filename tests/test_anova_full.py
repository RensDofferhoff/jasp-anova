"""Comprehensive 4-layer test suite for `jaspAnovaNeo` (all 7 Classical + Bayesian analyses)."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp.cache import LocalDiskCas
from jasp.worker import execute_work_item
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
ORACLE_JSON = FIXTURES_DIR / "classic_anova_oracle.json"
DEBUG_CSV = FIXTURES_DIR / "debug.csv"


def _node_by_id(doc: jasp.ResultDocument, node_id: str) -> Any:
    for n in doc.nodes:
        if n.id == node_id:
            return n
    raise KeyError(f"Node '{node_id}' not found in {[n.id for n in doc.nodes]}")


def _nodes_prefix(doc: jasp.ResultDocument, prefix: str) -> list[Any]:
    return [n for n in doc.nodes if n.id.startswith(prefix)]


def _debug_dataset(tmp_path: Path) -> jasp.Dataset:
    df = pl.read_csv(DEBUG_CSV)
    return jasp.Dataset.from_polars(df, tmp_path / "debug.arrow", dataset_id="debug")


def _num_or_none(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _assert_close_opt(got: Any, want: Any, *, rel: float = 1e-5, abs_tol: float = 1e-7, msg: str = "") -> None:
    g = _num_or_none(got)
    w = _num_or_none(want)
    if w is None:
        assert g is None, f"{msg}: expected None, got {g!r}"
    else:
        assert g is not None, f"{msg}: expected {w!r}, got None"
        assert g == pytest.approx(w, rel=rel, abs=abs_tol), f"{msg}: got {g}, want {w}"


# ── Layer 0: Module Manifest, Description.qml, & Strict QML Contract ─────────


def test_layer0_module_contract_and_qml_options() -> None:
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected QML/manifest warnings: {warnings}"
    assert set(MODULE.analyses.keys()) == {
        "Anova",
        "Ancova",
        "AnovaRepeatedMeasures",
        "Manova",
        "AnovaBayesian",
        "AnovaRepeatedMeasuresBayesian",
        "AncovaBayesian",
    }
    discovered = jasp.discover_modules()
    assert "jaspAnovaNeo" in discovered


# ── Layer 1: 10-Case Classic JASP MCP Oracle Parity Across All 7 Analyses ──────


def test_layer1_classic_oracle_parity_all_10_cases(tmp_path: Path) -> None:
    oracle = json.loads(ORACLE_JSON.read_text(encoding="utf-8"))
    ds = _debug_dataset(tmp_path)

    def run_case(cname: str) -> tuple[dict[str, Any], jasp.testing.TestRunResult]:
        cobj = oracle["cases"][cname]
        fn = MODULE.analyses[cobj["analysis"]]
        res = jasp.run_analysis(fn, ds, cobj["options"])
        jt.assert_valid_document(res.document)
        # Strict RFC 8259 JSON check (no NaN/Inf)
        json.dumps(res.document.model_dump(mode="json", exclude_none=True), allow_nan=False)
        return cobj, res

    # 1. anova_oneway_full
    c1, r1 = run_case("anova_oneway_full")
    ct1 = c1["tables"]
    nt_anova = _node_by_id(r1.document, "anova").rows
    co_anova = ct1["anovaContainer/collection/anovaContainer_anovaTable"]["rows"]
    assert len(nt_anova) == len(co_anova)
    for i, co in enumerate(co_anova):
        nt = nt_anova[i]
        _assert_close_opt(nt["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"1w SS[{i}]")
        _assert_close_opt(nt["df"], co["Df"], rel=1e-5, msg=f"1w df[{i}]")
        _assert_close_opt(nt["mean_sq"], co["Mean Sq"], rel=1e-5, msg=f"1w MS[{i}]")
        _assert_close_opt(nt["f_val"], co.get("F value"), rel=1e-5, msg=f"1w F[{i}]")
        _assert_close_opt(nt["p"], co.get("Pr(>F)"), rel=1e-5, msg=f"1w p[{i}]")
        _assert_close_opt(nt["mpr"], co.get("vovkSellke"), rel=1e-5, msg=f"1w MPR[{i}]")
        _assert_close_opt(nt["eta"], co.get("eta"), rel=1e-6, msg=f"1w eta[{i}]")
        _assert_close_opt(nt["partial_eta"], co.get("partialEta"), rel=1e-6, msg=f"1w pEta[{i}]")
        _assert_close_opt(nt["omega"], co.get("omega"), rel=1e-6, msg=f"1w omega[{i}]")

    nt_lev = _node_by_id(r1.document, "assumptions/levene").rows[0]
    co_lev = ct1["anovaContainer/collection/anovaContainer_assumptionsContainer/collection/anovaContainer_assumptionsContainer_leveneTable"]["rows"][0]
    _assert_close_opt(nt_lev["f_val"], co_lev["F"], rel=1e-6, msg="1w levene F")
    _assert_close_opt(nt_lev["df1"], co_lev["df1"], rel=1e-6, msg="1w levene df1")
    _assert_close_opt(nt_lev["df2"], co_lev["df2"], rel=1e-6, msg="1w levene df2")
    _assert_close_opt(nt_lev["p"], co_lev["p"], rel=1e-6, msg="1w levene p")

    nt_con = _node_by_id(r1.document, "contrasts/simple_facFive").rows
    co_con = ct1["anovaContainer/collection/anovaContainer_contrastContainer/collection/anovaContainer_contrastContainer_simpleContrast_facFive/collection/anovaContainer_contrastContainer_simpleContrast_facFive_contrastTable"]["rows"]
    assert len(nt_con) == len(co_con)
    for i, co in enumerate(co_con):
        _assert_close_opt(nt_con[i]["estimate"], co["estimate"], rel=1e-6, msg=f"1w contrast est[{i}]")
        _assert_close_opt(nt_con[i]["se"], co["SE"], rel=1e-6, msg=f"1w contrast SE[{i}]")
        _assert_close_opt(nt_con[i]["t_ratio"], co["t.ratio"], rel=1e-6, msg=f"1w contrast t[{i}]")
        _assert_close_opt(nt_con[i]["p"], co["p.value"], rel=1e-6, msg=f"1w contrast p[{i}]")

    nt_desc = _node_by_id(r1.document, "descriptives").rows
    co_desc = ct1["anovaContainer/collection/anovaContainer_descriptivesContainer/collection/anovaContainer_descriptivesContainer_tableDescriptives"]["rows"]
    assert len(nt_desc) == len(co_desc)
    for i, co in enumerate(co_desc):
        assert nt_desc[i]["n"] == co["N"]
        _assert_close_opt(nt_desc[i]["mean"], co["Mean"], rel=1e-6, msg=f"1w desc mean[{i}]")
        _assert_close_opt(nt_desc[i]["sd"], co["SD"], rel=1e-6, msg=f"1w desc SD[{i}]")
        _assert_close_opt(nt_desc[i]["se"], co["SE"], rel=1e-6, msg=f"1w desc SE[{i}]")
        _assert_close_opt(nt_desc[i]["cv"], co["coefOfVariation"], rel=1e-6, msg=f"1w desc CV[{i}]")

    nt_kw = _node_by_id(r1.document, "kruskal").rows[0]
    co_kw = ct1["anovaContainer/collection/anovaContainer_kruskalContainer/collection/anovaContainer_kruskalContainer_kruskalTable"]["rows"][0]
    _assert_close_opt(nt_kw["statistic"], co_kw["statistic"], rel=1e-6, msg="1w KW H")
    assert nt_kw["df"] == co_kw["df"]
    _assert_close_opt(nt_kw["p"], co_kw["p"], rel=1e-6, msg="1w KW p")

    nt_mm = _node_by_id(r1.document, "marginal_means/facFive").rows
    co_mm = ct1["anovaContainer/collection/anovaContainer_marginalMeansContainer/collection/anovaContainer_marginalMeansContainer_facFive"]["rows"]
    assert len(nt_mm) == len(co_mm)
    for i, co in enumerate(co_mm):
        _assert_close_opt(nt_mm[i]["lsmean"], co["lsmean"], rel=1e-6, msg=f"1w MM[{i}]")
        _assert_close_opt(nt_mm[i]["se"], co["SE"], rel=1e-6, msg=f"1w MM SE[{i}]")
        _assert_close_opt(nt_mm[i]["ci_lo"], co["lower.CL"], rel=1e-6, msg=f"1w MM lo[{i}]")
        _assert_close_opt(nt_mm[i]["ci_hi"], co["upper.CL"], rel=1e-6, msg=f"1w MM hi[{i}]")

    nt_ph = _node_by_id(r1.document, "posthoc/facFive").rows
    co_ph = ct1["anovaContainer/collection/anovaContainer_postHocContainer/collection/anovaContainer_postHocContainer_postHocStandardContainer/collection/anovaContainer_postHocContainer_postHocStandardContainer_facFive1"]["rows"]
    assert len(nt_ph) == len(co_ph)
    for i, co in enumerate(co_ph):
        _assert_close_opt(nt_ph[i]["estimate"], co["estimate"], rel=1e-6, msg=f"1w PH est[{i}]")
        _assert_close_opt(nt_ph[i]["se"], co["SE"], rel=1e-6, msg=f"1w PH SE[{i}]")
        _assert_close_opt(nt_ph[i]["t_ratio"], co["t.ratio"], rel=1e-6, msg=f"1w PH t[{i}]")
        _assert_close_opt(nt_ph[i]["p_tukey"], co["tukey"], rel=1e-5, msg=f"1w PH tukey[{i}]")
        _assert_close_opt(nt_ph[i]["p_bonf"], co["bonferroni"], rel=1e-6, msg=f"1w PH bonf[{i}]")
        _assert_close_opt(nt_ph[i]["p_holm"], co["holm"], rel=1e-6, msg=f"1w PH holm[{i}]")
        _assert_close_opt(nt_ph[i]["ci_lo"], co["lower.CL"], rel=1e-5, msg=f"1w PH lo[{i}]")
        _assert_close_opt(nt_ph[i]["ci_hi"], co["upper.CL"], rel=1e-5, msg=f"1w PH hi[{i}]")

    # 2. anova_factorial_type2
    c2, r2 = run_case("anova_factorial_type2")
    ct2 = c2["tables"]
    nt2 = _node_by_id(r2.document, "anova").rows
    co2 = ct2["anovaContainer/collection/anovaContainer_anovaTable"]["rows"]
    assert len(nt2) == len(co2)
    for i, co in enumerate(co2):
        _assert_close_opt(nt2[i]["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"t2 SS[{i}]")
        _assert_close_opt(nt2[i]["f_val"], co.get("F value"), rel=1e-6, msg=f"t2 F[{i}]")
        _assert_close_opt(nt2[i]["p"], co.get("Pr(>F)"), rel=1e-6, msg=f"t2 p[{i}]")
        _assert_close_opt(nt2[i]["eta"], co.get("eta"), rel=1e-6, msg=f"t2 eta[{i}]")
        _assert_close_opt(nt2[i]["partial_eta"], co.get("partialEta"), rel=1e-6, msg=f"t2 pEta[{i}]")
        _assert_close_opt(nt2[i]["omega"], co.get("omega"), rel=1e-6, msg=f"t2 omega[{i}]")

    nt2_se = _node_by_id(r2.document, "simple_effects").rows
    co2_se = ct2["anovaContainer/collection/anovaContainer_simpleEffectsContainer/collection/anovaContainer_simpleEffectsContainer_simpleEffectsTable"]["rows"]
    assert len(nt2_se) == len(co2_se)
    for i, co in enumerate(co2_se):
        _assert_close_opt(nt2_se[i]["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"SE SS[{i}]")
        _assert_close_opt(nt2_se[i]["f_val"], co["F value"], rel=1e-6, msg=f"SE F[{i}]")
        _assert_close_opt(nt2_se[i]["p"], co["Pr(>F)"], rel=1e-6, msg=f"SE p[{i}]")

    # 3. ancova_factorial
    c3, r3 = run_case("ancova_factorial")
    ct3 = c3["tables"]
    nt3 = _node_by_id(r3.document, "anova").rows
    co3 = ct3["anovaContainer/collection/anovaContainer_anovaTable"]["rows"]
    assert len(nt3) == len(co3)
    for i, co in enumerate(co3):
        _assert_close_opt(nt3[i]["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"anc SS[{i}]")
        _assert_close_opt(nt3[i]["f_val"], co.get("F value"), rel=1e-6, msg=f"anc F[{i}]")
        _assert_close_opt(nt3[i]["p"], co.get("Pr(>F)"), rel=1e-6, msg=f"anc p[{i}]")
        _assert_close_opt(nt3[i]["partial_eta"], co.get("partialEta"), rel=1e-6, msg=f"anc pEta[{i}]")

    nt3_lv = _node_by_id(r3.document, "assumptions/levene").rows[0]
    co3_lv = ct3["anovaContainer/collection/anovaContainer_assumptionsContainer/collection/anovaContainer_assumptionsContainer_leveneTable"]["rows"][0]
    _assert_close_opt(nt3_lv["f_val"], co3_lv["F"], rel=1e-6, msg="anc levene F")
    _assert_close_opt(nt3_lv["p"], co3_lv["p"], rel=1e-6, msg="anc levene p")

    nt3_mm = _node_by_id(r3.document, "marginal_means/facExperim").rows
    co3_mm = ct3["anovaContainer/collection/anovaContainer_marginalMeansContainer/collection/anovaContainer_marginalMeansContainer_facExperim"]["rows"]
    for i, co in enumerate(co3_mm):
        _assert_close_opt(nt3_mm[i]["lsmean"], co["lsmean"], rel=1e-6, msg=f"anc MM[{i}]")
        _assert_close_opt(nt3_mm[i]["se"], co["SE"], rel=1e-6, msg=f"anc MM SE[{i}]")

    nt3_ph = _node_by_id(r3.document, "posthoc/facExperim").rows
    co3_ph = ct3["anovaContainer/collection/anovaContainer_postHocContainer/collection/anovaContainer_postHocContainer_postHocStandardContainer/collection/anovaContainer_postHocContainer_postHocStandardContainer_facExperim1"]["rows"]
    _assert_close_opt(nt3_ph[0]["estimate"], co3_ph[0]["estimate"], rel=1e-6, msg="anc PH est")
    _assert_close_opt(nt3_ph[0]["se"], co3_ph[0]["SE"], rel=1e-6, msg="anc PH SE")
    _assert_close_opt(nt3_ph[0]["p_tukey"], co3_ph[0]["tukey"], rel=1e-5, msg="anc PH tukey")

    # 4. rm_anova_mixed
    c4, r4 = run_case("rm_anova_mixed")
    ct4 = c4["tables"]
    nt4_w = _node_by_id(r4.document, "within").rows
    co4_w = ct4["rmAnovaContainer/collection/rmAnovaContainer_withinAnovaTable"]["rows"]
    assert len(nt4_w) == len(co4_w)
    for i, co in enumerate(co4_w):
        _assert_close_opt(nt4_w[i]["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"RM w SS[{i}]")
        _assert_close_opt(nt4_w[i]["df"], co["num Df"], rel=1e-5, msg=f"RM w df[{i}]")
        _assert_close_opt(nt4_w[i]["mean_sq"], co["Mean Sq"], rel=1e-5, msg=f"RM w MS[{i}]")
        _assert_close_opt(nt4_w[i]["f_val"], co.get("F value"), rel=1e-5, msg=f"RM w F[{i}]")
        _assert_close_opt(nt4_w[i]["p"], co.get("p"), rel=1e-5, msg=f"RM w p[{i}]")
        _assert_close_opt(nt4_w[i]["eta"], co.get("eta"), rel=1e-6, msg=f"RM w eta[{i}]")
        _assert_close_opt(nt4_w[i]["partial_eta"], co.get("partialEta"), rel=1e-6, msg=f"RM w pEta[{i}]")
        _assert_close_opt(nt4_w[i]["gen_eta"], co.get("genEta"), rel=1e-6, msg=f"RM w genEta[{i}]")
        _assert_close_opt(nt4_w[i]["omega"], co.get("omega"), rel=1e-6, msg=f"RM w omega[{i}]")

    nt4_b = _node_by_id(r4.document, "between").rows
    co4_b = ct4["rmAnovaContainer/collection/rmAnovaContainer_betweenTable"]["rows"]
    for i, co in enumerate(co4_b):
        _assert_close_opt(nt4_b[i]["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"RM b SS[{i}]")
        _assert_close_opt(nt4_b[i]["f_val"], co.get("F value"), rel=1e-6, msg=f"RM b F[{i}]")
        _assert_close_opt(nt4_b[i]["p"], co.get("Pr(>F)"), rel=1e-6, msg=f"RM b p[{i}]")
        _assert_close_opt(nt4_b[i]["gen_eta"], co.get("genEta"), rel=1e-6, msg=f"RM b genEta[{i}]")

    nt4_s = _node_by_id(r4.document, "assumptions/sphericity").rows[0]
    co4_s = ct4["rmAnovaContainer/collection/rmAnovaContainer_assumptionsContainer/collection/rmAnovaContainer_assumptionsContainer_sphericityTable"]["rows"][0]
    _assert_close_opt(nt4_s["mauchly_w"], co4_s["Test statistic"], rel=1e-6, msg="RM Mauchly W")
    _assert_close_opt(nt4_s["approx_chi"], co4_s["approxChi"], rel=1e-5, msg="RM approxChi")
    _assert_close_opt(nt4_s["p"], co4_s["p-value"], rel=1e-6, msg="RM sph p")
    _assert_close_opt(nt4_s["gg_eps"], co4_s["GG eps"], rel=1e-6, msg="RM GG eps")
    _assert_close_opt(nt4_s["hf_eps"], co4_s["HF eps"], rel=1e-6, msg="RM HF eps")
    _assert_close_opt(nt4_s["lb_eps"], co4_s["LB"], rel=1e-6, msg="RM LB eps")

    nt4_lv = _node_by_id(r4.document, "assumptions/levene").rows
    co4_lv = ct4["rmAnovaContainer/collection/rmAnovaContainer_assumptionsContainer/collection/rmAnovaContainer_assumptionsContainer_rmAnovaLevenesTable"]["rows"]
    for i, co in enumerate(co4_lv):
        _assert_close_opt(nt4_lv[i]["f_val"], co["F"], rel=1e-6, msg=f"RM lev F[{i}]")
        _assert_close_opt(nt4_lv[i]["p"], co["p"], rel=1e-6, msg=f"RM lev p[{i}]")

    nt4_ph = _node_by_id(r4.document, "posthoc/RM_Factor_1").rows
    co4_ph = ct4["rmAnovaContainer/collection/rmAnovaContainer_postHocStandardContainer/collection/rmAnovaContainer_postHocStandardContainer_RM Factor 11"]["rows"]
    for i, co in enumerate(co4_ph):
        _assert_close_opt(nt4_ph[i]["estimate"], co["estimate"], rel=1e-6, msg=f"RM PH est[{i}]")
        _assert_close_opt(nt4_ph[i]["se"], co["SE"], rel=1e-6, msg=f"RM PH SE[{i}]")
        _assert_close_opt(nt4_ph[i]["t_ratio"], co["t.ratio"], rel=1e-6, msg=f"RM PH t[{i}]")
        _assert_close_opt(nt4_ph[i]["p_holm"], co["holm"], rel=1e-6, msg=f"RM PH holm[{i}]")

    # 5. rm_anova_friedman
    c5, r5 = run_case("rm_anova_friedman")
    ct5 = c5["tables"]
    nt5_w = _node_by_id(r5.document, "within").rows
    co5_w = ct5["rmAnovaContainer/collection/rmAnovaContainer_withinAnovaTable"]["rows"]
    assert len(nt5_w) == len(co5_w)
    _assert_close_opt(nt5_w[0]["f_val"], co5_w[0]["F value"], rel=1e-6, msg="RM 1w F")
    _assert_close_opt(nt5_w[1]["p"], co5_w[1]["p"], rel=1e-6, msg="RM 1w GG p")

    # 6. manova_factorial
    c6, r6 = run_case("manova_factorial")
    ct6 = c6["tables"]
    for tt in ("Pillai", "Wilks", "Hotelling-Lawley", "Roy"):
        nt6 = _node_by_id(r6.document, f"manova/{tt}").rows
        co6 = ct6[f"manovaContainer/collection/manovaContainer_{tt}"]["rows"]
        assert len(nt6) == len(co6)
        for i, co in enumerate(co6):
            _assert_close_opt(nt6[i]["test_stat"], co.get("testStat"), rel=1e-6, msg=f"MANOVA {tt} stat[{i}]")
            _assert_close_opt(nt6[i]["app_f"], co.get("appF"), rel=1e-6, msg=f"MANOVA {tt} F[{i}]")
            _assert_close_opt(nt6[i]["p"], co.get("p"), rel=1e-6, msg=f"MANOVA {tt} p[{i}]")
    for dv in ("contNormal", "contGamma", "contcor1"):
        nt6u = _node_by_id(r6.document, f"anova/{dv}").rows
        co6u = ct6[f"anovaContainer/collection/anovaContainer_ Response {dv}"]["rows"]
        assert len(nt6u) == len(co6u)
        for i, co in enumerate(co6u):
            _assert_close_opt(nt6u[i]["sum_sq"], co["Sum Sq"], rel=1e-6, msg=f"MANOVA uni {dv} SS[{i}]")
            _assert_close_opt(nt6u[i]["f_val"], co.get("F value"), rel=1e-6, msg=f"MANOVA uni {dv} F[{i}]")

    # 7. manova_assumptions
    c7, r7 = run_case("manova_assumptions")
    ct7 = c7["tables"]
    nt7_bm = _node_by_id(r7.document, "assumptions/boxm").rows[0]
    co7_bm = ct7["assumptionsContainer/collection/assumptionsContainer_boxMTable"]["rows"][0]
    _assert_close_opt(nt7_bm["chi_sq"], co7_bm["ChiSq"], rel=1e-6, msg="Box M chi_sq")
    assert nt7_bm["df"] == int(co7_bm["df"])
    _assert_close_opt(nt7_bm["p"], co7_bm["p"], rel=1e-6, msg="Box M p")

    nt7_sh = _node_by_id(r7.document, "assumptions/shapiro").rows[0]
    co7_sh = ct7["assumptionsContainer/collection/assumptionsContainer_shapiroTable"]["rows"][0]
    _assert_close_opt(nt7_sh["w"], co7_sh["W"], rel=1e-6, msg="MV Shapiro W")
    _assert_close_opt(nt7_sh["p"], co7_sh["p"], rel=1e-6, msg="MV Shapiro p")

    # 8. bayes_anova_factorial
    c8, r8 = run_case("bayes_anova_factorial")
    ct8 = c8["tables"]
    nt8_mc = _node_by_id(r8.document, "model_comparison").rows
    co8_mc = ct8["tableModelComparison"]["rows"]
    assert len(nt8_mc) == len(co8_mc)
    for i, co in enumerate(co8_mc):
        assert nt8_mc[i]["model"].replace("\u2009", " ") == co["Models"].replace("\u2009", " ")
        _assert_close_opt(nt8_mc[i]["p_m"], co["P(M)"], rel=1e-6, msg=f"BANOVA P(M)[{i}]")
        _assert_close_opt(nt8_mc[i]["p_m_data"], co["P(M|data)"], rel=1e-2, msg=f"BANOVA P(M|data)[{i}]")
        _assert_close_opt(nt8_mc[i]["bf_m"], co["BFM"], rel=2e-2, msg=f"BANOVA BFM[{i}]")
        _assert_close_opt(nt8_mc[i]["bf"], co["BF10"], rel=1e-2, msg=f"BANOVA BF10[{i}]")

    nt8_ef = _node_by_id(r8.document, "analysis_of_effects").rows
    co8_ef = ct8["tableEffects"]["rows"]
    assert len(nt8_ef) == len(co8_ef)
    for i, co in enumerate(co8_ef):
        _assert_close_opt(nt8_ef[i]["p_incl"], co["P(incl)"], rel=1e-6, msg=f"BANOVA eff P(incl)[{i}]")
        _assert_close_opt(nt8_ef[i]["p_excl"], co["P(excl)"], rel=1e-6, msg=f"BANOVA eff P(excl)[{i}]")
        _assert_close_opt(nt8_ef[i]["p_incl_data"], co["P(incl|data)"], rel=1e-2, msg=f"BANOVA eff P(incl|data)[{i}]")
        _assert_close_opt(nt8_ef[i]["bf_incl"], co["BFInclusion"], rel=2e-2, msg=f"BANOVA eff BFincl[{i}]")

    nt8_d = _node_by_id(r8.document, "descriptives").rows
    co8_d = ct8["descriptivesContainer/collection/descriptivesContainer_tableDescriptives"]["rows"]
    for i, co in enumerate(co8_d):
        _assert_close_opt(nt8_d[i]["mean"], co["Mean"], rel=1e-6, msg=f"BANOVA desc mean[{i}]")
        _assert_close_opt(nt8_d[i]["ci_lo"], co["Lower"], rel=1e-6, msg=f"BANOVA desc lo[{i}]")
        _assert_close_opt(nt8_d[i]["ci_hi"], co["Upper"], rel=1e-6, msg=f"BANOVA desc hi[{i}]")

    # 9. bayes_rm_anova
    c9, r9 = run_case("bayes_rm_anova")
    ct9 = c9["tables"]
    nt9_mc = _node_by_id(r9.document, "model_comparison").rows
    co9_mc = ct9["tableModelComparison"]["rows"]
    assert len(nt9_mc) == len(co9_mc)
    for i, co in enumerate(co9_mc):
        _assert_close_opt(nt9_mc[i]["p_m_data"], co["P(M|data)"], rel=5e-2, abs_tol=1e-2, msg=f"BRM P(M|data)[{i}]")
        _assert_close_opt(nt9_mc[i]["bf_m"], co["BFM"], rel=8e-2, msg=f"BRM BFM[{i}]")
        _assert_close_opt(nt9_mc[i]["bf"], co["BF10"], rel=5e-2, abs_tol=1e-2, msg=f"BRM BF10[{i}]")
    nt9_ef = _node_by_id(r9.document, "analysis_of_effects").rows[0]
    co9_ef = ct9["tableEffects"]["rows"][0]
    _assert_close_opt(nt9_ef["bf_incl"], co9_ef["BFInclusion"], rel=8e-2, msg="BRM BFincl")

    # 10. bayes_ancova
    c10, r10 = run_case("bayes_ancova")
    ct10 = c10["tables"]
    nt10_mc = _node_by_id(r10.document, "model_comparison").rows
    co10_mc = ct10["tableModelComparison"]["rows"]
    assert len(nt10_mc) == len(co10_mc)
    for i, co in enumerate(co10_mc):
        _assert_close_opt(nt10_mc[i]["p_m_data"], co["P(M|data)"], rel=5e-2, abs_tol=1e-2, msg=f"BANCOVA P(M|data)[{i}]")
        _assert_close_opt(nt10_mc[i]["bf"], co["BF10"], rel=5e-2, abs_tol=1e-2, msg=f"BANCOVA BF10[{i}]")
    nt10_ef = _node_by_id(r10.document, "analysis_of_effects").rows
    co10_ef = ct10["tableEffects"]["rows"]
    for i, co in enumerate(co10_ef):
        _assert_close_opt(nt10_ef[i]["bf_incl"], co["BFInclusion"], rel=5e-2, msg=f"BANCOVA eff BFincl[{i}]")


# ── Layer 2: Step DAG & Warm CAS Cache Hit Assertions ────────────────────────


def test_layer2_cas_cache_hits_classical_and_bayesian(tmp_path: Path) -> None:
    ds = _debug_dataset(tmp_path)
    cas = LocalDiskCas(tmp_path / "cas")

    # A. Classical ANOVA: toggling display / CI / MPR / descriptives hits CAS
    a_opts1 = {
        "dependent": "contNormal",
        "fixedFactors": ["facExperim", "facGender"],
        "homogeneityTests": True,
        "effectSizeEstimates": False,
        "vovkSellke": False,
        "postHocTerms": ["facExperim"],
        "marginalMeanTerms": ["facGender"],
    }
    a_cold = jasp.run_analysis(anova, ds, a_opts1, cache=cas, cas_threshold_ms=0)
    assert a_cold.stats.misses_persisted >= 3

    a_warm = jasp.run_analysis(
        anova,
        ds,
        {
            **a_opts1,
            "effectSizeEstimates": True,
            "effectSizePartialEtaSquared": True,
            "effectSizeOmegaSquared": True,
            "effectSizeCi": True,
            "effectSizeCiLevel": 90,
            "vovkSellke": True,
            "descriptives": True,
            "descriptivePlotHorizontalAxis": "facExperim",
            "descriptivePlotSeparateLines": "facGender",
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    assert a_warm.stats.hits >= 3
    assert a_warm.stats.misses_persisted == 0

    # B. Bayesian ANOVA: toggling BF10->BF01, nullModelTop, allModels, betaBinomial hits CAS!
    b_opts1 = {
        "dependent": "contNormal",
        "fixedFactors": ["facExperim", "facGender"],
        "effects": True,
        "effectsType": "matchedModels",
        "bayesFactorType": "BF10",
        "samplingMethodNumericAccuracy": "manual",
        "samplesNumericAccuracy": 1000,
        "setSeed": True,
        "seed": 42,
        "posteriorEstimates": True,
        "criTable": True,
        "rsqPlot": True,
        "modelAveragedPosteriorPlot": True,
        "qqPlot": True,
        "postHocTerms": ["facExperim"],
    }
    b_cold = jasp.run_analysis(anova_bayesian, ds, b_opts1, cache=cas, cas_threshold_ms=0)
    assert b_cold.stats.misses_persisted >= 5

    b_warm = jasp.run_analysis(
        anova_bayesian,
        ds,
        {
            **b_opts1,
            "bayesFactorType": "BF01",
            "bayesFactorOrder": "nullModelTop",
            "effectsType": "allModels",
            "modelPrior": "betaBinomial",
            "betaBinomialParameterA": 1.0,
            "betaBinomialParameterB": 2.0,
            "hideNuisanceParameters": False,
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    assert b_warm.stats.hits >= 5
    assert b_warm.stats.misses_persisted == 0


def test_step_boundary_cas_invariants(tmp_path: Path) -> None:
    ds = _debug_dataset(tmp_path)
    cas = LocalDiskCas(tmp_path / "cas_boundaries")

    # 1. Classical ANOVA: reorder postHoc/MM/KW + toggle CI/correction/Levene hits cache
    a1 = {
        "dependent": "contNormal",
        "fixedFactors": ["facExperim", "facGender"],
        "postHocTerms": ["facExperim", "facGender"],
        "marginalMeanTerms": ["facExperim", "facGender"],
        "kruskalWallisFactors": ["facExperim", "facGender"],
        "contrasts": [{"variable": "facExperim", "contrast": "simple"}],
        "homogeneityTests": False,
        "postHocCiLevel": 0.95,
        "contrastCiLevel": 0.95,
        "marginalMeanCiCorrection": "none",
    }
    ra1 = jasp.run_analysis(anova, ds, a1, cache=cas, cas_threshold_ms=0)
    assert ra1.stats.misses_persisted >= 6

    ra2 = jasp.run_analysis(
        anova,
        ds,
        {
            **a1,
            "postHocTerms": ["facGender", "facExperim"],
            "marginalMeanTerms": ["facGender", "facExperim"],
            "kruskalWallisFactors": ["facGender", "facExperim"],
            "postHocCiLevel": 0.90,
            "contrastCiLevel": 0.90,
            "marginalMeanCiCorrection": "bonferroni",
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    assert ra2.stats.misses_persisted == 0
    assert ra2.stats.hits >= 6

    # Adding Levene only computes the Levene step (core stays cached)
    ra3 = jasp.run_analysis(anova, ds, {**a1, "homogeneityTests": True}, cache=cas, cas_threshold_ms=0)
    assert ra3.stats.hits >= 6
    assert ra3.stats.misses_persisted == 1

    # Adding one new postHoc interaction term recomputes only that term
    ra4 = jasp.run_analysis(
        anova,
        ds,
        {**a1, "homogeneityTests": True, "postHocTerms": ["facExperim", "facGender", ["facExperim", "facGender"]]},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert ra4.stats.hits >= 7
    assert ra4.stats.misses_persisted == 1

    # 2. RM ANOVA: no nested @jasp.step inside bootstrap loop + reorder/CI/Levene hits cache
    rm1 = {
        "repeatedMeasuresFactors": [{"name": "RM", "levels": ["L1", "L2"]}],
        "repeatedMeasuresCells": ["contNormal", "contGamma"],
        "betweenSubjectFactors": ["facExperim", "facGender"],
        "marginalMeanTerms": ["RM", "facGender"],
        "marginalMeanBootstrap": True,
        "marginalMeanBootstrapSamples": 10,
        "postHocTerms": ["RM", "facGender"],
        "simpleMainEffectFactor": "RM",
        "simpleMainEffectModeratorFactorOne": "facGender",
        "homogeneityTests": False,
    }
    rrm1 = jasp.run_analysis(anova_repeated_measures, ds, rm1, cache=cas, cas_threshold_ms=0)
    # Only core + boot + 2 mm + 2 ph + 1 simple_effects = 7 steps (NOT 10+ nested bootstrap core calls!)
    assert rrm1.stats.misses_persisted == 7

    rrm2 = jasp.run_analysis(
        anova_repeated_measures,
        ds,
        {
            **rm1,
            "marginalMeanTerms": ["facGender", "RM"],
            "postHocTerms": ["facGender", "RM"],
            "marginalMeanCiCorrection": "bonferroni",
            "postHocCiLevel": 0.90,
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    assert rrm2.stats.misses_persisted == 0
    assert rrm2.stats.hits == 7

    rrm3 = jasp.run_analysis(
        anova_repeated_measures,
        ds,
        {**rm1, "homogeneityTests": True},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert rrm3.stats.hits == 7
    assert rrm3.stats.misses_persisted == 1  # only _rm_levene_step

    # 3. MANOVA: toggling Box's M and Shapiro-Wilk reuses cached fit
    mv1 = {
        "dependent": ["contNormal", "contGamma"],
        "fixedFactors": ["facExperim"],
        "boxMTest": False,
        "shapiroTest": False,
    }
    rmv1 = jasp.run_analysis(manova, ds, mv1, cache=cas, cas_threshold_ms=0)
    assert rmv1.stats.misses_persisted == 1
    rmv2 = jasp.run_analysis(manova, ds, {**mv1, "boxMTest": True, "shapiroTest": True}, cache=cas, cas_threshold_ms=0)
    assert rmv2.stats.hits == 1
    assert rmv2.stats.misses_persisted == 2

    # 4. Order Restrictions: rename/reorder/display flags hit cache on models & bootstrap
    or1 = {
        "dependent": "contNormal",
        "fixedFactors": ["facFive"],
        "restrictedModels": [
            {"name": "Model 1", "syntax": "facFive1 > facFive2", "summary": True, "marginalMean": False},
            {"name": "Model 2", "syntax": "facFive2 > facFive3", "summary": False, "marginalMean": False},
        ],
        "restrictedModelComparison": "unconstrained",
        "restrictedModelComparisonReference": "Model 1",
    }
    ror1 = jasp.run_analysis(anova, ds, or1, cache=cas, cas_threshold_ms=0)
    assert ror1.stats.misses_persisted >= 4
    ror2 = jasp.run_analysis(
        anova,
        ds,
        {
            **or1,
            "restrictedModels": [
                {"name": "H2_renamed", "syntax": "facFive2 > facFive3", "summary": True, "marginalMean": False},
                {"name": "H1_renamed", "syntax": "facFive1 > facFive2", "summary": False, "marginalMean": False},
            ],
            "restrictedModelComparison": "none",
            "restrictedModelComparisonReference": "H2_renamed",
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    assert ror2.stats.misses_persisted == 0
    assert ror2.stats.hits >= 4

    # 5. Bayesian ANOVA: reordering fixedFactors + changing disabled seed (setSeed=False) hits 100% cache
    ba1 = {
        "dependent": "contNormal",
        "fixedFactors": ["facExperim", "facGender"],
        "samplingMethodNumericAccuracy": "manual",
        "samplesNumericAccuracy": 500,
        "setSeed": False,
        "seed": 11,
    }
    rba1 = jasp.run_analysis(anova_bayesian, ds, ba1, cache=cas, cas_threshold_ms=0)
    assert rba1.stats.misses_persisted >= 3
    rba2 = jasp.run_analysis(
        anova_bayesian,
        ds,
        {**ba1, "fixedFactors": ["facGender", "facExperim"], "seed": 999},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert rba2.stats.misses_persisted == 0
    assert rba2.stats.hits >= 3

    # 6. Bayesian RM ANOVA: changing modelPrior hits 100% cache on fit_bayesian_rm_anova
    brm1 = {
        "repeatedMeasuresFactors": [{"name": "RM", "levels": ["L1", "L2"]}],
        "repeatedMeasuresCells": ["contNormal", "contGamma"],
        "betweenSubjectFactors": ["facGender"],
        "modelPrior": "uniform",
        "samplingMethodNumericAccuracy": "manual",
        "samplesNumericAccuracy": 500,
        "setSeed": True,
        "seed": 5,
    }
    rbrm1 = jasp.run_analysis(anova_repeated_measures_bayesian, ds, brm1, cache=cas, cas_threshold_ms=0)
    assert rbrm1.stats.misses_persisted == 1
    rbrm2 = jasp.run_analysis(
        anova_repeated_measures_bayesian,
        ds,
        {**brm1, "modelPrior": "betaBinomial", "betaBinomialParameterA": 1.0, "betaBinomialParameterB": 3.0},
        cache=cas,
        cas_threshold_ms=0,
    )
    assert rbrm2.stats.hits == 1
    assert rbrm2.stats.misses_persisted == 0


# ── Layer 3: D11 _end Encoded Columns, Plots, Output Columns, & Worker E2E ───


def test_layer3_encoded_dataset_all_plots_output_columns_and_edge_cases(tmp_path: Path) -> None:
    raw_df = pl.read_csv(DEBUG_CSV)
    # Encoded dataset with spaces, Unicode Korean name, AND integer 0/1 nominal factor (contBinom)
    enc_df = pl.DataFrame(
        {
            "Score (Normal)": raw_df["contNormal"],
            "국어 점수": raw_df["contGamma"],
            "Cov (X+Y)": raw_df["contcor1"],
            "contBinom": raw_df["contBinom"],
            "Condition": raw_df["facExperim"],
            "Gender": raw_df["facGender"],
            "Group5": raw_df["facFive"],
        }
    )
    ds, tmap = jt.make_encoded_dataset(enc_df, tmp_path)

    tok_score = tmap["Score (Normal)"]
    tok_kor = tmap["국어 점수"]
    tok_cov = tmap["Cov (X+Y)"]
    tok_bin = tmap["contBinom"]
    tok_cond = tmap["Condition"]
    tok_gen = tmap["Gender"]
    tok_g5 = tmap["Group5"]

    # 1. Classical ANOVA with QML {types, value} envelopes, Dunnett, Games-Howell, CLD,
    #    conditional tables, all plot modes (incl. separate plots), and output columns
    qml_anova_opts = {
        "dependent": {"types": ["scale"], "value": tok_score},
        "fixedFactors": {"types": ["nominal", "nominal", "nominal"], "value": [tok_bin, tok_cond, tok_gen]},
        "descriptives": True,
        "effectSizeEstimates": True,
        "effectSizeEtaSquared": True,
        "effectSizePartialEtaSquared": True,
        "effectSizeOmegaSquared": True,
        "effectSizePartialOmegaSquared": True,
        "effectSizeCi": True,
        "effectSizeCiLevel": 95,
        "contrasts": [
            {"variable": [tok_bin], "contrast": "simple"},
            {"variable": [tok_cond], "contrast": "Helmert"},
        ],
        "contrastCi": True,
        "contrastEffectSize": True,
        "postHocTerms": {
            "types": ["nominal", ["nominal", "nominal"]],
            "value": [{"variable": [tok_bin]}, {"variable": [tok_bin, tok_cond]}],
        },
        "postHocTypeStandard": True,
        "postHocTypeStandardEffectSize": True,
        "postHocConditionalTable": True,
        "postHocLetterTable": True,
        "postHocSignificanceFlag": True,
        "postHocTypeDunnet": True,
        "postHocTypeGames": True,
        "postHocCi": True,
        "postHocCorrectionTukey": True,
        "postHocCorrectionScheffe": True,
        "postHocCorrectionBonferroni": True,
        "postHocCorrectionHolm": True,
        "postHocCorrectionSidak": True,
        "postHocCorrectionFdr": True,
        "kruskalWallisFactors": [tok_bin],
        "kruskalEffectSizeEstimates": True,
        "kruskalEta": True,
        "postHocTypeDunn": True,
        "descriptivePlotHorizontalAxis": tok_bin,
        "descriptivePlotSeparateLines": tok_cond,
        "descriptivePlotSeparatePlot": tok_gen,
        "descriptivePlotErrorBar": True,
        "barPlotHorizontalAxis": tok_bin,
        "barPlotSeparatePlots": tok_gen,
        "barPlotErrorBars": True,
        "rainCloudHorizontalAxis": tok_bin,
        "rainCloudSeparatePlots": tok_gen,
        "qqPlot": True,
        "qqPlotCi": True,
        "residualsSavedToData": True,
        "residualsSavedToDataColumn": "anova_resid",
        "residualsSavedToDataType": "student",
        "predictionsSavedToData": True,
        "predictionsSavedToDataColumn": "anova_pred",
    }
    res_a = jasp.run_analysis(anova, ds, qml_anova_opts)
    jt.assert_valid_document(res_a.document)
    jt.assert_no_leaked_tokens(res_a.document)

    # Check clean factor level labels on numeric 0/1 factor (never leaked hex token!)
    ph_main = next(
        n for n in res_a.document.nodes if n.type == "table" and n.title == "Post Hoc Comparisons - contBinom"
    )
    assert ph_main.rows[0]["contrast_a"] == "0"
    assert ph_main.rows[0]["contrast_b"] == "1"

    ph_int = next(
        n
        for n in res_a.document.nodes
        if n.type == "table" and n.title == "Post Hoc Comparisons - contBinom ✻ Condition"
    )
    assert all(r["contrast_a"] in {"0, control", "0, experimental", "1, control", "1, experimental"} for r in ph_int.rows)

    dn_tbl = next(n for n in res_a.document.nodes if n.type == "table" and n.title.startswith("Dunnett"))
    assert dn_tbl.rows[0]["comparison"] == "1 - 0"
    assert len(_nodes_prefix(res_a.document, "plots/descriptives")) == 2
    assert len(_nodes_prefix(res_a.document, "plots/bar")) == 2
    assert len(_nodes_prefix(res_a.document, "plots/raincloud")) == 2
    assert _node_by_id(res_a.document, "plots/qq") is not None
    assert len(res_a.data_outputs) == 2

    # Verify _row_id attached on raw-observation plots (qq and raincloud)
    qq_spec = _node_by_id(res_a.document, "plots/qq").spec
    rc_spec = _nodes_prefix(res_a.document, "plots/raincloud")[0].spec
    assert "_row_id" in json.dumps(qq_spec)
    assert "_row_id" in json.dumps(rc_spec)

    # 2. Classical ANCOVA on encoded dataset (incl. Factor-Covariate Independence Check)
    res_anc = jasp.run_analysis(
        ancova,
        ds,
        {
            "dependent": tok_score,
            "fixedFactors": [tok_cond, tok_gen],
            "covariates": [tok_cov],
            "factorCovariateIndependenceCheck": True,
            "marginalMeanTerms": [tok_cond],
            "marginalMeanComparedToZero": True,
            "descriptivePlotHorizontalAxis": tok_cond,
            "descriptivePlotErrorBar": True,
        },
    )
    jt.assert_valid_document(res_anc.document)
    jt.assert_no_leaked_tokens(res_anc.document)
    assert any(n.id.startswith("assumptions/independence_") for n in res_anc.document.nodes)

    # 3. Classical RM-ANOVA on encoded dataset (2 within x 1 between + Friedman + Conover + plots)
    res_rm = jasp.run_analysis(
        anova_repeated_measures,
        ds,
        {
            "repeatedMeasuresFactors": [{"name": "Measure", "levels": ["Normal", "Gamma", "Cov"]}],
            "repeatedMeasuresCells": [tok_score, tok_kor, tok_cov],
            "betweenSubjectFactors": [tok_cond],
            "sphericityTests": True,
            "sphericityCorrectionGreenhouseGeisser": True,
            "sphericityCorrectionHuynhFeldt": True,
            "homogeneityTests": True,
            "effectSizeEstimates": True,
            "effectSizePartialEtaSquared": True,
            "effectSizeGeneralEtaSquared": True,
            "contrasts": [{"variable": "Measure", "contrast": "polynomial"}],
            "marginalMeanTerms": ["Measure", tok_cond],
            "postHocTerms": ["Measure"],
            "simpleMainEffectFactor": "Measure",
            "simpleMainEffectModeratorFactorOne": tok_cond,
            "friedmanWithinFactor": ["Measure"],
            "conoverTest": True,
            "descriptivePlotHorizontalAxis": "Measure",
            "descriptivePlotSeparateLines": tok_cond,
            "descriptivePlotErrorBar": True,
            "barPlotHorizontalAxis": "Measure",
            "rainCloudHorizontalAxis": "Measure",
            "qqPlot": True,
        },
    )
    jt.assert_valid_document(res_rm.document)
    jt.assert_no_leaked_tokens(res_rm.document)
    assert _node_by_id(res_rm.document, "within") is not None
    assert _node_by_id(res_rm.document, "between") is not None
    assert _node_by_id(res_rm.document, "assumptions/sphericity") is not None
    assert _node_by_id(res_rm.document, "friedman") is not None
    assert _node_by_id(res_rm.document, "conover") is not None

    # 4. Classical MANOVA on encoded dataset (all 4 tests + univariate ANOVAs + Box's M + Shapiro)
    res_man = jasp.run_analysis(
        manova,
        ds,
        {
            "dependent": [tok_score, tok_kor, tok_cov],
            "fixedFactors": [tok_cond, tok_bin],
            "includeIntercept": True,
            "testPillai": True,
            "testWilks": True,
            "testHotellingLawley": True,
            "testRoy": True,
            "anovaTables": True,
            "boxMTest": True,
            "shapiroTest": True,
            "vovkSellke": True,
        },
    )
    jt.assert_valid_document(res_man.document)
    jt.assert_no_leaked_tokens(res_man.document)
    assert len(_nodes_prefix(res_man.document, "manova/")) == 4
    assert len(_nodes_prefix(res_man.document, "anova/")) == 3

    # 5. Bayesian ANOVA & Bayesian ANCOVA on encoded dataset (posterior + single model + plots + posthoc)
    res_ba = jasp.run_analysis(
        anova_bayesian,
        ds,
        {
            "dependent": tok_score,
            "fixedFactors": [tok_bin, tok_cond],
            "effects": True,
            "posteriorEstimates": True,
            "criTable": True,
            "modelAveragedPosteriorPlot": True,
            "groupPosterior": "grouped",
            "qqPlot": True,
            "rsqPlot": True,
            "singleModelTerms": [[tok_bin], [tok_cond]],
            "singleModelEstimates": True,
            "singleModelCriTable": True,
            "singleModelPosteriorPlot": True,
            "singleModelGroupPosterior": "individual",
            "singleModelQqPlot": True,
            "singleModelRsqPlot": True,
            "postHocTerms": [tok_bin],
            "descriptives": True,
            "descriptivePlotHorizontalAxis": tok_bin,
            "descriptivePlotSeparateLines": tok_cond,
            "barPlotHorizontalAxis": tok_bin,
            "barPlotErrorBars": True,
            "rainCloudHorizontalAxis": tok_bin,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 1000,
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 400,
            "setSeed": True,
            "seed": 11,
        },
    )
    jt.assert_valid_document(res_ba.document)
    jt.assert_no_leaked_tokens(res_ba.document)
    assert any(n.id.startswith("plots/model_averaged_posterior/") for n in res_ba.document.nodes)
    assert any(n.id.startswith("plots/single_model_posterior/") for n in res_ba.document.nodes)
    assert _node_by_id(res_ba.document, "plots/model_averaged_r2") is not None

    res_banc = jasp.run_analysis(
        ancova_bayesian,
        ds,
        {
            "dependent": tok_score,
            "fixedFactors": [tok_cond],
            "covariates": [tok_cov],
            "effects": True,
            "posteriorEstimates": True,
            "criTable": True,
            "modelAveragedPosteriorPlot": True,
            "rsqPlot": True,
            "descriptives": True,
            "samplingMethodNumericAccuracy": "manual",
            "samplesNumericAccuracy": 1000,
            "samplingMethodMCMC": "manual",
            "samplesMCMC": 400,
            "setSeed": True,
            "seed": 11,
        },
    )
    jt.assert_valid_document(res_banc.document)
    jt.assert_no_leaked_tokens(res_banc.document)

    # 6. Waiting-for-variables callouts and validation errors
    for fn, bad_opts in (
        (anova, {"dependent": ""}),
        (ancova, {"dependent": tok_score}),
        (anova_repeated_measures, {"repeatedMeasuresFactors": []}),
        (manova, {"dependent": [tok_score], "fixedFactors": [tok_cond]}),
        (anova_bayesian, {"dependent": ""}),
        (ancova_bayesian, {"dependent": tok_score}),
    ):
        r_wait = jasp.run_analysis(fn, ds, bad_opts)
        assert any(n.type == "callout" and n.level == "info" for n in r_wait.document.nodes)

    with pytest.raises(ValueError, match="one-way"):
        jasp.run_analysis(
            anova,
            ds,
            {
                "dependent": tok_score,
                "fixedFactors": [tok_cond, tok_gen],
                "homogeneityCorrectionWelch": True,
            },
        )

    # Empty cell error under Type III SS
    df_empty = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "A": ["a1", "a1", "a1", "a2", "a2", "a2"],
            "B": ["b1", "b1", "b2", "b1", "b1", "b1"],
        }
    )
    ds_empty = jasp.Dataset.from_polars(df_empty, tmp_path / "empty.arrow", dataset_id="empty")
    with pytest.raises(ValueError, match="empty cells"):
        jasp.run_analysis(anova, ds_empty, {"dependent": "y", "fixedFactors": ["A", "B"]})

    # Worker E2E dispatch across newly ported analyses
    for aname, aopts in (
        ("Anova", {"dependent": tok_score, "fixedFactors": [tok_g5], "descriptives": True}),
        ("Manova", {"dependent": [tok_score, tok_kor], "fixedFactors": [tok_cond]}),
        ("AnovaBayesian", {"dependent": tok_score, "fixedFactors": [tok_cond], "effects": True}),
    ):
        work = {
            "work_id": f"w-{aname}",
            "dataset_paths": {ds.dataset_id: str(ds.path)},
            "output_dir": str(tmp_path / f"out_{aname}"),
            "payload": {"module": "jaspAnovaNeo", "analysis": aname, "options": aopts},
        }
        status, res_w, ver = execute_work_item(
            work, {"jaspAnovaNeo": MODULE}, cancel_event=threading.Event()
        )
        assert status == "complete"
        assert ver == "0.1.0"
        assert res_w["schemaVersion"] == "neo-v2"


@pytest.mark.parametrize(
    "model_prior,extra",
    [
        ("Wilson", {"wilsonParameterLambda": 1.5}),
        ("Castillo", {"castilloParameterU": 1.3}),
        ("Bernoulli", {"bernoulliParameter": 0.4}),
        (
            "custom",
            {
                "customPriorSpecification": [
                    {"components": ["facExperim"], "inclusionProbability": 0.7, "scaleFixedEffects": 0.6},
                    {"components": ["facGender"], "inclusionProbability": 0.3, "scaleFixedEffects": 0.4},
                ],
                "priorSpecificationMode": "perTerm",
            },
        ),
    ],
)
def test_layer3_bayesian_model_priors_random_factor_and_laplace(
    tmp_path: Path, model_prior: str, extra: dict[str, Any]
) -> None:
    ds = _debug_dataset(tmp_path)
    out = jasp.run_analysis(
        anova_bayesian,
        ds,
        {
            "dependent": "contNormal",
            "fixedFactors": ["facExperim", "facGender"],
            "randomFactors": ["facFive"],
            "modelTerms": [
                {"components": ["facExperim"], "isNuisance": False},
                {"components": ["facGender"], "isNuisance": False},
                {"components": ["facFive"], "isNuisance": True},
            ],
            "modelPrior": model_prior,
            "integrationMethod": "laplace",
            "effects": True,
            **extra,
        },
    )
    jt.assert_valid_document(out.document)
    mc = _node_by_id(out.document, "model_comparison")
    assert len(mc.rows) == 4
    assert sum(r["p_m"] for r in mc.rows) == pytest.approx(1.0, abs=1e-6)
    assert sum(r["p_m_data"] for r in mc.rows) == pytest.approx(1.0, abs=1e-6)


def test_layer3_classical_type1_wls_contrasts_and_twoway_rm(tmp_path: Path) -> None:
    ds = _debug_dataset(tmp_path)
    # 1. WLS + Type I SS + all 6 contrast families on facFive
    for ct in ("deviation", "simple", "Helmert", "repeated", "difference", "polynomial"):
        out = jasp.run_analysis(
            anova,
            ds,
            {
                "dependent": "contNormal",
                "fixedFactors": ["facFive"],
                "wlsWeights": "contGamma",
                "sumOfSquares": "type1",
                "contrasts": [{"variable": ["facFive"], "contrast": ct}],
                "contrastCi": True,
                "contrastEffectSize": True,
                "marginalMeanTerms": ["facFive"],
                "marginalMeanCiCorrection": "bonferroni",
                "marginalMeanBootstrap": True,
                "marginalMeanBootstrapSamples": 20,
            },
        )
        jt.assert_valid_document(out.document)
        assert _node_by_id(out.document, f"contrasts/{ct}_facFive") is not None

    # 2. Two-way RM-ANOVA + pooled followups + between-factor simple main effect
    rng = np.random.default_rng(77)
    n_subj = 24
    subj = rng.normal(0.0, 1.5, n_subj)
    grp = ["A"] * 12 + ["B"] * 12
    df_rm2 = pl.DataFrame(
        {
            "W1_C1": subj + rng.normal(0.0, 0.7, n_subj),
            "W1_C2": subj + 0.5 + rng.normal(0.0, 0.7, n_subj),
            "W2_C1": subj + 1.0 + rng.normal(0.0, 0.7, n_subj),
            "W2_C2": subj + 2.0 + rng.normal(0.0, 0.7, n_subj),
            "Group": grp,
        }
    )
    ds_rm2 = jasp.Dataset.from_polars(df_rm2, tmp_path / "rm2.arrow", dataset_id="rm2")
    out_rm2 = jasp.run_analysis(
        anova_repeated_measures,
        ds_rm2,
        {
            "repeatedMeasuresFactors": [
                {"name": "Wave", "levels": ["W1", "W2"]},
                {"name": "Cond", "levels": ["C1", "C2"]},
            ],
            "repeatedMeasuresCells": ["W1_C1", "W1_C2", "W2_C1", "W2_C2"],
            "betweenSubjectFactors": ["Group"],
            "poolErrorTermFollowup": True,
            "postHocTerms": [["Wave", "Cond"]],
            "postHocConditionalTable": True,
            "postHocLetterTable": True,
            "postHocEffectSize": True,
            "postHocCi": True,
            "simpleMainEffectFactor": "Group",
            "simpleMainEffectModeratorFactorOne": "Wave",
            "simpleMainEffectErrorTermPooled": True,
        },
    )
    jt.assert_valid_document(out_rm2.document)
    assert _node_by_id(out_rm2.document, "within") is not None
    assert _node_by_id(out_rm2.document, "simple_effects") is not None
    assert len(_nodes_prefix(out_rm2.document, "posthoc/cond_")) == 2

