"""Regression tests for extreme-scale invariance and edge-case stability in jasp-anova."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import polars as pl

import jasp.testing as jt
import jasp_anova


def _make_extreme_df() -> pl.DataFrame:
    rng = np.random.default_rng(202)
    n = 60
    fac3 = [["A", "B", "C"][i % 3] for i in range(n)]
    fac2 = [["X", "Y"][(i // 3) % 2] for i in range(n)]
    eff = np.array([{"A": 0.0, "B": 1.0, "C": 2.0}[g] for g in fac3], dtype=np.float64)
    y1 = eff + rng.normal(scale=1.0, size=n)
    y2 = 0.5 * eff + rng.normal(scale=1.2, size=n)
    y3 = -0.3 * eff + rng.normal(scale=1.1, size=n)
    cov = rng.normal(loc=2.0, scale=1.5, size=n)
    return pl.DataFrame(
        {
            "fac3": fac3,
            "fac2": fac2,
            "y1": y1.tolist(),
            "y2": y2.tolist(),
            "y3": y3.tolist(),
            "cov": cov.tolist(),
            "y1_wide": (y1 * 1e99).tolist(),
            "y2_wide": (y2 * 1e99).tolist(),
            "y3_wide": (y3 * 1e99).tolist(),
            "cov_wide": (cov * 1e99).tolist(),
            "y1_narrow": (y1 * 1e-100).tolist(),
            "y2_narrow": (y2 * 1e-100).tolist(),
            "y3_narrow": (y3 * 1e-100).tolist(),
            "cov_narrow": (cov * 1e-100).tolist(),
            "y1_1e200": (y1 * 1e200).tolist(),
            "y2_1e200": (y2 * 1e200).tolist(),
            "y3_1e200": (y3 * 1e200).tolist(),
            "cov_1e200": (cov * 1e200).tolist(),
            "y1_1e_200": (y1 * 1e-200).tolist(),
            "y2_1e_200": (y2 * 1e-200).tolist(),
            "y3_1e_200": (y3 * 1e-200).tolist(),
            "cov_1e_200": (cov * 1e-200).tolist(),
        }
    )


def test_anova_ancova_games_howell_levene_scale_invariance(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "anova_ext.manifest.json", column_types={"fac3": "nominal", "fac2": "nominal"})

    anova_fn = jasp_anova.MODULE.analyses["Anova"]
    opts = {
        "fixedFactors": ["fac3"],
        "descriptives": True,
        "effectSizeEstimates": True,
        "effectSizeEtaSquared": True,
        "homogeneityTests": True,
        "homogeneityCorrectionBrown": True,
        "homogeneityCorrectionWelch": True,
        "postHocTerms": ["fac3"],
        "postHocTypeStandard": True,
        "postHocTypeGames": True,
        "postHocCorrectionTukey": True,
        "postHocCi": True,
        "marginalMeanTerms": ["fac3"],
    }
    base = jt.run(anova_fn, ds, {"dependent": "y1", **opts}, record_stream=False)
    f_base = float(base.table("anova").rows[0]["f_val"])
    p_base = float(base.table("anova").rows[0]["p"])

    for col in ("y1_wide", "y1_narrow", "y1_1e200", "y1_1e_200"):
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always", RuntimeWarning)
            res = jt.run(anova_fn, ds, {"dependent": col, **opts}, record_stream=False)
        assert not [w for w in wlist if "jasp_anova" in (w.filename or "")]
        jt.assert_valid_document(res.document)
        assert math.isclose(float(res.table("anova").rows[0]["f_val"]), f_base, rel_tol=1e-10)
        assert math.isclose(float(res.table("anova").rows[0]["p"]), p_base, rel_tol=1e-10)

    # ANCOVA with extreme-scale covariate must not fail with false empty-cells error
    anc_fn = jasp_anova.MODULE.analyses["Ancova"]
    base_anc = jt.run(anc_fn, ds, {"dependent": "y1", "fixedFactors": ["fac2"], "covariates": ["cov"]}, record_stream=False)
    f_anc = float(base_anc.table("anova").rows[0]["f_val"])
    for dep, cov in [("y1_wide", "cov_wide"), ("y1_narrow", "cov_narrow"), ("y1_1e200", "cov_1e200"), ("y1_1e_200", "cov_1e_200")]:
        res_anc = jt.run(anc_fn, ds, {"dependent": dep, "fixedFactors": ["fac2"], "covariates": [cov]}, record_stream=False)
        jt.assert_valid_document(res_anc.document)
        assert math.isclose(float(res_anc.table("anova").rows[0]["f_val"]), f_anc, rel_tol=1e-10)


def test_rm_anova_manova_and_bayesian_anova_extreme_scale(tmp_path: Path) -> None:
    df = _make_extreme_df()
    ds = jt.make_dataset(df, tmp_path / "anova_rm_manova.manifest.json", column_types={"fac3": "nominal", "fac2": "nominal"})

    # RM-ANOVA (Mauchly's W, GG epsilon, Levene, post-hoc, marginal means)
    rm_fn = jasp_anova.MODULE.analyses["AnovaRepeatedMeasures"]
    rm_opts = {
        "repeatedMeasuresFactors": [{"name": "RM", "levels": ["L1", "L2", "L3"]}],
        "betweenSubjectFactors": ["fac2"],
        "sphericityTests": True,
        "sphericityCorrectionGreenhouseGeisser": True,
        "homogeneityTests": True,
        "postHocTerms": ["RM"],
        "marginalMeanTerms": ["RM"],
    }
    rm_base = jt.run(rm_fn, ds, {"repeatedMeasuresCells": ["y1", "y2", "y3"], **rm_opts}, record_stream=False)
    f_rm = float(rm_base.table("within").rows[0]["f_val"])
    for cells in (["y1_wide", "y2_wide", "y3_wide"], ["y1_narrow", "y2_narrow", "y3_narrow"], ["y1_1e200", "y2_1e200", "y3_1e200"], ["y1_1e_200", "y2_1e_200", "y3_1e_200"]):
        res_rm = jt.run(rm_fn, ds, {"repeatedMeasuresCells": cells, **rm_opts}, record_stream=False)
        jt.assert_valid_document(res_rm.document)
        assert math.isclose(float(res_rm.table("within").rows[0]["f_val"]), f_rm, rel_tol=1e-10)

    # MANOVA (Pillai, Wilks, Box's M, multivariate Shapiro)
    man_fn = jasp_anova.MODULE.analyses["Manova"]
    man_opts = {"fixedFactors": ["fac2"], "testPillai": True, "testWilks": True, "boxMTest": True, "shapiroTest": True}
    man_base = jt.run(man_fn, ds, {"dependent": ["y1", "y2"], **man_opts}, record_stream=False)
    pillai_base = float(man_base.table("manova/Pillai").rows[1]["test_stat"])
    for deps in (["y1_1e200", "y2_1e200"], ["y1_1e_200", "y2_1e_200"]):
        res_m = jt.run(man_fn, ds, {"dependent": deps, **man_opts}, record_stream=False)
        jt.assert_valid_document(res_m.document)
        assert math.isclose(float(res_m.table("manova/Pillai").rows[1]["test_stat"]), pillai_base, rel_tol=1e-10)

    # Bayesian ANOVA, ANCOVA, RM-ANOVA scale invariance on 1e200 & 1e-200
    banova_fn = jasp_anova.MODULE.analyses["AnovaBayesian"]
    bf_base = float(
        jt.run(banova_fn, ds, {"dependent": "y1", "fixedFactors": ["fac2"]}, record_stream=False).table("model_comparison").rows[1]["bf"]
    )
    for col in ("y1_1e200", "y1_1e_200"):
        res_b = jt.run(banova_fn, ds, {"dependent": col, "fixedFactors": ["fac2"]}, record_stream=False)
        jt.assert_valid_document(res_b.document)
        assert math.isclose(float(res_b.table("model_comparison").rows[1]["bf"]), bf_base, rel_tol=1e-5)

    brm_fn = jasp_anova.MODULE.analyses["AnovaRepeatedMeasuresBayesian"]
    for cells in (["y1_1e200", "y2_1e200"], ["y1_1e_200", "y2_1e_200"]):
        res_brm = jt.run(
            brm_fn,
            ds,
            {
                "repeatedMeasuresFactors": [{"name": "RM", "levels": ["L1", "L2"]}],
                "repeatedMeasuresCells": cells,
                "betweenSubjectFactors": ["fac2"],
            },
            record_stream=False,
        )
        jt.assert_valid_document(res_brm.document)
