"""NEO JASP Python ANOVA module (`jaspAnovaNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .anova_ancova import AncovaOptions, AnovaOptions, ancova, anova
from .bayesian_anova import (
    BayesianAncovaOptions,
    BayesianAnovaOptions,
    ancova_bayesian,
    anova_bayesian,
)
from .bayesian_rm_anova import (
    BayesianRMAnovaOptions,
    anova_repeated_measures_bayesian,
)
from .manova import ManovaOptions, manova
from .rm_anova import AnovaRepeatedMeasuresOptions, anova_repeated_measures

_UI_DIR = Path(str(files("jasp_anova") / "jaspAnovaNeo"))

MODULE = jasp.JaspModule(
    name="jaspAnovaNeo",
    version="0.1.0",
    analyses={
        "Anova": anova,
        "Ancova": ancova,
        "AnovaRepeatedMeasures": anova_repeated_measures,
        "Manova": manova,
        "AnovaBayesian": anova_bayesian,
        "AnovaRepeatedMeasuresBayesian": anova_repeated_measures_bayesian,
        "AncovaBayesian": ancova_bayesian,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "AnovaOptions",
    "AncovaOptions",
    "AnovaRepeatedMeasuresOptions",
    "ManovaOptions",
    "BayesianAnovaOptions",
    "BayesianAncovaOptions",
    "BayesianRMAnovaOptions",
    "anova",
    "ancova",
    "anova_repeated_measures",
    "manova",
    "anova_bayesian",
    "ancova_bayesian",
    "anova_repeated_measures_bayesian",
]
