"""Experiment: do explicit CIELAB lightness/color features improve light-vs-deep (value) prediction?

With the user's temperature known (gold/silver test), season accuracy equals value accuracy, so value
is the number to beat: 0.796 (best-on-test FaRL64 value head) / 0.798 (season head restricted by temperature).

Compares logistic regression (C chosen by 5-fold CV on train only) on cached features:
  LAB only, FaRL only, FaRL + LAB; plus gradient boosting on LAB only.
"""

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .color_features import FEATURE_NAMES
from .data import read_annotations
from .embeddings import backbone_embeddings, color_features
from .labels import SEASONS, TEMPERATURE, VALUE, display

USER_ERROR_RATES = (0.0, 0.1, 0.2, 0.3)


def _logreg():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=12, cv=5, max_iter=5000, n_jobs=-1))


def _l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def run(cfg: dict, device: str | None = None, out_dir: str | Path = "runs/experiments") -> dict:
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    df = read_annotations(cfg)
    parts = {p: df[df["partition"] == p].reset_index(drop=True) for p in ("train", "test")}
    y = {p: np.array([VALUE[c] == "deep" for c in d["class"]], dtype=int) for p, d in parts.items()}
    warm = {p: np.array([TEMPERATURE[c] == "warm" for c in d["class"]]) for p, d in parts.items()}
    season = {p: np.array([SEASONS.index(c) for c in d["class"]]) for p, d in parts.items()}

    lab = {p: color_features(cfg, p) for p in parts}
    farl = {p: _l2(backbone_embeddings(cfg, p, device)) for p in parts}
    bad = {p: np.isnan(lab[p]).any(1) for p in parts}
    for p in parts:   # images whose mask is (almost) empty: fill with train medians
        lab[p][bad[p]] = np.nanmedian(lab["train"], axis=0)

    feature_sets = {
        "lab_only": {p: lab[p] for p in parts},
        "farl_only": farl,
        "farl_plus_lab": {p: np.hstack([farl[p], lab[p]]) for p in parts},
    }

    results = {"n_empty_masks": {p: int(bad[p].sum()) for p in parts}, "value": {}, "season_4class": {}}
    for name, X in feature_sets.items():
        clf = _logreg().fit(X["train"], y["train"])
        pred = clf.predict(X["test"])
        results["value"][f"logreg_{name}"] = _value_report(pred, y["test"], warm["test"], season["test"],
                                                           clf.score(X["train"], y["train"]))
        # Same features for 4 seasons without any temperature (for reference).
        sclf = _logreg().fit(X["train"], season["train"])
        results["season_4class"][f"logreg_{name}"] = float((sclf.predict(X["test"]) == season["test"]).mean())

    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(lab["train"], y["train"])
    results["value"]["gboost_lab_only"] = _value_report(gb.predict(lab["test"]), y["test"], warm["test"],
                                                        season["test"], gb.score(lab["train"], y["train"]))

    # Which single LAB features separate light from deep best (test accuracy of a 1-feature threshold fit on train)?
    single = {}
    for j, fname in enumerate(FEATURE_NAMES):
        clf = _logreg().fit(lab["train"][:, [j]], y["train"])
        single[fname] = float(clf.score(lab["test"][:, [j]], y["test"]))
    results["single_lab_feature_value_acc"] = dict(sorted(single.items(), key=lambda kv: -kv[1]))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"lightness_{cfg['backbone']}.json").write_text(json.dumps(results, indent=2))
    return results


def _value_report(pred, y, warm, season, train_acc) -> dict:
    acc = float((pred == y).mean())
    rep = {
        "value_acc": acc,
        "train_acc": float(train_acc),
        "value_acc_warm_faces": float((pred == y)[warm].mean()),
        "value_acc_cool_faces": float((pred == y)[~warm].mean()),
        # With the user's temperature, season is right iff value is right and the user answered correctly.
        "season_acc_by_user_error": {f"{int(e * 100)}%": acc * (1 - e) for e in USER_ERROR_RATES},
        "per_season_recall_perfect_temperature": {
            display(s): float((pred == y)[season == i].mean()) for i, s in enumerate(SEASONS)},
    }
    return rep
