"""What the studio shows while a model trains and after: real numbers from the champion itself.

- learning_curve: the error as the model grows (boosting rounds, or trees of a forest), on the training
  rows and on the held-out rows.
- surrogate_tree: a small tree (depth 3) fitted to the champion's own predictions, so people can see how
  the model splits rows; with how often it agrees with the model, and the real outcome in each leaf.
- probability_map: the champion's predicted chance on a grid of the two most important number columns
  (others held at typical values), with real held-out rows on top.

Every function returns None when it doesn't apply, and never raises: these are extras.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

log = logging.getLogger("engine.ml_live")
MAX_POINTS = 60


def _inner(model):
    """The fitted pipeline under a calibration wrapper, if any."""
    est = getattr(model, "calibrated_classifiers_", None)
    if est:
        return est[0].estimator
    return model


def _loss(task: str, y, proba_or_pred, classes) -> float:
    if task == "classification":
        return float(log_loss(y, np.clip(proba_or_pred, 1e-9, 1 - 1e-9), labels=classes))
    return float(np.sqrt(mean_squared_error(y, proba_or_pred)))


def learning_curve(model, family: str, task: str, Xtr, ytr, Xte, yte, classes) -> dict[str, Any] | None:
    try:
        pipe = _inner(model)
        prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
        A, B = prep.transform(Xtr), prep.transform(Xte)
        classify = task == "classification"
        steps: list[int] = []
        tr: list[float] = []
        va: list[float] = []
        unit = "Round"

        def add(i: int, ptr, pte) -> None:
            steps.append(i)
            tr.append(_loss(task, ytr, ptr, classes))
            va.append(_loss(task, yte, pte, classes))

        if family == "hist_gradient_boosting":
            stage_tr = list(est.staged_predict_proba(A) if classify else est.staged_predict(A))
            stage_te = list(est.staged_predict_proba(B) if classify else est.staged_predict(B))
            n = len(stage_tr)
            for i in np.unique(np.linspace(0, n - 1, min(MAX_POINTS, n)).astype(int)):
                add(int(i) + 1, stage_tr[i], stage_te[i])
        elif family == "xgboost":
            n = int(est.get_booster().num_boosted_rounds())
            for i in np.unique(np.linspace(1, n, min(MAX_POINTS, n)).astype(int)):
                f = (lambda X: est.predict_proba(X, iteration_range=(0, int(i)))) if classify else (lambda X: est.predict(X, iteration_range=(0, int(i))))
                add(int(i), f(A), f(B))
        elif family == "lightgbm":
            n = int(est.booster_.num_trees() // (len(classes) if classify and len(classes) > 2 else 1))
            for i in np.unique(np.linspace(1, n, min(MAX_POINTS, n)).astype(int)):
                f = (lambda X: est.predict_proba(X, num_iteration=int(i))) if classify else (lambda X: est.predict(X, num_iteration=int(i)))
                add(int(i), f(A), f(B))
        elif family in ("random_forest", "extra_trees"):
            unit = "Trees"
            trees = est.estimators_
            n = len(trees)
            if classify:
                # Each tree's class order is the forest's.
                pa = np.cumsum([t.predict_proba(A) for t in trees], axis=0)
                pb = np.cumsum([t.predict_proba(B) for t in trees], axis=0)
            else:
                pa = np.cumsum([t.predict(A) for t in trees], axis=0)
                pb = np.cumsum([t.predict(B) for t in trees], axis=0)
            for i in np.unique(np.linspace(0, n - 1, min(MAX_POINTS, n)).astype(int)):
                add(int(i) + 1, pa[i] / (i + 1), pb[i] / (i + 1))
        else:
            return None
        if len(steps) < 3:
            return None
        best = int(np.argmin(va))
        return {"unit": unit, "metric": "log loss" if classify else "RMSE", "steps": steps, "train": tr, "valid": va, "best": steps[best]}
    except Exception as err:  # noqa: BLE001 - an extra; the model still stands
        log.info("learning curve skipped: %s", err)
        return None


def _frame(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Plain numbers for a readable tree: numbers as they are, the commonest categories as yes/no columns."""
    out = {c: pd.to_numeric(X[c], errors="coerce").fillna(pd.to_numeric(X[c], errors="coerce").median()) for c in numeric}
    for c in categorical:
        for v in X[c].astype(str).value_counts().index[:8]:
            out[f"{c}\x1f{v}"] = (X[c].astype(str) == v).astype(float)
    return pd.DataFrame(out, index=X.index)


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}".rstrip("0").rstrip(".")


def surrogate_tree(model, task: str, Xtr: pd.DataFrame, ytr, positive, numeric: list[str], categorical: list[str], seed: int) -> dict[str, Any] | None:
    try:
        if task == "classification" and positive is None:
            return None   # a tree of "share positive" needs a yes/no outcome
        F = _frame(Xtr, numeric, categorical)
        if F.shape[1] == 0:
            return None
        target = model.predict(Xtr)
        leaf = max(10, len(F) // 40)
        if task == "classification":
            t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=leaf, random_state=seed).fit(F, target)
        else:
            t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=leaf, random_state=seed).fit(F, target)
        agree = float((t.predict(F) == target).mean()) if task == "classification" else float(np.corrcoef(t.predict(F), target)[0, 1] ** 2)
        truth = (np.asarray(ytr) == positive).astype(float) if task == "classification" else np.asarray(ytr, float)
        tree = t.tree_
        node_of = t.apply(F)
        # Rows that pass through each node (every ancestor of a row's leaf).
        paths = t.decision_path(F)

        def describe(i: int) -> dict[str, Any]:
            rows = paths[:, i].nonzero()[0]
            n = int(len(rows))
            value = float(truth[rows].mean()) if n else 0.0
            if tree.children_left[i] == -1:
                return {"n": n, "pos": int(round(value * n)) if task == "classification" else None, "mean": value,
                        "leaf": {"label": "yes" if value >= 0.5 else "no", "share": value} if task == "classification" else {"label": _fmt(value), "share": 0.0}}
            name = F.columns[tree.feature[i]]
            thr = float(tree.threshold[i])
            if "\x1f" in name:
                col, val = name.split("\x1f", 1)
                rule = f"{col} is not {val}"   # the left branch: the yes/no column is 0
            else:
                rule = f"{name} < {_fmt(thr)}"
            return {"n": n, "pos": int(round(value * n)) if task == "classification" else None, "mean": value, "rule": rule,
                    "feature": name.split("\x1f")[0], "threshold": _fmt(thr), "left": describe(int(tree.children_left[i])), "right": describe(int(tree.children_right[i]))}

        del node_of
        return {"agreement": agree, "agreementKind": "agrees with the model" if task == "classification" else "R² against the model", "tree": describe(0)}
    except Exception as err:  # noqa: BLE001
        log.info("surrogate tree skipped: %s", err)
        return None


def probability_map(model, task: str, Xtr: pd.DataFrame, Xte: pd.DataFrame, yte, positive, classes, importance: list[dict[str, Any]], numeric: list[str]) -> dict[str, Any] | None:
    try:
        if task != "classification" or positive is None or not hasattr(model, "predict_proba"):
            return None
        top = [r["feature"] for r in importance if r["feature"] in numeric][:2]
        if len(top) < 2:
            return None
        xa, ya = top
        typical = {c: (pd.to_numeric(Xtr[c], errors="coerce").median() if c in numeric else Xtr[c].mode(dropna=True).iloc[0] if Xtr[c].notna().any() else None) for c in Xtr.columns}
        lo_x, hi_x = np.nanpercentile(pd.to_numeric(Xtr[xa], errors="coerce"), [2, 98])
        lo_y, hi_y = np.nanpercentile(pd.to_numeric(Xtr[ya], errors="coerce"), [2, 98])
        R, C = 36, 54
        gx, gy = np.linspace(lo_x, hi_x, C), np.linspace(hi_y, lo_y, R)
        grid = pd.DataFrame([typical] * (R * C))
        grid[xa] = np.tile(gx, R)
        grid[ya] = np.repeat(gy, C)
        grid = grid.astype({c: Xtr[c].dtype for c in Xtr.columns if c in grid}, errors="ignore")
        k = classes.index(positive)
        p = model.predict_proba(grid[Xtr.columns])[:, k].reshape(R, C)
        take = np.unique(np.linspace(0, len(Xte) - 1, min(240, len(Xte))).astype(int))
        px = pd.to_numeric(Xte[xa].iloc[take], errors="coerce")
        py = pd.to_numeric(Xte[ya].iloc[take], errors="coerce")
        pts = [{"x": float((x - lo_x) / (hi_x - lo_x or 1)), "y": float((y - lo_y) / (hi_y - lo_y or 1)), "label": int(t == positive)}
               for x, y, t in zip(px, py, np.asarray(yte)[take]) if np.isfinite(x) and np.isfinite(y)]
        pts = [q for q in pts if 0 <= q["x"] <= 1 and 0 <= q["y"] <= 1]
        held = [f"{c} {_fmt(v) if isinstance(v, (int, float, np.floating)) else v}" for c, v in typical.items() if c not in top][:4]
        return {"x": {"name": xa, "from": _fmt(lo_x), "to": _fmt(hi_x)}, "y": {"name": ya, "from": _fmt(lo_y), "to": _fmt(hi_y)},
                "grid": np.round(p, 4).tolist(), "points": pts, "heldAt": held, "positive": str(positive)}
    except Exception as err:  # noqa: BLE001
        log.info("probability map skipped: %s", err)
        return None
