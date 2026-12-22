import numpy as np

# Kaggle metriğindeki hedef ağırlıkları
WEIGHTS = {
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
}


def weighted_r2(y_true, y_pred, targets=None):
    """Global ağırlıklı R² (Kaggle tanımı).

    Tüm (görüntü, hedef) satırları tek havuzda, gram cinsinden değerlendirilir.
    Her satırın ağırlığı hedefinin ağırlığıdır:
        ybar = sum(w * y) / sum(w)
        R2   = 1 - sum(w * (y - p)^2) / sum(w * (y - ybar)^2)

    y_true, y_pred: (n_görüntü, n_hedef) dizi/DataFrame (gram cinsinden).
    targets: sütun sırası. DataFrame verilirse sütun adlarından alınır.
    """
    if targets is None:
        targets = list(y_true.columns) if hasattr(y_true, "columns") else list(WEIGHTS)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    assert yt.shape == yp.shape and yt.shape[1] == len(targets), "şekiller uyumsuz"

    w = np.tile([WEIGHTS[t] for t in targets], (yt.shape[0], 1))
    ybar = (w * yt).sum() / w.sum()
    ss_res = (w * (yt - yp) ** 2).sum()
    ss_tot = (w * (yt - ybar) ** 2).sum()
    return 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------------------
# Assignment 2 helpers
# ---------------------------------------------------------------------------
TARGET_ORDER = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]


def state_scores(df, oof, fold_col="fold_state"):
    """Weighted R2 for each held out State. Use with the leave-one-State-out folds."""
    Y = df[TARGET_ORDER].to_numpy(dtype=float)
    oof = np.asarray(oof, dtype=float)
    scores = {}
    for k in sorted(df[fold_col].unique()):
        va = (df[fold_col] == k).to_numpy()
        state = df.loc[va, "State"].iloc[0]
        scores[state] = round(float(weighted_r2(Y[va], oof[va], TARGET_ORDER)), 3)
    return scores


def quartile_table(df, oof):
    """Mean true and mean predicted Total for each quarter of the true Total."""
    import pandas as pd

    t = TARGET_ORDER.index("Dry_Total_g")
    true_total = df["Dry_Total_g"].to_numpy(dtype=float)
    pred_total = np.asarray(oof, dtype=float)[:, t]
    quarter = pd.qcut(true_total, 4, labels=["lowest 25%", "25-50%", "50-75%", "highest 25%"])

    table = pd.DataFrame({"quarter": quarter, "true": true_total, "pred": pred_total})
    return table.groupby("quarter", observed=True).mean().round(1)


def spread_table(df, oof):
    """Standard deviation of true values and of predictions for each target.
    If the prediction column is much smaller, predictions are pulled toward the mean."""
    import pandas as pd

    Y = df[TARGET_ORDER].to_numpy(dtype=float)
    P = np.asarray(oof, dtype=float)
    return pd.DataFrame({"true std": Y.std(axis=0), "pred std": P.std(axis=0)},
                        index=TARGET_ORDER).round(1)


def load_or_make(path, make):
    """Load a saved feature array, or build it with make() and save it.
    Feature extraction is slow, so we only do it once."""
    import os

    if os.path.exists(path):
        return np.load(path)
    X = np.asarray(make(), dtype=float)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, X)
    return X


def results_table(df, results):
    """One row per model: both CV scores, each held out State and the spread of Total predictions."""
    import pandas as pd

    rows = []
    for name, r in results.items():
        row = {"model": name, "GroupKFold": r["groupkfold"], "Leave-one-State-out": r["state_cv"]}
        row.update(state_scores(df, r["oof_state"]))
        row["Total pred std"] = r["oof_state"][:, TARGET_ORDER.index("Dry_Total_g")].std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").round(3)


def keep_change(df, old, new, min_gain=0.01):
    """Our keep rule. The new model must add min_gain to leave-one-State-out
    and may drop by more than min_gain on at most one State."""
    old_states, new_states = state_scores(df, old["oof_state"]), state_scores(df, new["oof_state"])
    worse = [s for s in old_states if new_states[s] < old_states[s] - min_gain]
    return new["state_cv"] >= old["state_cv"] + min_gain and len(worse) <= 1
