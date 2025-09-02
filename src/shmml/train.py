from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from shmml.cli import parse_cli
from shmml.features.vib_features import featurize_signal, segment_signal
from shmml.io.dataset_loaders import load_npz_folder
from shmml.models.classifiers import build_model
from shmml.preprocess.filters import clean_signal
from shmml.utils.logging import log
from shmml.utils.seed import set_seed

METRICS = {"accuracy": accuracy_score, "f1": f1_score, "roc_auc": roc_auc_score}

if __name__ == "__main__":
    cfg = parse_cli()
    set_seed(cfg["project"]["seed"])
    Xraw, y = load_npz_folder(Path(cfg["paths"]["raw"]))
    rows = []
    for xi, yi in zip(Xraw, y):
        for seg in segment_signal(
            clean_signal(xi),
            sr=cfg["features"]["sample_rate"],
            seconds=cfg["features"]["segment_seconds"],
            overlap=cfg["features"]["overlap"],
        ):
            rows.append({"label": yi, **featurize_signal(seg, cfg)})
    df = pd.DataFrame(rows)
    X, y = df.drop(columns=["label"]).values, df["label"].values

    skf = StratifiedKFold(
        n_splits=cfg["cv"]["n_splits"],
        shuffle=cfg["cv"]["shuffle"],
        random_state=cfg["project"]["seed"],
    )
    scores = {m: [] for m in cfg["cv"]["metrics"]}
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        model = build_model(cfg["model"]["type"], cfg["model"]["params"])
        model.fit(X[tr], y[tr])
        yhat = model.predict(X[va])
        prob = getattr(model, "predict_proba", None)
        yhprob = prob(X[va])[:, 1] if prob else None
        for m in cfg["cv"]["metrics"]:
            if m == "roc_auc" and yhprob is None:
                continue
            s = METRICS[m](y[va], yhprob if m == "roc_auc" else yhat)
            scores[m].append(s)
        log(f"fold {fold} done")

    for k, v in scores.items():
        log({k: float(np.mean(v))})
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet("data/processed/features.parquet")
