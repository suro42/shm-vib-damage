from sklearn.ensemble import RandomForestClassifier


def build_model(kind: str, params: dict):
    if kind.lower() == "randomforest":
        return RandomForestClassifier(**params)
    raise ValueError(f"Unknown model type: {kind}")
