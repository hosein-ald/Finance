import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from config import MLConfig


class PriceDirectionModel:
    """
    Wraps a scikit-learn Pipeline (scaler + RandomForest).

    Walk-forward split is used instead of random shuffle to prevent the model
    from peeking at future data during training — a common leakage mistake.
    """

    def __init__(self, mcfg: MLConfig):
        self.mcfg = mcfg
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),      # normalize features — RF doesn't need this but it's
                                               # good practice so you can swap in SVM/LogReg later
            ("clf", RandomForestClassifier(
                n_estimators=mcfg.n_estimators,
                max_depth=mcfg.max_depth,
                min_samples_leaf=mcfg.min_samples_leaf,
                class_weight="balanced",       # compensates for unequal up/down days
                random_state=mcfg.random_state,
                n_jobs=-1,
            )),
        ])
        self.feature_names: list[str] = []
        self.is_trained = False

    def train(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Walk-forward split: first train_ratio% for training, rest for testing.
        Returns a dict of evaluation metrics.
        """
        n = len(X)
        split = int(n * self.mcfg.train_ratio)

        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        self.feature_names = list(X.columns)
        self.pipeline.fit(X_train, y_train)
        self.is_trained = True

        y_pred = self.pipeline.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "report": classification_report(y_test, y_pred, target_names=["DOWN", "UP"]),
        }
        return metrics

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probabilities: column 0 = P(DOWN), column 1 = P(UP)."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")
        return self.pipeline.predict_proba(X)

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """
        Predict direction using a confidence threshold.
        Returns 1 (UP), 0 (DOWN), or -1 (UNCERTAIN — below threshold on both sides).
        """
        thr = threshold if threshold is not None else self.mcfg.prediction_threshold
        proba = self.predict_proba(X)
        p_up = proba[:, 1]

        result = np.full(len(X), -1, dtype=int)   # default: uncertain
        result[p_up >= thr] = 1                    # high confidence UP
        result[p_up <= (1 - thr)] = 0              # high confidence DOWN
        return result

    def feature_importance(self, top_n: int = 10) -> pd.Series:
        """Return the top N most influential features."""
        rf = self.pipeline.named_steps["clf"]
        importances = pd.Series(rf.feature_importances_, index=self.feature_names)
        return importances.nlargest(top_n)
