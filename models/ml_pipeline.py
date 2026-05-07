"""Classical ML ensemble (XGBoost + LightGBM + RandomForest) for direction
prediction. We train one shared model on a stacked dataset across all tickers
(ticker-aware features), since per-ticker training is data-starved.
"""
from __future__ import annotations
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

from models.features import build_supervised, latest_features


class MLPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.horizon = cfg.ml.forecast_horizon_days
        self.models = {}
        self.scaler: StandardScaler | None = None
        self.feature_cols: list[str] = []
        self.metrics = {}
        self.model_dir = Path(cfg.ml.model_dir)
        if not self.model_dir.is_absolute():
            from utils.config import project_root
            self.model_dir = project_root() / self.model_dir
        self.model_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ training
    def train(self, history: dict[str, pd.DataFrame]) -> None:
        Xs, ys, tickers = [], [], []
        for t, df in history.items():
            if df is None or df.empty or len(df) < self.cfg.ml.min_samples_for_training:
                continue
            X, y = build_supervised(df, self.horizon)
            if X.empty:
                continue
            X = X.assign(ticker=t)
            Xs.append(X)
            ys.append(y)
            tickers.append(t)
        if not Xs:
            logger.warning("ML: not enough data to train.")
            return
        X = pd.concat(Xs, axis=0)
        y = pd.concat(ys, axis=0)
        # one-hot drop: we don't actually want ticker as a feature
        X = X.drop(columns=["ticker"])
        self.feature_cols = list(X.columns)

        # Time-aware split on the index
        X = X.sort_index()
        y = y.loc[X.index]
        split = int(len(X) * (1 - self.cfg.ml.train_test_split))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        self.scaler = StandardScaler().fit(X_train.values)
        Xtr = self.scaler.transform(X_train.values)
        Xte = self.scaler.transform(X_test.values)

        model_specs = []
        if "rf" in self.cfg.ml.models:
            model_specs.append(("rf", RandomForestClassifier(
                n_estimators=200, max_depth=10, n_jobs=-1, random_state=42)))
        if HAS_XGB and "xgb" in self.cfg.ml.models:
            model_specs.append(("xgb", XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                use_label_encoder=False, random_state=42, n_jobs=-1)))
        if HAS_LGBM and "lgbm" in self.cfg.ml.models:
            model_specs.append(("lgbm", LGBMClassifier(
                n_estimators=400, max_depth=-1, num_leaves=31, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)))

        for name, model in model_specs:
            try:
                model.fit(Xtr, y_train.values)
                preds = model.predict_proba(Xte)[:, 1]
                self.metrics[name] = {
                    "auc": float(roc_auc_score(y_test.values, preds)),
                    "acc": float(accuracy_score(y_test.values, (preds > 0.5).astype(int))),
                    "logloss": float(log_loss(y_test.values, preds.clip(1e-6, 1-1e-6))),
                }
                self.models[name] = model
                logger.info(f"ML[{name}] → AUC={self.metrics[name]['auc']:.3f} "
                            f"ACC={self.metrics[name]['acc']:.3f}")
            except Exception as e:
                logger.warning(f"ML[{name}] training failed: {e}")

        self.save()

    # ------------------------------------------------ prediction
    def predict(self, history: dict[str, pd.DataFrame]) -> pd.DataFrame:
        if not self.models:
            self.train(history)
        if not self.models or self.scaler is None:
            return pd.DataFrame()
        rows = []
        for t, df in history.items():
            f = latest_features(df)
            if f is None:
                continue
            try:
                f = f.reindex(self.feature_cols).fillna(0).values.reshape(1, -1)
                f_scaled = self.scaler.transform(f)
                probs = []
                for name, model in self.models.items():
                    probs.append(float(model.predict_proba(f_scaled)[0, 1]))
                p_up = float(np.mean(probs)) if probs else 0.5
                rows.append({
                    "ticker": t,
                    "ml_prob_up": p_up,
                    "ml_prob_down": 1 - p_up,
                    "ml_score": round(p_up * 100, 2),
                    "ml_models_used": ",".join(self.models.keys()),
                })
            except Exception as e:
                logger.debug(f"ML predict fail {t}: {e}")
        return pd.DataFrame(rows)

    # ------------------------------------------------ persistence
    def save(self):
        joblib.dump({
            "models": self.models,
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "metrics": self.metrics,
        }, self.model_dir / "ml_ensemble.joblib")

    def load(self):
        path = self.model_dir / "ml_ensemble.joblib"
        if path.exists():
            obj = joblib.load(path)
            self.models = obj["models"]
            self.scaler = obj["scaler"]
            self.feature_cols = obj["feature_cols"]
            self.metrics = obj["metrics"]
            return True
        return False
