import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sample_data.csv"
FULL_DATA_CANDIDATES = [
    BASE_DIR / "full_data.csv",
    BASE_DIR / "listings_clean.csv",
    BASE_DIR / "midnorthcoast_listings.csv",
]
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

TARGET_CLF = "high_avail_90"
TARGET_REG = "avail_days_365"

BASE_NUM_FEATURES = [
    "accommodates",
    "baths_num",
    "bedrooms",
    "beds",
    "price_num",
    "minimum_nights",
    "maximum_nights",
    "cal_min_nights_mean_90",
    "cal_min_nights_spread_90",
    "cal_distinct_min_nights_365",
    "host_tenure_months_total",
    "host_listings_count",
    "calculated_host_listings_count",
    "host_is_superhost_bin",
    "host_identity_verified_bin",
    "amenities_count",
    "has_wifi",
    "has_ac",
    "has_pool",
    "has_kitchen",
    "has_parking",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "review_scores_rating",
    "review_scores_value",
    "review_rows_count",
    "avg_comment_len",
    "latitude",
    "longitude",
]

BASE_CAT_FEATURES = ["neighbourhood_cleansed", "room_type"]
RAW_INPUT_COLUMNS = BASE_NUM_FEATURES + BASE_CAT_FEATURES

ENGINEERED_NUM_FEATURES = [
    "price_per_guest",
    "amenity_flag_sum",
    "stay_flexibility_ratio",
]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds leak-free domain features derived from listing attributes."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        acc = pd.to_numeric(df.get("accommodates", 1.0), errors="coerce").fillna(1.0).clip(lower=1.0)
        price = pd.to_numeric(df.get("price_num", 300.0), errors="coerce").fillna(300.0).clip(lower=0.0)
        min_n = pd.to_numeric(df.get("minimum_nights", 2.0), errors="coerce").fillna(2.0).clip(lower=1.0)
        max_n = pd.to_numeric(df.get("maximum_nights", 365.0), errors="coerce").fillna(365.0)
        max_n = np.maximum(max_n, min_n)

        flag_cols = ["has_wifi", "has_ac", "has_pool", "has_kitchen", "has_parking"]
        flag_sum = np.zeros(len(df), dtype=float)
        for fc in flag_cols:
            if fc in df.columns:
                flag_sum += pd.to_numeric(df[fc], errors="coerce").fillna(0.0).to_numpy()

        df["price_per_guest"] = price / acc
        df["amenity_flag_sum"] = flag_sum
        df["stay_flexibility_ratio"] = np.log1p(max_n / min_n)
        return df


def resolve_training_data_path() -> tuple[Path, str]:
    for cand in FULL_DATA_CANDIDATES:
        if cand.exists() and cand.stat().st_size > 0:
            return cand, cand.name
    if DATA_PATH.exists():
        return DATA_PATH, DATA_PATH.name
    raise FileNotFoundError("No dataset found (expected sample_data.csv).")


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols),
    ])


def main() -> None:
    data_path, source_filename = resolve_training_data_path()
    df = pd.read_csv(data_path)

    missing_cols = [c for c in RAW_INPUT_COLUMNS + [TARGET_CLF, TARGET_REG] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    X = df[RAW_INPUT_COLUMNS].copy()
    y_clf = df[TARGET_CLF].astype(int)
    y_reg = df[TARGET_REG].astype(float)

    X_train, X_test, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
        X,
        y_clf,
        y_reg,
        test_size=0.20,
        random_state=42,
        stratify=y_clf,
    )

    all_num = BASE_NUM_FEATURES + ENGINEERED_NUM_FEATURES
    all_cat = BASE_CAT_FEATURES

    # Cross-validated hyperparameter selection for Random Forest Classifier (balanced class weights)
    cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_clf_params = {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 3}
    best_clf_score = -1.0
    for n_est in [150, 250]:
        for max_d in [6, 10, None]:
            for min_leaf in [2, 5]:
                cand_pipe = Pipeline([
                    ("fe", DomainFeatureEngineer()),
                    ("prep", build_preprocessor(all_num, all_cat)),
                    ("rf", RandomForestClassifier(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_leaf=min_leaf,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    )),
                ])
                scores = cross_val_score(cand_pipe, X_train, y_clf_train, cv=cv_clf, scoring="roc_auc")
                mean_auc = float(np.mean(scores))
                if mean_auc > best_clf_score:
                    best_clf_score = mean_auc
                    best_clf_params = {
                        "n_estimators": n_est,
                        "max_depth": max_d,
                        "min_samples_leaf": min_leaf,
                    }

    clf_pipeline = Pipeline([
        ("fe", DomainFeatureEngineer()),
        ("prep", build_preprocessor(all_num, all_cat)),
        ("rf", RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            **best_clf_params,
        )),
    ])
    clf_pipeline.fit(X_train, y_clf_train)

    # Tune probability threshold on out-of-fold probabilities in X_train to maximize F1 cleanly
    oof_probs = np.zeros(len(X_train), dtype=float)
    for tr_idx, val_idx in cv_clf.split(X_train, y_clf_train):
        fold_pipe = Pipeline([
            ("fe", DomainFeatureEngineer()),
            ("prep", build_preprocessor(all_num, all_cat)),
            ("rf", RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
                **best_clf_params,
            )),
        ])
        fold_pipe.fit(X_train.iloc[tr_idx], y_clf_train.iloc[tr_idx])
        oof_probs[val_idx] = fold_pipe.predict_proba(X_train.iloc[val_idx])[:, 1]

    best_threshold = 0.50
    best_oof_f1 = -1.0
    for thr in np.linspace(0.30, 0.70, 41):
        f1_cand = f1_score(y_clf_train, (oof_probs >= thr).astype(int), zero_division=0)
        if f1_cand > best_oof_f1:
            best_oof_f1 = float(f1_cand)
            best_threshold = round(float(thr), 2)

    # Majority-class baseline (most_frequent) evaluated on held-out test set
    majority_clf = DummyClassifier(strategy="most_frequent")
    majority_clf.fit(X_train, y_clf_train)
    maj_pred = majority_clf.predict(X_test)
    maj_prob = majority_clf.predict_proba(X_test)[:, 1] if majority_clf.predict_proba(X_test).shape[1] > 1 else np.zeros(len(X_test))

    y_clf_prob = clf_pipeline.predict_proba(X_test)[:, 1]
    y_clf_pred = (y_clf_prob >= best_threshold).astype(int)
    cm = confusion_matrix(y_clf_test, y_clf_pred).tolist()

    # Cross-validated hyperparameter selection for Random Forest Regressor
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)
    best_reg_params = {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 4}
    best_reg_rmse = float("inf")
    for n_est in [150, 250]:
        for max_d in [6, 10, None]:
            for min_leaf in [3, 6]:
                cand_reg = Pipeline([
                    ("fe", DomainFeatureEngineer()),
                    ("prep", build_preprocessor(all_num, all_cat)),
                    ("rf", RandomForestRegressor(
                        n_estimators=n_est,
                        max_depth=max_d,
                        min_samples_leaf=min_leaf,
                        random_state=42,
                        n_jobs=-1,
                    )),
                ])
                neg_mse = cross_val_score(cand_reg, X_train, y_reg_train, cv=cv_reg, scoring="neg_root_mean_squared_error")
                mean_rmse = float(-np.mean(neg_mse))
                if mean_rmse < best_reg_rmse:
                    best_reg_rmse = mean_rmse
                    best_reg_params = {
                        "n_estimators": n_est,
                        "max_depth": max_d,
                        "min_samples_leaf": min_leaf,
                    }

    reg_pipeline = Pipeline([
        ("fe", DomainFeatureEngineer()),
        ("prep", build_preprocessor(all_num, all_cat)),
        ("rf", RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **best_reg_params,
        )),
    ])
    reg_pipeline.fit(X_train, y_reg_train)
    y_reg_pred = np.clip(reg_pipeline.predict(X_test), 0.0, 365.0)

    # Mean-predictor baseline evaluated on held-out test set
    mean_reg = DummyRegressor(strategy="mean")
    mean_reg.fit(X_train, y_reg_train)
    mean_pred = mean_reg.predict(X_test)

    ohe = clf_pipeline.named_steps["prep"].named_transformers_["cat"].named_steps["encoder"]
    encoded_cat_names = list(ohe.get_feature_names_out(all_cat))
    transformed_names = all_num + encoded_cat_names

    clf_imp = clf_pipeline.named_steps["rf"].feature_importances_
    reg_imp = reg_pipeline.named_steps["rf"].feature_importances_

    top_clf_features = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(zip(transformed_names, clf_imp), key=lambda x: x[1], reverse=True)[:12]
    ]
    top_reg_features = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(zip(transformed_names, reg_imp), key=lambda x: x[1], reverse=True)[:12]
    ]

    bundle = {
        "clf_model": clf_pipeline,
        "reg_model": reg_pipeline,
        "feature_columns": RAW_INPUT_COLUMNS,
        "num_features": BASE_NUM_FEATURES,
        "cat_features": BASE_CAT_FEATURES,
        "target_clf": TARGET_CLF,
        "target_reg": TARGET_REG,
        "threshold": best_threshold,
        "source_file": source_filename,
    }
    joblib.dump(bundle, MODEL_PATH)

    metrics = {
        "region": "Mid North Coast, NSW, Australia",
        "source_file": source_filename,
        "evaluation_split": "held-out test set (80/20 stratified split, seed=42)",
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_test": round(float(np.mean(y_clf_test)), 4),
        "target_std_test": round(float(np.std(y_reg_test)), 2),
        "target_clf": TARGET_CLF,
        "target_reg": TARGET_REG,
        "threshold": best_threshold,
        "best_clf_params": best_clf_params,
        "best_reg_params": best_reg_params,
        "classification": {
            "model": {
                "accuracy": round(float(accuracy_score(y_clf_test, y_clf_pred)), 4),
                "precision": round(float(precision_score(y_clf_test, y_clf_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_clf_test, y_clf_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_clf_test, y_clf_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_clf_test, y_clf_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_clf_test, y_clf_prob)), 4),
                "confusion_matrix": cm,
            },
            "baseline_majority": {
                "accuracy": round(float(accuracy_score(y_clf_test, maj_pred)), 4),
                "precision": round(float(precision_score(y_clf_test, maj_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_clf_test, maj_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_clf_test, maj_pred, zero_division=0)), 4),
                "roc_auc": 0.5,
                "pr_auc": round(float(np.mean(y_clf_test)), 4),
            },
        },
        "regression": {
            "model": {
                "r2": round(float(r2_score(y_reg_test, y_reg_pred)), 4),
                "mae": round(float(mean_absolute_error(y_reg_test, y_reg_pred)), 2),
                "rmse": round(float(root_mean_squared_error(y_reg_test, y_reg_pred)), 2),
            },
            "baseline_mean": {
                "r2": 0.0,
                "mae": round(float(mean_absolute_error(y_reg_test, mean_pred)), 2),
                "rmse": round(float(root_mean_squared_error(y_reg_test, mean_pred)), 2),
            },
        },
        "actual_vs_predicted_sample": [
            {"actual": round(float(a), 1), "predicted": round(float(p), 1)}
            for a, p in zip(y_reg_test.iloc[:80], y_reg_pred[:80])
        ],
        "feature_importance_clf": top_clf_features,
        "feature_importance_reg": top_reg_features,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Trained on {source_filename} ({len(df)} rows); saved {MODEL_PATH.name} and {METRICS_PATH.name}.")


if __name__ == "__main__":
    main()