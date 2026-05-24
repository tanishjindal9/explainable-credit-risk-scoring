import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from config import (
    DATA_PATH,
    PROCESSED_DATA_PATH,
    MODELS_DIR,
    TABLES_DIR,
    TARGET,
    FEATURES_WITH_GRADE,
    FEATURES_WITHOUT_GRADE,
    NUMERIC_FEATURES_WITH_GRADE,
    CATEGORICAL_FEATURES_WITH_GRADE,
    NUMERIC_FEATURES_WITHOUT_GRADE,
    CATEGORICAL_FEATURES_WITHOUT_GRADE,
    MODEL_WITH_GRADE_PATH,
    MODEL_WITHOUT_GRADE_PATH,
    CALIBRATED_MODEL_PATH,
    THRESHOLD_PATH,
    RANDOM_STATE,
)

from data_processing import load_data, clean_data, validate_columns, split_features_target
from features import build_preprocessor
from evaluate import evaluate_model, evaluate_predictions
from threshold_analysis import evaluate_thresholds, select_threshold
from calibration import build_calibrated_model, calibration_metrics, get_calibration_curve
from fairness import group_fairness_metrics


def build_models(preprocessor, scale_pos_weight: float):
    """
    Build models for comparison.
    """

    models = {
        "Logistic Regression": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Decision Tree": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(
                max_depth=6,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "XGBoost": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
    }

    return models


def make_splits(df: pd.DataFrame):
    """
    Create train, validation and test splits.

    Train: 60%
    Validation: 20%
    Test: 20%
    """

    train_val_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df[TARGET]
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=df.loc[train_val_idx, TARGET]
    )

    return train_idx, val_idx, test_idx


def train_and_compare_feature_set(
    df: pd.DataFrame,
    feature_columns: list,
    numeric_features: list,
    categorical_features: list,
    train_idx,
    val_idx,
    feature_set_name: str
):
    """
    Train and compare models for a specific feature set.
    """

    X, y = split_features_target(df, feature_columns)

    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]

    X_val = X.loc[val_idx]
    y_val = y.loc[val_idx]

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    models = build_models(preprocessor, scale_pos_weight)

    results = []
    fitted_models = {}

    for model_name, model in models.items():
        print(f"Training {model_name} | Feature set: {feature_set_name}")

        model.fit(X_train, y_train)

        full_model_name = f"{model_name}_{feature_set_name}"

        metrics = evaluate_model(
            model=model,
            X=X_val,
            y=y_val,
            model_name=full_model_name,
            threshold=0.5
        )

        results.append(metrics)
        fitted_models[model_name] = model

    return fitted_models, pd.DataFrame(results)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    required_columns = list(set(FEATURES_WITH_GRADE + [TARGET]))

    df = load_data(DATA_PATH)
    validate_columns(df, required_columns)
    df = clean_data(df)

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print("Cleaned dataset shape:", df.shape)
    print("Target distribution:")
    print(df[TARGET].value_counts(normalize=True))

    train_idx, val_idx, test_idx = make_splits(df)

    # -------------------------------
    # 1. Train models WITH loan_grade
    # -------------------------------
    models_with_grade, results_with_grade = train_and_compare_feature_set(
        df=df,
        feature_columns=FEATURES_WITH_GRADE,
        numeric_features=NUMERIC_FEATURES_WITH_GRADE,
        categorical_features=CATEGORICAL_FEATURES_WITH_GRADE,
        train_idx=train_idx,
        val_idx=val_idx,
        feature_set_name="with_grade"
    )

    # -------------------------------
    # 2. Train models WITHOUT loan_grade
    # -------------------------------
    models_without_grade, results_without_grade = train_and_compare_feature_set(
        df=df,
        feature_columns=FEATURES_WITHOUT_GRADE,
        numeric_features=NUMERIC_FEATURES_WITHOUT_GRADE,
        categorical_features=CATEGORICAL_FEATURES_WITHOUT_GRADE,
        train_idx=train_idx,
        val_idx=val_idx,
        feature_set_name="without_grade"
    )

    model_comparison = pd.concat(
        [results_with_grade, results_without_grade],
        ignore_index=True
    )

    model_comparison.to_csv(TABLES_DIR / "model_comparison_validation.csv", index=False)

    print("\nValidation model comparison:")
    print(model_comparison.sort_values("PR_AUC", ascending=False))

    # Save XGBoost models for leakage comparison
    model_with_grade = models_with_grade["XGBoost"]
    model_without_grade = models_without_grade["XGBoost"]

    joblib.dump(model_with_grade, MODEL_WITH_GRADE_PATH)
    joblib.dump(model_without_grade, MODEL_WITHOUT_GRADE_PATH)

    # ----------------------------------------
    # 3. Select final model WITHOUT loan_grade
    # ----------------------------------------
    # This is more conservative because loan_grade may contain lender-created risk information.
    X_without, y = split_features_target(df, FEATURES_WITHOUT_GRADE)

    X_train = X_without.loc[train_idx]
    y_train = y.loc[train_idx]

    X_val = X_without.loc[val_idx]
    y_val = y.loc[val_idx]

    X_test = X_without.loc[test_idx]
    y_test = y.loc[test_idx]

    final_base_model = model_without_grade

    # ----------------------------------------
    # 4. Probability calibration
    # ----------------------------------------
    print("\nTraining calibrated model...")

    calibrated_model = build_calibrated_model(
        base_model=final_base_model,
        method="sigmoid",
        cv=5
    )

    calibrated_model.fit(X_train, y_train)

    joblib.dump(calibrated_model, CALIBRATED_MODEL_PATH)

    y_val_proba_uncalibrated = final_base_model.predict_proba(X_val)[:, 1]
    y_val_proba_calibrated = calibrated_model.predict_proba(X_val)[:, 1]

    calibration_results = calibration_metrics(
        y_true=y_val,
        y_proba_uncalibrated=y_val_proba_uncalibrated,
        y_proba_calibrated=y_val_proba_calibrated
    )

    calibration_results.to_csv(TABLES_DIR / "calibration_results_validation.csv", index=False)

    calibration_curve_df = get_calibration_curve(
        y_true=y_val,
        y_proba=y_val_proba_calibrated
    )

    calibration_curve_df.to_csv(TABLES_DIR / "calibration_curve_validation.csv", index=False)

    print("\nCalibration results:")
    print(calibration_results)

    # ----------------------------------------
    # 5. Threshold optimisation on validation set
    # ----------------------------------------
    threshold_df = evaluate_thresholds(
        y_true=y_val,
        y_proba=y_val_proba_calibrated,
        model_name="Calibrated_XGBoost_without_grade"
    )

    threshold_df.to_csv(TABLES_DIR / "threshold_optimisation_validation.csv", index=False)

    selected_threshold = select_threshold(threshold_df, min_recall=0.75)

    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"selected_threshold": selected_threshold}, f, indent=4)

    print(f"\nSelected threshold: {selected_threshold}")

    # ----------------------------------------
    # 6. Final test evaluation
    # ----------------------------------------
    y_test_proba = calibrated_model.predict_proba(X_test)[:, 1]

    final_test_results = evaluate_predictions(
        y_true=y_test,
        y_proba=y_test_proba,
        threshold=selected_threshold,
        model_name="Final_Calibrated_XGBoost_without_grade"
    )

    final_test_df = pd.DataFrame([final_test_results])
    final_test_df.to_csv(TABLES_DIR / "final_test_results.csv", index=False)

    print("\nFinal test results:")
    print(final_test_df)

    # ----------------------------------------
    # 7. Error analysis
    # ----------------------------------------
    y_test_pred = (y_test_proba >= selected_threshold).astype(int)

    error_df = X_test.copy()
    error_df["y_true"] = y_test.values
    error_df["y_pred"] = y_test_pred
    error_df["default_probability"] = y_test_proba

    false_positives = error_df[
        (error_df["y_true"] == 0) & (error_df["y_pred"] == 1)
    ]

    false_negatives = error_df[
        (error_df["y_true"] == 1) & (error_df["y_pred"] == 0)
    ]

    false_positives.to_csv(TABLES_DIR / "false_positives.csv", index=False)
    false_negatives.to_csv(TABLES_DIR / "false_negatives.csv", index=False)

    print(f"\nFalse positives saved: {len(false_positives)}")
    print(f"False negatives saved: {len(false_negatives)}")

    # ----------------------------------------
    # 8. Fairness / group analysis
    # ----------------------------------------
    fairness_df = error_df.copy()

    fairness_df["age_band"] = pd.cut(
        fairness_df["person_age"],
        bins=[17, 25, 35, 50, 100],
        labels=["18-25", "26-35", "36-50", "50+"]
    )

    fairness_df["income_band"] = pd.qcut(
        fairness_df["person_income"],
        q=4,
        duplicates="drop"
    ).astype(str)

    group_columns = [
        "person_home_ownership",
        "loan_intent",
        "cb_person_default_on_file",
        "age_band",
        "income_band"
    ]

    fairness_results = []

    for group_col in group_columns:
        group_result = group_fairness_metrics(
            data=fairness_df,
            group_col=group_col,
            y_true_col="y_true",
            y_pred_col="y_pred"
        )

        group_result.to_csv(TABLES_DIR / f"fairness_{group_col}.csv", index=False)
        fairness_results.append(group_result)

    all_fairness = pd.concat(fairness_results, ignore_index=True)
    all_fairness.to_csv(TABLES_DIR / "fairness_all_groups.csv", index=False)

    print("\nTraining pipeline completed successfully.")


if __name__ == "__main__":
    main()