import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from config import (
    DATA_PATH,
    FIGURES_DIR,
    TABLES_DIR,
    TARGET,
    FEATURES_WITHOUT_GRADE,
    MODEL_WITHOUT_GRADE_PATH,
    RANDOM_STATE,
)

from data_processing import load_data, clean_data, split_features_target


def to_dataframe(transformed_data, feature_names):
    """
    Convert transformed matrix to DataFrame.
    """
    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    return pd.DataFrame(transformed_data, columns=feature_names)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(DATA_PATH)
    df = clean_data(df)

    X, y = split_features_target(df, FEATURES_WITHOUT_GRADE)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = joblib.load(MODEL_WITHOUT_GRADE_PATH)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_test_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    X_test_transformed_df = to_dataframe(X_test_transformed, feature_names)

    sample_df = X_test_transformed_df.sample(
        n=min(1000, len(X_test_transformed_df)),
        random_state=RANDOM_STATE
    )

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(sample_df)

    if isinstance(shap_values, list):
        shap_values_to_use = shap_values[1]
        expected_value = explainer.expected_value[1]
    else:
        shap_values_to_use = shap_values
        expected_value = explainer.expected_value

    # Global SHAP beeswarm plot
    shap.summary_plot(
        shap_values_to_use,
        sample_df,
        feature_names=sample_df.columns,
        show=False
    )
    plt.savefig(FIGURES_DIR / "shap_summary_beeswarm.png", bbox_inches="tight")
    plt.close()

    # Global SHAP bar plot
    shap.summary_plot(
        shap_values_to_use,
        sample_df,
        feature_names=sample_df.columns,
        plot_type="bar",
        show=False
    )
    plt.savefig(FIGURES_DIR / "shap_summary_bar.png", bbox_inches="tight")
    plt.close()

    # Save global importance as table
    mean_abs_shap = abs(shap_values_to_use).mean(axis=0)

    shap_importance = pd.DataFrame({
        "Feature": sample_df.columns,
        "Mean_Abs_SHAP": mean_abs_shap
    }).sort_values("Mean_Abs_SHAP", ascending=False)

    shap_importance.to_csv(TABLES_DIR / "shap_global_importance.csv", index=False)

    # Local explanation for one high-risk style example
    sample_index = 0

    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values_to_use[sample_index],
            base_values=expected_value,
            data=sample_df.iloc[sample_index],
            feature_names=sample_df.columns
        ),
        show=False
    )

    plt.savefig(FIGURES_DIR / "shap_local_waterfall.png", bbox_inches="tight")
    plt.close()

    print("SHAP explainability outputs saved successfully.")


if __name__ == "__main__":
    main()