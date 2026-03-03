import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
import joblib

warnings.filterwarnings("ignore")

# ================================
# CONFUSION MATRIX PLOTTER
# ================================
def plot_confusion_matrix_figure(y_true, y_pred, model_name, filename):
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["LOW", "MEDIUM", "HIGH"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.xticks(np.arange(len(labels)), labels)
    plt.yticks(np.arange(len(labels)), labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=300)
    plt.close()

# ================================
# PATHS
# ================================
DATA_PATH = "C:\\Users\\Acer\\OneDrive\\Documents\\WHO_Road_Accident.xlsx"
OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
MODEL_DIR = os.path.join(OUT_DIR, "models")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ================================
# 1) LOAD DATA
# ================================
def load_who_excel(path: str) -> dict:
    xl = pd.ExcelFile(path)
    sheets = {
        "RS_196": pd.read_excel(path, sheet_name="RS_196_Deaths"),
        "RS_198": pd.read_excel(path, sheet_name="RS_198_DeathRate"),
        "RS_246": pd.read_excel(path, sheet_name="RS_246_RoadUserType"),
    }
    return sheets


# ================================
# 2) CLEANING FUNCTIONS
# ================================
def clean_base(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    df = df.copy()

    if "SpatialLevel" in df.columns:
        df = df[df["SpatialLevel"].astype(str).str.upper() == "COUNTRY"]

    df = df.rename(columns={
        "LocationCode": "iso3",
        "Year": "year",
        "Value": value_name
    })

    df = df[["iso3", "year", value_name]].dropna()

    df["year"] = df["year"].astype(int)
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")

    df = df.replace(["..", "NA", "N/A", ""], np.nan)
    df = df.dropna(subset=[value_name])
    df = df.drop_duplicates(subset=["iso3", "year"])

    return df


def build_user_type_features(df246: pd.DataFrame) -> pd.DataFrame:
    df = df246.copy()

    if "SpatialLevel" in df.columns:
        df = df[df["SpatialLevel"].astype(str).str.upper() == "COUNTRY"]

    df = df.rename(columns={
        "LocationCode": "iso3",
        "Year": "year",
        "Value": "pct"
    })

    df = df.replace(["..", "NA", "N/A", ""], np.nan)

    df["pct"] = pd.to_numeric(df["pct"], errors="coerce")
    df = df.dropna(subset=["pct"])

    rut_col = "RoadUserType"

    wide = df.pivot_table(
        index=["iso3", "year"],
        columns=rut_col,
        values="pct",
        aggfunc="mean"
    ).reset_index()

    wide.columns = [str(c).strip().lower().replace(" ", "_") for c in wide.columns]
    return wide


# ================================
# 3) MERGE
# ================================
def build_merged_dataset(sheets: dict) -> pd.DataFrame:
    rs196 = clean_base(sheets["RS_196"], "deaths_est")
    rs198 = clean_base(sheets["RS_198"], "death_rate")
    rs246 = build_user_type_features(sheets["RS_246"])

    merged = rs198.merge(rs196, on=["iso3", "year"], how="left")
    merged = merged.merge(rs246, on=["iso3", "year"], how="left")

    # ================================
    # FIX ISO3 + YEAR FORMATTING
    # ================================
    merged["iso3"] = merged["iso3"].astype(str).str.strip().str.upper()
    merged["year"] = pd.to_numeric(merged["year"], errors="coerce")

    merged = merged.dropna(subset=["year"])
    merged["year"] = merged["year"].astype(int)

    return merged

# ================================
#  FIGURE 7: ROAD USER TYPE DISTRIBUTION
# ================================
def plot_road_user_distribution(rs246):
    if "SpatialLevel" in rs246.columns:
        rs246 = rs246[rs246["SpatialLevel"].astype(str).str.upper() == "COUNTRY"]

    rs246 = rs246.rename(columns={
        "LocationCode": "iso3",
        "Year": "year",
        "Value": "pct"
    })

    rs246["pct"] = pd.to_numeric(rs246["pct"], errors="coerce")
    rs246 = rs246.dropna(subset=["pct"])

    distribution = rs246.groupby("RoadUserType")["pct"].mean().sort_values(ascending=False)

    plt.figure(figsize=(10,6))
    distribution.plot(kind="bar")
    plt.title("Figure 7: Road User Type Distribution (Average % of Deaths)")
    plt.xlabel("Road User Type")
    plt.ylabel("Average Percentage of Deaths")
    plt.tight_layout()

    plt.savefig(os.path.join(FIG_DIR, "figure_7_road_user_distribution.png"), dpi=300)
    plt.close()

# ================================
# FINAL CLI INTERFACE (DISTINCTION VERSION)
# ================================
def run_cli(df, model, feature_cols):
    print("\n=== WHO Road Accident Risk Predictor ===")
    print("Type EXIT to stop.\n")

    while True:
        iso3 = input("Enter country ISO3 code: ").strip().upper()

        if iso3 == "EXIT":
            break

        try:
            year = int(input("Enter year: ").strip())
        except:
            print("Invalid year.\n")
            continue

        row = df[(df["iso3"] == iso3) & (df["year"] == year)]

        if row.empty:
            print("\nNo data found for this country-year combination.")
            print("--------------------------------------\n")
            continue

        X_row = row[feature_cols].apply(pd.to_numeric, errors="coerce")
        X_row = X_row.fillna(df[feature_cols].median(numeric_only=True))

        prediction = model.predict(X_row)[0]

        death_rate = row["death_rate"].values[0]
        deaths = row["deaths_est"].values[0]

        print("\nPredicted Risk Level:", prediction)
        print("Death Rate:", round(death_rate, 2))
        print("Estimated Deaths:", int(deaths))

        print("\nRecommendations:")

        if prediction == "HIGH":
            print("1. Strengthen pedestrian and cyclist infrastructure")
            print("2. Enforce stricter traffic regulations")
            print("3. Increase public road safety awareness campaigns")

        elif prediction == "MEDIUM":
            print("1. Improve enforcement policies")
            print("2. Enhance traffic monitoring systems")
            print("3. Promote driver safety education")

        else:  # LOW
            print("1. Maintain current safety policies")
            print("2. Continue monitoring accident trends")
            print("3. Invest in preventive road safety measures")

        print("\n--------------------------------------\n")

# ================================
# 4) LABEL CREATION
# ================================
def add_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    q1 = df["death_rate"].quantile(0.33)
    q2 = df["death_rate"].quantile(0.66)

    def label(x):
        if x <= q1:
            return "LOW"
        elif x <= q2:
            return "MEDIUM"
        else:
            return "HIGH"

    df["risk_level"] = df["death_rate"].apply(label)
    return df


# ================================
# 5) PREPARE ML DATA (CRITICAL FIX)
# ================================
def prepare_ml_data(df: pd.DataFrame):
    df = df.copy()

    feature_cols = [c for c in df.columns if c not in ["iso3", "year", "risk_level"]]
    X = df[feature_cols]

    # Replace bad values
    X = X.replace(["..", "NA", "N/A", ""], np.nan)
    X = X.replace([np.inf, -np.inf], np.nan)

    # Force numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Final fill
    X = X.fillna(X.median(numeric_only=True))

    y = df["risk_level"]

    return X, y

# ================================
# FIGURE 9: TRAINING & TUNING WORKFLOW
# ================================
def plot_training_tuning_workflow():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.figure(figsize=(10, 14))
    ax = plt.gca()
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 16)
    ax.axis("off")

    def box(x, y, w, h, text, fontsize=11):
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.4",
            linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(
            x + w/2,
            y + h/2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            wrap=True
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.3)
        )

    # Title
    ax.text(
        6, 15.3,
        "Figure 9: Model Training and Hyperparameter Tuning Workflow",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

    # Workflow steps
    box(2, 13.8, 8, 1.2, "Merged Dataset (RS_196 + RS_198 + RS_246)")
    box(2, 12.2, 8, 1.2, "Risk Label Creation (LOW / MEDIUM / HIGH)")
    box(2, 10.6, 8, 1.2, "Train-Test Split (Stratified 80/20)")

    box(1, 8.6, 4.5, 1.5,
        "Logistic Regression\nPipeline:\nImputer → StandardScaler → LogisticRegression")

    box(6.5, 8.6, 4.5, 1.5,
        "Random Forest\nGridSearchCV (5-fold)\nTune: n_estimators,\nmax_depth,\nmin_samples_split,\nmin_samples_leaf")

    box(2, 6.5, 8, 1.2,
        "Model Evaluation\nclassification_report\nConfusion Matrix\nROC Curve")

    box(2, 4.9, 8, 1.2,
        "Model Comparison\nSelect Best Model")

    box(2, 3.3, 8, 1.2,
        "Save Best Model (best_model.joblib)")

    # Arrows
    arrow(6, 13.8, 6, 13.2)
    arrow(6, 12.2, 6, 11.6)
    arrow(6, 10.6, 6, 9.9)

    arrow(6, 9.9, 3.25, 9.4)
    arrow(6, 9.9, 8.75, 9.4)

    arrow(3.25, 8.6, 6, 7.7)
    arrow(8.75, 8.6, 6, 7.7)

    arrow(6, 6.5, 6, 6.0)
    arrow(6, 4.9, 6, 4.4)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure_9_training_tuning_workflow.png"), dpi=300)
    plt.close()


# ================================
# 6) MODELS
# ================================
def train_logistic_regression(X_train, y_train):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000))
    ])
    model.fit(X_train, y_train)
    return model


def train_random_forest_tuned(X_train, y_train):
    rf = RandomForestClassifier(random_state=42, class_weight="balanced")

    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 8],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    grid = GridSearchCV(
        rf, param_grid=param_grid, cv=5,
        scoring="f1_macro", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_



def plot_missing_heatmap(df):
    """
    Generates missing value heatmap BEFORE imputation.
    This reflects the merged dataset structure used for modeling.
    """

    # Create binary matrix (1 = missing, 0 = present)
    missing_matrix = df.isnull().astype(int)

    plt.figure(figsize=(12, 6))
    plt.imshow(missing_matrix, aspect="auto")
    plt.title("Figure 4: Missing Value Heatmap (Merged Dataset Before Imputation)")
    plt.xlabel("Features")
    plt.ylabel("Records")
    plt.tight_layout()

    plt.savefig(os.path.join(FIG_DIR, "figure_4_missing_heatmap.png"), dpi=300)
    plt.close()

# ================================
# ROC CURVE (MULTI-CLASS)
# ================================
def plot_roc_curve_multiclass(model, X_test, y_test, filename):
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc
    import matplotlib.pyplot as plt
    import numpy as np

    classes = ["LOW", "MEDIUM", "HIGH"]

    # Convert labels to binary format
    y_test_bin = label_binarize(y_test, classes=classes)

    # Get prediction probabilities
    y_score = model.predict_proba(X_test)

    plt.figure(figsize=(7, 6))

    for i, class_label in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, label=f"{class_label} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (One-vs-Rest)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(os.path.join(FIG_DIR, filename), dpi=300)
    plt.close()


# ================================
# MAIN
# ================================
def main():
    # ================================
    # LOAD + PREPROCESS DATA
    # ================================
    sheets = load_who_excel(DATA_PATH)
    df = build_merged_dataset(sheets)
    df = add_risk_labels(df)

    # Generate Figures
    plot_missing_heatmap(df)
    plot_road_user_distribution(sheets["RS_246"])
    plot_training_tuning_workflow()
    # Generate ROC Curve (Random Forest)
    

    df.to_csv(os.path.join(OUT_DIR, "merged_dataset.csv"), index=False)

    # ================================
    # PREPARE ML DATA
    # ================================
    X, y = prepare_ml_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Any NaN left in training data:", np.isnan(X_train).sum().sum())

    # ================================
    # TRAIN MODELS
    # ================================
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model, best_params = train_random_forest_tuned(X_train, y_train)

    print("\nBest RF Params:", best_params)

    print("\nLogistic Regression Report:")
    print(classification_report(y_test, lr_model.predict(X_test)))

    print("\nRandom Forest Report:")
    print(classification_report(y_test, rf_model.predict(X_test)))

    plot_confusion_matrix_figure(
    y_test,
    lr_model.predict(X_test),
    "Logistic Regression",
    "figure_10_lr_confusion_matrix.png"
    )

    plot_confusion_matrix_figure(
    y_test,
    rf_model.predict(X_test),
    "Random Forest",
    "figure_11_rf_confusion_matrix.png"
)
    plot_roc_curve_multiclass(
    rf_model,
    X_test,
    y_test,
    "figure_12_roc_curve.png"
)

    # ================================
    # SAVE MODEL
    # ================================
    joblib.dump(rf_model, os.path.join(MODEL_DIR, "best_model.joblib"))
    print("\nModel saved successfully.")

    # ================================
    # RUN CLI INTERFACE (VERY IMPORTANT)
    # ================================
    feature_cols = X.columns.tolist()
    run_cli(df, rf_model, feature_cols)


if __name__ == "__main__":
    main()