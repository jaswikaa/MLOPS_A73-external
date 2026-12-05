import os, json
import joblib
import pandas as pd
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.base import clone

DATA = "set4_air_quality.csv"
TARGET = "air_quality"
FEATURES = ["temperature_c", "humidity_pct", "pm25", "pm10", "no2", "wind_speed"]

def load_data(path=DATA):
    return pd.read_csv(path)

def preprocess_data(df):
    df = df.drop_duplicates().copy()
    X, y = df[FEATURES], df[TARGET]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    prep = ColumnTransformer([("num", numeric, FEATURES)])
    return X, y, prep

def train_and_evaluate():
    df = load_data()
    X, y, preprocessor = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    }
    os.makedirs("artifacts", exist_ok=True)
    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("Air_Quality_Classification")
    results, best_name, best_f1 = [], None, -1

    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("classifier", estimator)])
        if MLFLOW_AVAILABLE:
            run_context = mlflow.start_run(run_name=name)
        else:
            from contextlib import nullcontext
            run_context = nullcontext()
        with run_context:
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            metrics = {
                "accuracy": float(accuracy_score(y_test, pred)),
                "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
                "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
                "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0))
            }
            if MLFLOW_AVAILABLE:
                mlflow.log_param("model", name)
                mlflow.log_param("test_size", 0.2)
                mlflow.log_param("random_state", 42)
                if name == "RandomForest":
                    mlflow.log_param("n_estimators", 200)
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(pipeline, artifact_path="model")
            results.append({"model": name, **metrics})
            if metrics["macro_f1"] > best_f1:
                best_f1, best_name = metrics["macro_f1"], name
                joblib.dump(pipeline, "artifacts/best_model.joblib")
                with open("artifacts/model_info.json", "w") as f:
                    json.dump({"model": best_name, "metrics": metrics}, f, indent=2)
            print(f"\n{name}\n", classification_report(y_test, pred, zero_division=0))
            cm = confusion_matrix(y_test, pred, labels=["good", "moderate", "poor"])
            print("Confusion matrix (good, moderate, poor):\n", cm)
            if metrics["macro_f1"] >= best_f1:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(5, 4))
                plt.imshow(cm)
                plt.title("Random Forest Confusion Matrix")
                plt.xlabel("Predicted")
                plt.ylabel("Actual")
                plt.xticks(range(3), ["good", "moderate", "poor"])
                plt.yticks(range(3), ["good", "moderate", "poor"])
                for i in range(3):
                    for j in range(3):
                        plt.text(j, i, cm[i, j], ha="center", va="center")
                plt.tight_layout()
                plt.savefig("artifacts/confusion_matrix.png")
                plt.close()

    pd.DataFrame(results).to_csv("artifacts/model_comparison.csv", index=False)
    print("\nComparison:\n", pd.DataFrame(results).to_string(index=False))
    print("\nSelected model:", best_name)
    if not MLFLOW_AVAILABLE:
        print("\nMLflow is not installed in this runtime. Install requirements.txt to enable tracking.")
    return results

if __name__ == "__main__":
    train_and_evaluate()
