from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["age", "bmi", "smoker"]
TARGET = "charges"

def train_model(data_path):
    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = df[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[("smoker", OneHotEncoder(handle_unknown="ignore"), ["smoker"])],
        remainder="passthrough",
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metrics = {
        "rows": len(df),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    return pipeline, metrics

def load_or_train_model(data_path, model_path):
    model_path = Path(model_path)
    metrics_path = model_path.with_name("model_metrics.joblib")
    if model_path.exists() and metrics_path.exists():
        return joblib.load(model_path), joblib.load(metrics_path)
    model, metrics = train_model(data_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(metrics, metrics_path)
    return model, metrics

def predict_cost(model, age, bmi, smoker):
    sample = pd.DataFrame([{"age": age, "bmi": bmi, "smoker": smoker}])
    return float(model.predict(sample)[0])
