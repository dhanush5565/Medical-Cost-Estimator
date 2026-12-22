from pathlib import Path
import joblib
from model_utils import train_model

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance_sample.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

model, metrics = train_model(DATA_PATH)
joblib.dump(model, MODEL_DIR / "medical_cost_model.joblib")
joblib.dump(metrics, MODEL_DIR / "model_metrics.joblib")
print("Model training completed!")
print(f"Records: {metrics['rows']}")
print(f"MAE: ${metrics['mae']:,.2f}")
print(f"R2 score: {metrics['r2']:.3f}")
