import json
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from feature_extractor import (
    extract_features_from_audio,
    FINAL_FEATURES,
    POLY_FEATURES,
    SUPPORTED_EXTENSIONS,
)


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "sound_classifier_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
SCALER_PARAMS_PATH = MODEL_DIR / "scaler_params.json"


app = FastAPI(
    title="Sound Recognition API",
    description="API для распознавания звуков по акустическим признакам",
    version="1.0.0",
)


model = None
class_names = None
scaler = None
feature_columns = None


@app.on_event("startup")
def load_artifacts():
    global model, class_names, scaler, feature_columns

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Файл классов не найден: {CLASS_NAMES_PATH}")

    if not SCALER_PARAMS_PATH.exists():
        raise FileNotFoundError(f"Файл scaler не найден: {SCALER_PARAMS_PATH}")

    model = keras.models.load_model(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    with open(SCALER_PARAMS_PATH, "r", encoding="utf-8") as f:
        scaler_params = json.load(f)

    feature_columns = scaler_params["feature_columns"]

    scaler = StandardScaler()
    scaler.mean_ = np.array(scaler_params["mean"])
    scaler.scale_ = np.array(scaler_params["scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(feature_columns)

    if feature_columns != FINAL_FEATURES:
        raise ValueError(
            "Порядок признаков в scaler_params.json не совпадает с FINAL_FEATURES. "
            "Проверь, что API и модель используют одинаковые признаки."
        )

    print("Модель успешно загружена")
    print("Классы:", class_names)
    print("Количество признаков:", len(feature_columns))


@app.get("/")
def root():
    return {
        "message": "Sound Recognition API работает",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "features_count": len(feature_columns) if feature_columns else None,
        "classes": class_names,
    }


@app.post("/predict")
async def predict_sound(file: UploadFile = File(...)):
    file_extension = Path(file.filename).suffix.lower()

    if file_extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Неподдерживаемый формат файла. Можно: {SUPPORTED_EXTENSIONS}"
        )

    try:
        file_bytes = await file.read()

        if len(file_bytes) == 0:
            raise HTTPException(
                status_code=400,
                detail="Загруженный файл пустой"
            )

        temp_file_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
                temp_file.write(file_bytes)
                temp_file_path = temp_file.name

            features_dict = extract_features_from_audio(temp_file_path)

        finally:
            if temp_file_path and Path(temp_file_path).exists():
                Path(temp_file_path).unlink()

        features_vector = [
            features_dict[column]
            for column in feature_columns
        ]

        X = np.array([features_vector], dtype="float32")
        X_scaled = scaler.transform(X).astype("float32")

        probabilities = model.predict(X_scaled, verbose=0)[0]

        predicted_index = int(np.argmax(probabilities))
        predicted_class = class_names[predicted_index]

        signature = {
            key: round(features_dict[key], 6)
            for key in POLY_FEATURES
        }

        return {
            "filename": file.filename,
            "predicted_class": predicted_class,
            "probabilities": {
                class_name: round(float(probability), 6)
                for class_name, probability in zip(class_names, probabilities)
            },
            "signature": signature,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка при обработке файла: {str(error)}"
        )