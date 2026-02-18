from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

try:
    from tf_keras.models import load_model
except ImportError:
    from keras.models import load_model

MODEL_PATH = Path("model/keras_model.h5")
LABELS_PATH = Path("model/labels.txt")

_recommendations = {
    "Sparrows": "Esto es lo que puedes dar a los gorriones: maíz partido, granos de cereales, avena, trigo, arroz e insectos secos.",
    "Pigeons": "Esto es lo que puedes dar a las palomas: garbanzos, trigo, cebada, semillas, trigo sarraceno, mijo, guisantes, lentejas y otros cereales en forma seca.",
}

_model = None
_class_names = None


def _load_model_and_labels():
    global _model, _class_names

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Modelo no encontrado en {MODEL_PATH}")
        _model = load_model(MODEL_PATH, compile=False)

    if _class_names is None:
        if not LABELS_PATH.exists():
            raise FileNotFoundError(f"Labels no encontrados en {LABELS_PATH}")
        with open(LABELS_PATH, "r") as f:
            _class_names = [c.strip() for c in f.readlines()]

    return _model, _class_names


def detect_bird(image_path: Path) -> tuple:
    model, class_names = _load_model_and_labels()

    image = Image.open(image_path).convert("RGB")
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array

    prediction = model.predict(data, verbose=0)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = float(prediction[0][index])

    clean_name = class_name[2:] if len(class_name) > 2 else class_name
    recommendation = _recommendations.get(clean_name, _recommendations.get("Pigeons"))

    return clean_name, confidence_score, recommendation
