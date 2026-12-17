import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import numpy as np
import json
from pathlib import Path

# Paths
MODEL_PATH = Path("models/deployment/model_fp32.h5")
CLASS_MAP_PATH = Path("models/class_mapping.json")

# Load model
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {e}")

# Load class names
if not CLASS_MAP_PATH.exists():
    raise FileNotFoundError(f"Class mapping file not found at {CLASS_MAP_PATH}")
with open(CLASS_MAP_PATH) as f:
    class_names = json.load(f)

def predict_image(img_path: str) -> dict:
    """
    Predicts the class of a single image.
    
    Args:
        img_path (str): Path to the image file.
    
    Returns:
        dict: {'class': predicted_class_name, 'confidence': probability}
    """
    img_path = Path(img_path)
    if not img_path.exists():
        return {"error": f"Image not found: {img_path}"}

    # Load and preprocess image
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    predictions = model.predict(img_array)
    idx = np.argmax(predictions)
    confidence = float(predictions[0][idx])

    return {"class": class_names[idx], "confidence": confidence}

# Example usage
if __name__ == "__main__":
    sample_image = "data/train/Tomato___healthy/your_image.png"
    result = predict_image(sample_image)
    print(result)
