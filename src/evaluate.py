import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import numpy as np
import json
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Configuration Paths ---
TEST_DATA_DIR = "data/test" # Directory holding the unseen test set
CLASS_MAP_PATH = "models/class_mapping.json"
# Load the best model saved by the ModelCheckpoint callback
MODEL_LOAD_PATH = "models/deployment/best_model_weights.h5" 

# --- Hyperparameters (Must match training script) ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 16 

def evaluate_model():
    """
    Loads the best trained model, evaluates it against the unseen test set, 
    and prints key performance metrics and the Confusion Matrix.
    """
    
    # Check if the model file exists before proceeding
    if not os.path.exists(MODEL_LOAD_PATH):
        print(f"ERROR: Model file not found at {MODEL_LOAD_PATH}.")
        print("Ensure your training script finished successfully.")
        return

    # 1. Load the Test Dataset
    print(f"Loading test data from: {TEST_DATA_DIR}...")
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DATA_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False # IMPORTANT: Do not shuffle the test set for correct metric calculation
    )

    # 2. Load Class Names
    with open(CLASS_MAP_PATH, "r") as f:
        class_names = json.load(f)
    print(f"Found {len(class_names)} classes.")

    # 3. Load the Trained Model
    model = tf.keras.models.load_model(MODEL_LOAD_PATH)
    print(f"Model successfully loaded from {MODEL_LOAD_PATH}.")

    # 4. Extract True Labels and Run Predictions
    print("Running predictions on the test set...")
    
    # Get true labels (y_true)
    y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0)

    # Get predictions (y_pred_probs)
    y_pred_probs = model.predict(test_ds)
    
    # Convert probabilities to predicted class indices (y_pred)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 5. Calculate and Print Metrics
    
    # Overall Accuracy
    overall_accuracy = accuracy_score(y_true, y_pred)
    print("\n" + "="*50)
    print(f"OVERALL TEST ACCURACY: {overall_accuracy:.4f}")
    print("="*50)

    # Classification Report (Precision, Recall, F1 for each class)
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # 6. Generate and Display Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues",
        xticklabels=class_names, 
        yticklabels=class_names
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.show()

if __name__ == "__main__":
    evaluate_model()