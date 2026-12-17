import tensorflow as tf
import json
from model_cnn import build_mobilenet_model 
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os 
# os is imported to help you create directories if they don't exist

# --- Configuration Paths ---
DATA_DIR = "data/train"
CLASS_MAP_PATH = "models/class_mapping.json"
MODEL_SAVE_PATH = "models/deployment/model_fp32.h5" # Final model save path
BEST_WEIGHTS_PATH = "models/deployment/best_model_weights.h5" # Path for best weights via Checkpoint

# --- Hyperparameters ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 16 
EPOCHS = 100 # Set high, EarlyStopping will halt it

# Ensure the deployment directory exists
os.makedirs("models/deployment", exist_ok=True)

def train_model():
    """
    Train the MobileNetV2 model on your dataset with stability features and save the results.
    """
    
    # 1. Load the FULL dataset
    full_ds = tf.keras.preprocessing.image_dataset_from_directory(
        DATA_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    # 2. 🚀 CRITICAL FIX: Extract and Save Class Names IMMEDIATELY
    class_names = full_ds.class_names
    with open(CLASS_MAP_PATH, "w") as f:
        json.dump(class_names, f)
    print("Class mapping saved at:", CLASS_MAP_PATH)

    # 3. Split the Dataset into Training and Validation (80/20 split)
    
    # Calculate the total number of batches
    DATASET_SIZE_BATCHES = tf.data.experimental.cardinality(full_ds).numpy()
    
    # Define the sizes of the splits
    VAL_SPLIT = 0.2
    val_size_batches = int(DATASET_SIZE_BATCHES * VAL_SPLIT) 

    # Perform the split using .take() and .skip()
    val_ds = full_ds.take(val_size_batches)
    train_ds = full_ds.skip(val_size_batches)
    
    print(f"Dataset split: Training batches={tf.data.experimental.cardinality(train_ds).numpy()}, Validation batches={tf.data.experimental.cardinality(val_ds).numpy()}")

    # 4. Optimize Dataset Performance
    AUTOTUNE = tf.data.AUTOTUNE
    
    # Caching and shuffling improve performance
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # 5. Build and Compile the Model
    model = build_mobilenet_model(num_classes=len(class_names))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # 6. Define Callbacks for Robust Training (10/10 Feature)
    
    # Stops training when 'val_loss' does not improve after 5 epochs
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        mode='min',
        verbose=1,
        restore_best_weights=True 
    )

    # Saves the model's weights every time 'val_loss' reaches a new minimum
    model_checkpoint = ModelCheckpoint(
        filepath=BEST_WEIGHTS_PATH,
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=False, # Saves the entire model, not just weights
        mode='min',
        verbose=1
    )
    
    callbacks_list = [early_stopping, model_checkpoint]

    # 7. Train the Model
    print("Starting training...")
    model.fit(
        train_ds, 
        validation_data=val_ds, # Provide validation data for monitoring
        epochs=EPOCHS,          # Set to a high number, EarlyStopping manages the actual length
        callbacks=callbacks_list
    )
    print("Training completed!")

    # 8. Final Save
    # The ModelCheckpoint saved the best weights, but saving the whole model at the end
    # ensures you have the structure + best weights (due to restore_best_weights=True)
    model.save(MODEL_SAVE_PATH)
    print(f"Final model saved at: {MODEL_SAVE_PATH}")
    print(f"Best model weights are also saved separately by the checkpoint.")

if __name__ == "__main__":
    train_model()