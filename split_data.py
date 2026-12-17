import os
import random
import shutil

# Define paths
BASE_DIR = "data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")
SPLIT_RATIO = 0.10 # 10% for the test set

# Ensure test directories exist
os.makedirs(TEST_DIR, exist_ok=True)

for class_name in os.listdir(TRAIN_DIR):
    class_train_path = os.path.join(TRAIN_DIR, class_name)
    class_test_path = os.path.join(TEST_DIR, class_name)

    # Ensure the test class folder exists
    os.makedirs(class_test_path, exist_ok=True)

    # List all files and shuffle them randomly
    files = [f for f in os.listdir(class_train_path) if os.path.isfile(os.path.join(class_train_path, f))]
    random.shuffle(files)

    # Determine how many files to move
    num_to_move = int(len(files) * SPLIT_RATIO)
    files_to_move = files[:num_to_move]

    print(f"Moving {num_to_move} files from {class_name} to test set...")

    # Move the files
    for filename in files_to_move:
        src_path = os.path.join(class_train_path, filename)
        dest_path = os.path.join(class_test_path, filename)
        shutil.move(src_path, dest_path)

print("Test set creation complete.")