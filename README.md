# Agro Scanner

Agro Scanner identifies tomato leaf diseases from a photo. A convolutional neural network (CNN) classifies the leaf into 10 classes, and a FastAPI service returns the disease, a confidence score and basic treatment advice.

## Results

- Test set: 1,000 images, 10 classes (100 per class)
- Overall test accuracy: **90.9%**
- Strongest classes: Tomato Yellow Leaf Curl Virus, Tomato mosaic virus, healthy (F1 about 0.97)
- Weakest classes: Early blight (F1 0.81), Septoria leaf spot (F1 0.86)

These results come from a held-out test set. Accuracy on photos taken in real fields may be lower.

## Classes

Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites (two-spotted spider mite), Target spot, Tomato Yellow Leaf Curl Virus, Tomato mosaic virus, Healthy.

## Dataset

Images come from Kaggle: a Kaggle tomato leaf disease dataset (exact name to be added).
Split into train and test folders with `split_data.py`, in the layout `data/train/<class>/` and `data/test/<class>/`.

## Project structure

- `src/train.py`: model training
- `src/model_cnn.py`: CNN definition
- `src/evaluate.py`: test-set evaluation and classification report
- `src/predict.py`: single-image prediction
- `api/routes/predict.py`: prediction route
- `api/recommendations.json`: advice for each class
- `app.py`: FastAPI application
- `models/deployment/`: trained model files
- `split_data.py`: train/test split

## Setup

Install the dependencies:

    pip install -r requirements.txt

A CPU with AVX support or a GPU is needed to run TensorFlow. The model was evaluated on a Google Colab T4 GPU.

The saved model is loaded with legacy Keras (`tf_keras`), which `src/predict.py` and `src/evaluate.py` enable automatically.

## Usage

Evaluate the model:

    python src/evaluate.py

Run the API:

    uvicorn app:app --reload

Send a leaf image to `POST /api/predict` (form field name: `file`). The response contains the disease, the confidence and a recommendation.

## Limitations

- Trained only on tomato leaves, so other plants are not supported.
- Recommendations are general guidance. Confirm treatment with local agricultural advice.

## License

See the LICENSE file.
