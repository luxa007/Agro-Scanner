from src.predict import predict_image

# Use your actual image
image_path = "data/train/Tomato___Healthy/image.png"

result = predict_image(image_path)
print(result)
