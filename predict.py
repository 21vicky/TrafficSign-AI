
import os
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH = "models/traffic_sign_model.keras"
IMG_SIZE = (32, 32)

# Load trained model
model = load_model(MODEL_PATH)

# GTSRB class names
CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50",
    "Speed limit 60", "Speed limit 70", "Speed limit 80",
    "End of speed limit 80", "Speed limit 100", "Speed limit 120",
    "No passing", "No passing for vehicles over 3.5 tons",
    "Right-of-way at next intersection", "Priority road", "Yield",
    "Stop", "No vehicles", "Vehicles over 3.5 tons prohibited",
    "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 tons"
]

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    class_id = int(np.argmax(predictions))
    confidence = float(predictions[class_id]) * 100

    print("\nTraffic Sign Prediction")
    print("-----------------------")
    print("Class ID:", class_id)
    print("Sign:", CLASS_NAMES[class_id])
    print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    image_path = input("Enter traffic sign image path: ").strip().strip('"')

    if os.path.isfile(image_path):
        predict_image(image_path)
    else:
        print("Image file not found!")
