
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "GTSRB"
IMAGE_DIR = DATASET_DIR / "GTSRB" / "Final_Test" / "Images"
CSV_PATH = DATASET_DIR / "GT-final_test.csv"

MODEL_PATH = BASE_DIR / "models" / "traffic_sign_model.keras"

IMAGE_SIZE = (32, 32)
BATCH_SIZE = 32
NUM_CLASSES = 43


def main():

    print("\n🚦 TrafficSign AI - Model Evaluation")
    print("=" * 45)

    # Check paths
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Labels CSV not found: {CSV_PATH}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

    # Load model
    print("\nLoading trained model...")
    model = load_model(MODEL_PATH)

    y_true = []
    y_pred = []

    # Read actual test labels
    print("\nReading official test dataset...")

    with open(CSV_PATH, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file, delimiter=";")

        if "ClassId" not in reader.fieldnames:
            raise ValueError("ClassId column missing from test labels CSV!")

        batch_images = []
        batch_labels = []

        rows = list(reader)
        total = len(rows)

        print(f"Total test images: {total}")
        print("\nStarting predictions...\n")

        for index, row in enumerate(rows):

            filename = row["Filename"]
            class_id = int(row["ClassId"])

            image_path = IMAGE_DIR / filename

            if not image_path.exists():
                print(f"\nMissing image: {filename}")
                continue

            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.array(
                image,
                dtype=np.float32
            ) / 255.0

            batch_images.append(image_array)
            batch_labels.append(class_id)

            # Predict in batches to save RAM
            if len(batch_images) == BATCH_SIZE or index == total - 1:

                X_batch = np.array(batch_images, dtype=np.float32)

                predictions = model.predict(
                    X_batch,
                    verbose=0
                )

                predicted_classes = np.argmax(
                    predictions,
                    axis=1
                )

                y_true.extend(batch_labels)
                y_pred.extend(predicted_classes.tolist())

                batch_images.clear()
                batch_labels.clear()

            if (index + 1) % 500 == 0 or index + 1 == total:
                print(
                    f"Processed: {index + 1}/{total}",
                    end="\r"
                )

    # Check results
    if len(y_true) == 0:
        raise ValueError("No test images were processed!")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)

    correct = int(np.sum(y_true == y_pred))
    incorrect = int(np.sum(y_true != y_pred))

    print("\n\n" + "=" * 50)
    print("       FINAL TEST RESULTS")
    print("=" * 50)

    print(f"\nTotal images:          {len(y_true)}")
    print(f"Correct predictions:   {correct}")
    print(f"Incorrect predictions: {incorrect}")
    print(f"Test Accuracy:         {accuracy * 100:.2f}%")

    # Classification report
    print("\nCLASSIFICATION REPORT")
    print("=" * 50)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    print(report)

    # Save classification report
    report_path = BASE_DIR / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("TrafficSign AI - Test Evaluation\n")
        file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        file.write(report)

    # Save confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    np.savetxt(
        BASE_DIR / "confusion_matrix.csv",
        cm,
        delimiter=",",
        fmt="%d"
    )

    print("\nSaved files:")
    print("- classification_report.txt")
    print("- confusion_matrix.csv")

    print("\nEvaluation completed successfully! 🚀")


if __name__ == "__main__":
    main()
