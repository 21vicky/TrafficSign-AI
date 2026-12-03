# 🚦 TrafficSign AI – Project Workflow

This document explains the complete development workflow of TrafficSign AI, including dataset preparation, preprocessing, CNN training, evaluation, prediction and Streamlit deployment.

---

## 1. Project Overview

TrafficSign AI is an image classification application built using a Convolutional Neural Network (CNN).

The system recognizes 43 different traffic sign categories using the German Traffic Sign Recognition Benchmark (GTSRB) dataset.

## 2. Dataset Preparation

**Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)

Dataset information:

- Training images: 39,209
- Official test images: 12,630
- Number of classes: 43

The dataset contains traffic sign images representing different road instructions, speed limits and warnings.

## 3. Image Preprocessing

Before training, images are processed using Python and Pillow.

Preprocessing steps:

1. Load traffic sign images.
2. Convert images into RGB format.
3. Resize images to 32 × 32 pixels.
4. Convert images into NumPy arrays.
5. Normalize pixel values between 0 and 1.
6. Prepare image labels for model training.

## 4. CNN Model Training

The processed images are used to train a Convolutional Neural Network.

The CNN learns visual patterns such as:

- Shapes
- Edges
- Colors
- Traffic sign symbols
- Image features

The trained model is saved as:

`models/traffic_sign_model.keras`

## 5. Model Evaluation

The trained model is evaluated using the official GTSRB test dataset.

Evaluation metrics:

| Metric | Result |
|---|---:|
| Validation Accuracy | 99.40% |
| Test Accuracy | 96.00% |
| Macro Precision | 0.95 |
| Macro Recall | 0.94 |
| Macro F1-Score | 0.94 |

Additional evaluation outputs:

- Classification report
- Confusion matrix CSV
- Confusion matrix visualization

Generated files:

- `classification_report.txt`
- `confusion_matrix.csv`
- `confusion_matrix.png`

## 6. Traffic Sign Prediction

The prediction workflow is:

1. User uploads a traffic sign image.
2. Application reads the uploaded image.
3. Image is converted into RGB.
4. Image is resized to 32 × 32 pixels.
5. Pixel values are normalized.
6. The trained CNN model predicts the class.
7. The application extracts the Top 3 predictions.
8. Predicted sign and confidence scores are displayed.

## 7. Streamlit Application

The trained CNN model is integrated into a Streamlit dashboard.

Dashboard features:

- Image upload
- Traffic sign classification
- Prediction confidence
- Top 3 predictions
- Model performance metrics
- Confusion matrix visualization
- Animated user interface

Run the application:

```bash
streamlit run app.py
```

## 8. Complete Development Pipeline

```mermaid
flowchart TD
    A["GTSRB Dataset"] --> B["Dataset Preparation"]
    B --> C["Image Preprocessing"]
    C --> D["CNN Model Training"]
    D --> E["Trained Keras Model"]
    E --> F["Official Test Evaluation"]
    F --> G["Classification Report"]
    F --> H["Confusion Matrix"]
    E --> I["Streamlit Integration"]
    I --> J["Image Upload"]
    J --> K["Image Preprocessing"]
    K --> L["Traffic Sign Prediction"]
    L --> M["Top 3 Results"]
    M --> N["Dashboard Display"]
```

## 9. Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Pillow
- Matplotlib
- Scikit-learn
- Streamlit

## 10. Final Outcome

TrafficSign AI demonstrates an end-to-end deep learning workflow, from image dataset preparation and CNN training to model evaluation and interactive web application deployment.

The model achieved **96.00% accuracy on the official GTSRB test dataset**.

---

**Project:** TrafficSign AI  
**Author:** Vignesh U.  
**GitHub:** https://github.com/21vicky