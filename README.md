# 🚦 TrafficSign AI
### Intelligent Traffic Sign Recognition Using CNN Deep Learning

TrafficSign AI is a computer vision project that recognizes and classifies traffic signs using a Convolutional Neural Network (CNN). It identifies traffic signs from uploaded images and predicts the most likely class among 43 traffic sign categories.

Built with Python, TensorFlow, Keras and Streamlit.

---

## 📸 Screenshots

### 1. Main Dashboard

![TrafficSign AI Dashboard](assets/dashboard.png)

### 2. Traffic Sign Prediction

![Traffic Sign Prediction](assets/prediction.png)

### 3. Model Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.png)

---

## ✨ Features

- Recognition of 43 traffic sign classes.
- CNN-based image classification.
- Upload images in JPG, JPEG, PNG and PPM formats.
- Display predicted traffic sign and confidence score.
- Top 3 prediction results.
- Interactive Streamlit dashboard.
- Animated user interface.
- Official test dataset evaluation.
- Confusion matrix visualization.
- Model performance metrics.

---

## 🔄 Project Workflow

The following diagram explains the complete project pipeline, from dataset preparation to prediction.

```mermaid
flowchart TD
    A["GTSRB Dataset"] --> B["Data Loading"]
    B --> C["Image Preprocessing"]
    C --> D["Resize to 32x32"]
    D --> E["Normalize Pixel Values"]
    E --> F["CNN Model Training"]
    F --> G["Trained Model"]
    G --> H["Model Evaluation"]
    H --> I["Official Test Dataset"]
    I --> J["Accuracy and Classification Report"]
    J --> K["Confusion Matrix"]
    G --> L["Streamlit Application"]
    L --> M["Upload Traffic Sign Image"]
    M --> N["Image Preprocessing"]
    N --> O["CNN Prediction"]
    O --> P["Top 3 Predictions"]
    P --> Q["Display Results"]
```

---

## 🧠 CNN Model Architecture

The project uses a Convolutional Neural Network to learn visual patterns from traffic sign images.

```mermaid
flowchart TD
    A["Input Image (32 x 32 x 3)"] --> B["Convolution Layer"]
    B --> C["ReLU Activation"]
    C --> D["Pooling Layer"]
    D --> E["Convolution Layer"]
    E --> F["ReLU Activation"]
    F --> G["Pooling Layer"]
    G --> H["Flatten"]
    H --> I["Dense Layer"]
    I --> J["Output Layer"]
    J --> K["43 Class Predictions"]
```

---

## 📊 Model Performance

Evaluated on the official GTSRB test dataset.

| Evaluation Metric | Result |
|---|---:|
| Validation Accuracy | 99.40% |
| Official Test Accuracy | 96.00% |
| Macro Precision | 0.95 |
| Macro Recall | 0.94 |
| Macro F1-Score | 0.94 |
| Weighted F1-Score | 0.96 |

### Dataset Statistics

| Dataset | Images |
|---|---:|
| Training Images | 39,209 |
| Official Test Images | 12,630 |
| Traffic Sign Classes | 43 |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow | Deep Learning |
| Keras | CNN Model |
| NumPy | Numerical Operations |
| Pillow | Image Processing |
| Matplotlib | Data Visualization |
| Scikit-learn | Model Evaluation |
| Streamlit | Web Application |

---

## 📁 Project Structure

```text
TrafficSign-AI/
│
├── app.py
├── train.py
├── predict.py
├── test.py
├── plot_confusion.py
│
├── models/
│   ├── traffic_sign_model.keras
│   └── class_names.json
│
├── dataset/
│   └── GTSRB/
│
├── assets/
│   ├── dashboard.png
│   ├── prediction.png
│   └── confusion_matrix.png
│
├── confusion_matrix.csv
├── classification_report.txt
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/21vicky/TrafficSign-AI.git
cd TrafficSign-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🧪 Model Training and Testing

Train the CNN model:

```bash
python train.py
```

Evaluate the model:

```bash
python test.py
```

Generate the confusion matrix:

```bash
python plot_confusion.py
```

**Note:** The trained model and dataset must be available in their expected directories. If they are not included in the repository, download or generate them before running the application.

---

## 🎯 Project Objectives

- Understand computer vision fundamentals.
- Build and train a CNN classification model.
- Process and classify real-world image data.
- Evaluate model performance using an official test dataset.
- Deploy a trained model using Streamlit.
- Build an end-to-end AI application.

---

## 🚀 Future Enhancements

- Real-time traffic sign recognition using webcam.
- Improve predictions on low-quality images.
- Explore YOLO-based traffic sign detection.
- Deploy the application online.
- Add multilingual traffic sign descriptions.

---

## 👨‍💻 Author

**Vignesh U.**

GitHub: [@21vicky](https://github.com/21vicky)

---

⭐ If you find this project interesting, consider giving it a star!

**Built with Python, TensorFlow, CNN and Streamlit.**