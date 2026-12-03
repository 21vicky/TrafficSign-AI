
import streamlit as st
import numpy as np
import hashlib
import time
import html
from pathlib import Path
from PIL import Image
from tensorflow.keras.models import load_model

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TrafficSign AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "traffic_sign_model.keras"
IMG_SIZE = (32, 32)
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"

# =========================================================
# TRAFFIC SIGN CLASSES - GTSRB (43 CLASSES)
# =========================================================

CLASS_NAMES = [
    "Speed limit 20",
    "Speed limit 30",
    "Speed limit 50",
    "Speed limit 60",
    "Speed limit 70",
    "Speed limit 80",
    "End of speed limit 80",
    "Speed limit 100",
    "Speed limit 120",
    "No passing",
    "No passing for vehicles over 3.5 tons",
    "Right-of-way at next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve left",
    "Dangerous curve right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 tons"
]

# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_traffic_model():
    return load_model(MODEL_PATH)


try:
    model = load_traffic_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.info("Check that models/traffic_sign_model.keras exists.")
    st.stop()


# =========================================================
# CUSTOM CSS AND ANIMATIONS
# =========================================================

st.html("""
<style>

.stApp {
    background: var(--background-color);
    color: var(--text-color);
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */

.hero {
    padding: 30px;
    border-radius: 20px;
    border: 1px solid var(--primary-color);
    background: linear-gradient(
        120deg,
        var(--secondary-background-color),
        rgba(50, 130, 220, 0.18),
        var(--secondary-background-color)
    );
    background-size: 200% 200%;
    animation: gradientMove 6s ease infinite;
    margin-bottom: 25px;
}

.hero-content {
    display: flex;
    align-items: center;
    gap: 18px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: var(--text-color);
    margin: 0 0 5px 0;
}

.hero p {
    color: var(--text-color);
    opacity: 0.78;
    font-size: 15px;
    margin: 5px 0;
}

/* Traffic light */

.traffic-light {
    display: flex;
    flex-direction: column;
    gap: 7px;
    padding: 10px;
    background: #172033;
    border: 2px solid #64748b;
    border-radius: 25px;
    flex-shrink: 0;
}

.light {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    opacity: 0.25;
}

.red-light {
    background: #ff3b4e;
    animation: redSignal 3s infinite;
}

.yellow-light {
    background: #ffca28;
    animation: yellowSignal 3s infinite;
}

.green-light {
    background: #20df85;
    animation: greenSignal 3s infinite;
}

@keyframes redSignal {
    0%, 30% {
        opacity: 1;
        box-shadow: 0 0 18px #ff3b4e;
    }
    31%, 100% {
        opacity: 0.25;
        box-shadow: none;
    }
}

@keyframes yellowSignal {
    0%, 30%, 61%, 100% {
        opacity: 0.25;
        box-shadow: none;
    }
    31%, 60% {
        opacity: 1;
        box-shadow: 0 0 18px #ffca28;
    }
}

@keyframes greenSignal {
    0%, 60% {
        opacity: 0.25;
        box-shadow: none;
    }
    61%, 100% {
        opacity: 1;
        box-shadow: 0 0 18px #20df85;
    }
}

@keyframes gradientMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.25);
    padding: 18px;
    border-radius: 15px;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    animation: fadeIn 0.8s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 22px rgba(50,130,220,0.15);
}

/* File uploader */

section[data-testid="stFileUploader"] {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 14px;
    padding: 15px;
}

section[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    background: var(--secondary-background-color);
    border: 1px dashed var(--primary-color);
    border-radius: 12px;
}

/* Buttons */

div.stButton > button {
    width: 100%;
    min-height: 48px;
    border-radius: 12px;
    font-weight: 700;
    transition: all 0.3s ease;
}

div.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 18px rgba(50,130,220,0.25);
}

/* Uploaded image */

div[data-testid="stImage"] img {
    border-radius: 15px;
    animation: fadeIn 0.7s ease;
}

/* Scanning animation */

.scan-box {
    position: relative;
    overflow: hidden;
    background: var(--secondary-background-color);
    border: 1px solid var(--primary-color);
    border-radius: 14px;
    padding: 20px;
    margin: 15px 0;
    min-height: 90px;
}

.scan-line {
    position: absolute;
    left: 0;
    top: 0;
    width: 100%;
    height: 3px;
    background: #20df85;
    box-shadow: 0 0 15px #20df85;
    animation: scanning 1.5s linear infinite;
}

@keyframes scanning {
    0% { top: 0; }
    100% { top: 100%; }
}

/* Prediction result */

.result {
    background: var(--secondary-background-color);
    border: 1px solid var(--primary-color);
    border-radius: 18px;
    padding: 25px;
    animation: resultReveal 0.7s ease,
               resultGlow 3s ease-in-out infinite;
}

.result-label {
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    opacity: 0.7;
}

.result-name {
    font-size: 28px;
    font-weight: 800;
    margin: 12px 0;
    color: var(--text-color);
}

.result-score {
    font-size: 42px;
    font-weight: 900;
    color: var(--primary-color);
    animation: scorePulse 2s ease-in-out infinite;
}

.result-description {
    font-size: 14px;
    opacity: 0.75;
    margin-top: 5px;
}

/* Top predictions */

.prediction-item {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    padding: 14px;
    margin: 10px 0;
    animation: slideUp 0.6s ease both;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.prediction-item:hover {
    transform: translateX(7px);
    box-shadow: 0 4px 15px rgba(50,130,220,0.18);
}

.prediction-rank {
    font-weight: 800;
}

.prediction-confidence {
    float: right;
    font-weight: 700;
    color: var(--primary-color);
}

/* Waiting panel */

.waiting-panel {
    background: var(--secondary-background-color);
    border: 1px dashed rgba(128,128,128,0.4);
    border-radius: 18px;
    padding: 35px 20px;
    text-align: center;
    animation: fadeIn 0.8s ease;
}

.waiting-icon {
    font-size: 42px;
    animation: waitingPulse 2s ease-in-out infinite;
}

/* Footer */

.footer {
    text-align: center;
    padding: 25px;
    opacity: 0.65;
    font-size: 13px;
}

/* Keyframes */

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes slideUp {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes resultReveal {
    from {
        opacity: 0;
        transform: scale(0.94);
    }
    to {
        opacity: 1;
        transform: scale(1);
    }
}

@keyframes resultGlow {
    0%, 100% {
        box-shadow: 0 0 5px rgba(50,130,220,0.12);
    }
    50% {
        box-shadow: 0 0 22px rgba(50,130,220,0.35);
    }
}

@keyframes scorePulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.06); }
}

@keyframes waitingPulse {
    0%, 100% {
        transform: scale(1);
        opacity: 0.7;
    }
    50% {
        transform: scale(1.12);
        opacity: 1;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}

</style>
""")


# =========================================================
# HEADER
# =========================================================

st.html("""
<div class="hero">
    <div class="hero-content">
        <div class="traffic-light">
            <div class="light red-light"></div>
            <div class="light yellow-light"></div>
            <div class="light green-light"></div>
        </div>

        <div>
            <h1>TrafficSign AI</h1>
            <p>Intelligent Traffic Sign Recognition System</p>
        </div>
    </div>

    <p>✨ Powered by CNN Deep Learning | 43 Traffic Sign Classes</p>
</div>
""")


# =========================================================
# DASHBOARD METRICS
# =========================================================

st.markdown("### 📊 Model Overview")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Validation Accuracy", "99.40%")

with m2:
    st.metric("Official Test Accuracy", "96.00%")

with m3:
    st.metric("Traffic Sign Classes", "43")

m4, m5 = st.columns(2)

with m4:
    st.metric("Training Images", "39,209")

with m5:
    st.metric("Official Test Images", "12,630")

st.divider()


# =========================================================
# MAIN DASHBOARD
# =========================================================

left, right = st.columns([1, 1], gap="large")


# =========================================================
# UPLOAD SECTION
# =========================================================

with left:

    st.markdown("### 📤 Upload Traffic Sign")
    st.caption("Supported formats: JPG, JPEG, PNG, PPM")

    uploaded_file = st.file_uploader(
        "Choose a traffic sign image",
        type=["jpg", "jpeg", "png", "ppm"],
        label_visibility="collapsed",
        key="traffic_upload"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            image_hash = hashlib.md5(
                uploaded_file.getvalue()
            ).hexdigest()

            if st.session_state.get("image_hash") != image_hash:
                st.session_state["image_hash"] = image_hash
                st.session_state.pop("prediction", None)

            st.image(
                image,
                caption="Uploaded Traffic Sign",
                width="stretch"
            )

            st.caption(
                f"Image dimensions: {image.width} × {image.height}px"
            )

            if st.button(
                "🔍 Analyze Traffic Sign",
                type="primary",
                use_container_width=True
            ):

                scan_placeholder = st.empty()

                scan_placeholder.html("""
                <div class="scan-box">
                    <div class="scan-line"></div>
                    <h4>🔍 AI Vision System Scanning...</h4>
                    <p>Detecting and analyzing traffic sign patterns.</p>
                </div>
                """)

                time.sleep(1.5)

                resized = image.resize(IMG_SIZE)

                image_array = np.array(
                    resized,
                    dtype=np.float32
                ) / 255.0

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                top_3 = np.argsort(predictions)[-3:][::-1]

                predicted_class = int(top_3[0])

                st.session_state["prediction"] = {
                    "name": CLASS_NAMES[predicted_class],
                    "class_id": predicted_class,
                    "confidence": float(
                        predictions[predicted_class]
                    ) * 100,
                    "top_3": [
                        {
                            "name": CLASS_NAMES[int(i)],
                            "confidence": float(predictions[i]) * 100
                        }
                        for i in top_3
                    ],
                    "filename": uploaded_file.name
                }

                scan_placeholder.empty()
                st.rerun()

        except Exception as error:
            st.error(f"Could not process this image: {error}")

    else:
        st.info("👆 Upload a traffic sign image to get started.")


# =========================================================
# PREDICTION RESULTS
# =========================================================

with right:

    st.markdown("### 🎯 Recognition Results")

    result = st.session_state.get("prediction")

    if result:

        safe_name = html.escape(result["name"])
        safe_filename = html.escape(result["filename"])

        st.html(f"""
        <div class="result">
            <div class="result-label">
                DETECTED TRAFFIC SIGN
            </div>

            <div class="result-name">
                {safe_name}
            </div>

            <div class="result-score">
                {result['confidence']:.2f}%
            </div>

            <div class="result-description">
                Prediction confidence
            </div>
        </div>
        """)

        st.write("")

        st.write(f"**Class ID:** {result['class_id']}")
        st.write(f"**Image:** {safe_filename}")

        st.markdown("#### 🏆 Top 3 Predictions")

        for rank, item in enumerate(result["top_3"], start=1):

            safe_prediction_name = html.escape(item["name"])

            st.html(f"""
            <div class="prediction-item">
                <span class="prediction-rank">
                    {rank}. {safe_prediction_name}
                </span>

                <span class="prediction-confidence">
                    {item['confidence']:.2f}%
                </span>
            </div>
            """)

            st.progress(
                min(max(item["confidence"] / 100, 0.0), 1.0)
            )

    else:

        st.html("""
        <div class="waiting-panel">
            <div class="waiting-icon">🚦</div>
            <h3>Waiting for image...</h3>
            <p>
                Your traffic sign prediction will appear here
                after you upload and analyze an image.
            </p>
        </div>
        """)


# =========================================================
# MODEL PERFORMANCE
# =========================================================

st.divider()

st.markdown("## 📈 Model Performance")

st.caption(
    "Evaluation results from the official GTSRB test dataset."
)

p1, p2, p3, p4 = st.columns(4)

with p1:
    st.metric("Test Accuracy", "96.00%")

with p2:
    st.metric("Macro Precision", "95%")

with p3:
    st.metric("Macro Recall", "94%")

with p4:
    st.metric("Macro F1 Score", "94%")

st.markdown("### 🔍 Confusion Matrix")

if CONFUSION_MATRIX_PATH.exists():

    st.image(
        str(CONFUSION_MATRIX_PATH),
        caption="GTSRB Official Test Dataset - 43 Classes",
        width="stretch"
    )

else:
    st.warning(
        "Confusion matrix image not found. "
        "Run python plot_confusion.py first."
    )

st.caption(
    "Note: Evaluation metrics represent overall model performance. "
    "Individual prediction confidence is calculated separately."
)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.html("""
<div class="footer">
    🚦 TrafficSign AI | CNN Deep Learning Model
    <br>
    Built with Python, TensorFlow & Streamlit
</div>
""")
