@"

## Day 18 - TrafficSign AI 🚦

- Built CNN-based traffic sign recognition model.
- Achieved 99.40% validation accuracy.
- Implemented Streamlit dashboard.
- Added image upload and prediction results.
- Added Top 3 predictions with confidence scores.
- Working on independent test dataset evaluation.

"@ | Add-Content README.md


## Model Evaluation 🚦

| Metric | Result |
|---|---:|
| Validation Accuracy | 99.40% |
| Official Test Accuracy | 96.00% |
| Test Images | 12,630 |
| Traffic Sign Classes | 43 |
| Macro F1-score | 0.94 |
| Weighted F1-score | 0.96 |

### Evaluation Results
- Evaluated on the official GTSRB test dataset.
- Used batch prediction to reduce memory usage.
- Generated classification report.
- Generated confusion matrix.

### Technologies
Python, TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Streamlit.
