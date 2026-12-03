# ♻️ Waste Classification for Smart Recycling

An AI-powered waste classification system that identifies waste categories using deep learning and provides suitable recycling recommendations.

## 📌 Project Overview

Waste segregation is an important step toward sustainable waste management. This project uses Convolutional Neural Networks (CNN) and transfer learning with MobileNetV2 to classify waste images into six categories.

The application allows users to upload an image, view the predicted category and confidence score, and receive a corresponding recycling recommendation.

## 🎯 Objectives

- Classify waste images into six categories.
- Implement and compare Custom CNN and MobileNetV2.
- Evaluate models using standard classification metrics.
- Build an interactive waste classification application.
- Provide recycling recommendations based on predicted categories.

## 🗂️ Dataset

The project uses a garbage classification dataset containing 2,527 images across six classes.

| Category | Images |
|---|---:|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |
| **Total** | **2,527** |

### Dataset Split

| Split | Images |
|---|---:|
| Training | 1,768 |
| Validation | 379 |
| Testing | 380 |
| **Total** | **2,527** |

The same dataset split was used for both models to ensure a fair comparison.

## 🧠 Models Implemented

### 1. Custom CNN

A custom convolutional neural network developed with:
- Convolutional layers
- Batch Normalization
- ReLU activation
- Max Pooling
- Global Average Pooling
- Dropout
- Dense classification layer

### 2. MobileNetV2

A transfer learning approach using ImageNet-pretrained MobileNetV2.

The pretrained feature extractor was frozen during training, while a custom classification head was trained for the six waste categories.

## 📊 Model Comparison

Both models were evaluated using the same 380 test images.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 18.68% | **83.16%** |
| Macro Precision | 13.19% | **80.48%** |
| Macro Recall | 21.83% | **79.73%** |
| Macro F1-score | 14.13% | **79.93%** |
| Training Time | 9.32 min | 9.14 min |
| Inference Time/Image | **7.81 ms** | 18.92 ms |

### Experimental Conclusion

MobileNetV2 significantly outperformed the Custom CNN in classification performance.

MobileNetV2 achieved:
- 83.16% test accuracy.
- 79.93% macro F1-score.
- More balanced classification performance across the six categories.

Therefore, MobileNetV2 was selected for the final application.

## ⚙️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow
- MobileNetV2
- Convolutional Neural Networks

## ♻️ Application Features

- Upload waste images.
- Predict one of six waste categories.
- Display prediction confidence.
- Display the top three predictions.
- Generate category-specific recycling recommendations.
- Interactive Streamlit interface.

## 🏗️ Project Structure

```text
Waste-Classification-Smart-Recycling/
│
├── app.py
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── custom_cnn_best.keras
│   ├── custom_cnn_initial.keras
│   ├── mobilenetv2_best.keras
│   └── mobilenetv2_initial.keras
│
├── evaluation/
│   ├── custom_cnn_metrics.json
│   ├── mobilenetv2_metrics.json
│   ├── model_comparison.csv
│   └── model_comparison.json
│
├── outputs/
│   └── graphs/
│
└── src/
    ├── analyze_dataset.py
    ├── split_dataset.py
    ├── custom_cnn.py
    ├── train_custom_cnn.py
    ├── evaluate_custom_cnn.py
    ├── mobilenet_model.py
    ├── train_mobilenet.py
    ├── evaluate_mobilenet.py
    ├── compare_models.py
    └── recycling_guide.py
```

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/gayathriravikumar10a-dotcom/Waste-Classification-Smart-Recycling.git
cd Waste-Classification-Smart-Recycling
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install the required packages:

```bash
pip install tensorflow==2.16.1 numpy==1.26.4 streamlit==1.42.2 pillow pandas scikit-learn matplotlib
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

**Note:** The trained model files are included in the repository. The original image dataset is not included and must be obtained separately if you want to reproduce training.

## 📈 Evaluation Metrics

The project uses:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Training Time
- Inference Time per Image
- Confusion Matrix
- Classification Report

## ⚠️ Limitations

- The system performs single-label image classification.
- It does not detect or separate multiple waste objects in one image.
- Prediction confidence does not guarantee correctness.
- Recycling eligibility varies according to local waste collection facilities and regulations.
- The Custom CNN baseline demonstrated limited generalization compared with MobileNetV2.

## 🔮 Future Enhancements

- Implement object detection for mixed-waste images.
- Improve classification performance for underrepresented categories.
- Add real-time camera-based waste classification.
- Integrate location-specific recycling information.
- Deploy the application as a web service.

## 👩‍💻 Author

**Gayathri Ravikumar**

GitHub: [gayathriravikumar10a-dotcom](https://github.com/gayathriravikumar10a-dotcom)

---

⭐ If you find this project useful, consider giving the repository a star!
