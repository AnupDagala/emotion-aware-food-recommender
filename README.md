# 🧠 Emotion-Aware Food Recommendation using Image Processing

## 📌 Overview

This project is a Digital Image Processing-based system that detects human emotions from facial images and provides food recommendations.

The key contribution is an **illumination-robust preprocessing pipeline** that improves emotion detection accuracy under varying lighting conditions.

---

## 🚀 Features

* Real-time webcam image capture
* Image preprocessing:

  * Grayscale conversion
  * Histogram equalization
  * Noise reduction (Gaussian blur)
* Emotion detection using pretrained FER model
* Context-aware food recommendation

---

## 🧠 Novelty

Unlike existing systems that directly use raw images, this project enhances input images using Digital Image Processing techniques to improve robustness and detection performance.

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/emotion-aware-food-recommender.git
cd emotion-aware-food-recommender
```

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the app

```bash
streamlit run app.py
```

---

## 📊 Dataset

* FER2013 dataset (used via pretrained model)

---

## 📷 Demo Flow

1. Capture image via webcam
2. Image preprocessing
3. Emotion detection
4. Food recommendation

---

## 🔮 Future Work

* Multimodal emotion detection (voice + text)
* Deep learning-based food recommendation
* Personalized nutrition system
