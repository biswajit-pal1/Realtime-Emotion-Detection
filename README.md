# Real-Time Emotion Detection using CNN

A Real-Time Emotion Detection System built using Deep Learning, OpenCV, and Convolutional Neural Networks (CNN). The system detects human faces through a webcam and predicts emotions in real time.

---

# Features

- Real-time face detection using OpenCV
- Emotion prediction using CNN
- Webcam-based live emotion detection
- Deep Learning model trained on facial emotion dataset
- Image preprocessing and grayscale conversion

---

# Emotions Detected

The model can detect the following emotions:

- Angry
- Happy
- Neutral
- Sad
- Surprised

---

# Technologies Used

- Python
- OpenCV
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn

---

# Project Structure

```text
Real-Time-Emotion-Detection/
│
├── emotion_detection_model.h5
├── haarcascade_frontalface_default.xml
├── train_model.py
├── realtime_detection.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Dataset Information

The dataset contains facial images categorized into five emotions:

- Angry
- Happy
- Neutral
- Sad
- Surprised

The images were preprocessed using:

- Grayscale conversion
- Image resizing (48x48)
- Normalization

---

# Installation

## Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Real-Time-Emotion-Detection.git
```

## Step 2: Open Project Folder

```bash
cd Real-Time-Emotion-Detection
```

## Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

---

# Run the Project

Execute the following command:

```bash
python realtime_detection.py
```

The webcam will open and the system will start detecting emotions in real time.

Press `q` to quit the application.

---

# CNN Architecture

The CNN model contains:

- 3 Convolutional Layers
- MaxPooling Layers
- Flatten Layer
- Dense Hidden Layer
- Softmax Output Layer

---

# Image Preprocessing

The following preprocessing techniques were used:

- Grayscale conversion
- Image resizing to 48x48
- Image normalization
- Reshaping for CNN input

---

# Applications

- Human-Computer Interaction
- Smart Surveillance Systems
- AI-based Emotion Recognition
- Interactive Learning Systems
- Mental Health Analysis

---

# Future Improvements

- Improve model accuracy
- Add more emotion classes
- Deploy using Flask or Streamlit
- Add graphical user interface (GUI)
- Use advanced Deep Learning models

---

# Author

Biswajit

Computer Science Student

---

# License

This project is open-source and available for educational purposes.