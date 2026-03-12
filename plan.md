# Emotions Detector — 2-Day Implementation Plan

## Overview

Build a real-time emotion detection system that:
1. Trains a CNN on FER-2013 to classify 7 emotions (>60% test accuracy)
2. Detects faces in a webcam stream and predicts emotions in real-time

---

## Day 1: Data, CNN Training & Evaluation

### Block 1 (Morning): Setup & Data Preparation (~2 hours)

**1.1 Environment Setup**
- Install dependencies: `pip install -r requirements.txt`
- Verify TensorFlow installation and backend

**1.2 Download & Explore Dataset**
- Download FER-2013 from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) or the challenge link
- Place `train.csv` and `test.csv` (and `test_with_emotions.csv` if available) in `data/`
- FER-2013 format: each row has an `emotion` label (0-6) and `pixels` (2304 space-separated values = 48x48 grayscale)
- Emotion mapping: `{0: Angry, 1: Disgust, 2: Fear, 3: Happy, 4: Sad, 5: Surprise, 6: Neutral}`

**1.3 Data Loading Utility (in `train.py`)**
- Parse CSV: split `pixels` string into 48x48 numpy arrays
- Normalize pixel values to [0, 1]
- One-hot encode labels
- Split into train/validation (e.g., 80/20 from train.csv)
- Note: Class imbalance exists (Disgust has very few samples). Consider class weights.

### Block 2 (Midday): Build & Train CNN (~4 hours)

**2.1 CNN Architecture (in `train.py`)**

Target architecture (proven to hit >60% on FER-2013):

```
Input: 48x48x1

Conv2D(64, 3x3) + BatchNorm + ReLU
Conv2D(64, 3x3) + BatchNorm + ReLU
MaxPooling2D(2x2) + Dropout(0.25)

Conv2D(128, 3x3) + BatchNorm + ReLU
Conv2D(128, 3x3) + BatchNorm + ReLU
MaxPooling2D(2x2) + Dropout(0.25)

Conv2D(256, 3x3) + BatchNorm + ReLU
Conv2D(256, 3x3) + BatchNorm + ReLU
MaxPooling2D(2x2) + Dropout(0.25)

Flatten
Dense(512) + BatchNorm + ReLU + Dropout(0.5)
Dense(256) + BatchNorm + ReLU + Dropout(0.5)
Dense(7, softmax)
```

- Optimizer: Adam (lr=0.0001)
- Loss: categorical_crossentropy
- Data augmentation: rotation (10°), width/height shift (0.1), horizontal flip, zoom (0.1)

**2.2 Training Configuration**
- Batch size: 64
- Epochs: 50-100 (early stopping will cut it short)
- Callbacks:
  - **EarlyStopping**: monitor `val_loss`, patience=10, restore_best_weights=True
  - **ReduceLROnPlateau**: monitor `val_loss`, factor=0.5, patience=5
  - **TensorBoard**: log_dir=`./logs/`, histogram_freq=1
  - **ModelCheckpoint**: save best model to `results/model/final_emotion_model.keras`
- Use `class_weight` to handle imbalanced classes (especially Disgust)

**2.3 Start Training**
- Launch TensorBoard in background: `tensorboard --logdir=./logs/`
- Run training: `python scripts/train.py`
- On CPU this may take 2-4 hours depending on architecture. Consider reducing epochs or using a simpler architecture if time is tight.

### Block 3 (Afternoon/Evening): Evaluation & Artifacts (~2 hours)

**3.1 Generate Evaluation Artifacts**
- Save model architecture to `results/model/final_emotion_model_arch.txt` (model.summary())
- Save learning curves plot to `results/model/learning_curves.png`:
  - Plot train/val accuracy and train/val loss over epochs
  - Mark the early stopping point
- Take TensorBoard screenshot → `results/model/tensorboard.png`

**3.2 Write `predict.py`**
- Load saved model from `results/model/final_emotion_model.keras`
- Load test set from `data/test_with_emotions.csv` (or `data/test.csv`)
- Preprocess test images identically to training
- Print accuracy: `Accuracy on test set: XX%`
- Target: >60%

**3.3 Write `validation_loss_accuracy.py`**
- Script that loads training history and plots validation loss/accuracy curves
- Can reuse the saved history from training

---

## Day 2: Face Detection, Preprocessing & Live Stream

### Block 4 (Morning): Face Detection & Preprocessing (~3 hours)

**4.1 Write `preprocess.py`**
- Input: video file path (or webcam stream)
- Pipeline:
  1. Read video with `cv2.VideoCapture()`
  2. Extract 1 frame per second (use frame count and FPS to calculate)
  3. Convert frame to grayscale
  4. Detect face using OpenCV's Haar Cascade (`haarcascade_frontalface_default.xml`)
  5. Crop face region, resize to 48x48 pixels
  6. Save as `results/preprocessing_test/imageN.png`
- For a 20-second video → output 20 (or 21) images

**4.2 Preprocessing Test**
- Record a 20-second test video → `results/preprocessing_test/input_video.mp4`
  - If no webcam: use any face video as input
- Run `preprocess.py` on it
- Verify output: 20-21 grayscale 48x48 face images

### Block 5 (Afternoon): Live Stream Prediction (~3 hours)

**5.1 Write `predict_live_stream.py`**
- Open webcam with `cv2.VideoCapture(0)` (or use a video file as fallback)
- Loop:
  1. Read frame
  2. Detect face (Haar Cascade)
  3. Preprocess face: grayscale, crop, resize to 48x48, normalize
  4. Feed into loaded CNN model
  5. Get prediction + probability
  6. Print: `HH:MM:SSs : Emotion , XX%`
  7. Optionally overlay emotion text on video window
- Rate: at least 1 prediction per second
- Handle edge cases: no face detected → skip or print "No face detected"

**5.2 Output Format**
```
Reading video stream ...

Preprocessing ...
11:11:11s : Happy , 73%

Preprocessing ...
11:11:12s : Happy , 93%
...
```

### Block 6 (Evening): Polish & Finalize (~2 hours)

**6.1 Final Checks**
- Verify all required files exist:
  - `results/model/final_emotion_model.keras`
  - `results/model/final_emotion_model_arch.txt`
  - `results/model/learning_curves.png`
  - `results/model/tensorboard.png`
  - `results/preprocessing_test/input_video.mp4`
  - `results/preprocessing_test/image0.png` ... `imageN.png`
- Run `predict.py` → verify >60% accuracy
- Run `predict_live_stream.py` → verify real-time predictions
- Run `preprocess.py` → verify 20-21 output images

**6.2 Documentation**
- Update README.md with final instructions
- Ensure `final_emotion_model_arch.txt` includes:
  - Model summary (from `model.summary()`)
  - Explanation of architecture choices
  - Description of iterations tried and why final architecture was chosen

---

## File Responsibilities

| File | Purpose |
|------|---------|
| `scripts/train.py` | Load data, build CNN, train with callbacks, save model + history |
| `scripts/predict.py` | Load model, evaluate on test set, print accuracy |
| `scripts/predict_live_stream.py` | Real-time webcam emotion detection |
| `scripts/preprocess.py` | Video → face-cropped 48x48 grayscale images |
| `scripts/validation_loss_accuracy.py` | Plot validation loss and accuracy curves |

## Key Technical Decisions

1. **Haar Cascade over MTCNN**: Faster for real-time, sufficient for frontal faces, no extra dependencies
2. **BatchNorm + Dropout**: Both used for regularization — BatchNorm for stable training, Dropout to prevent overfitting
3. **Data Augmentation**: Essential for FER-2013 (small dataset, class imbalance)
4. **Adam optimizer with low lr (0.0001)**: Stable convergence on emotion data
5. **Early Stopping with patience=10**: Prevents overfitting while allowing enough training

## Risk Mitigation

- **CPU-only training is slow**: Use smaller batch size, fewer epochs, or simpler architecture. Early stopping prevents wasting time on overfitting.
- **Low accuracy (<60%)**: Add more augmentation, try class weighting, increase model capacity, or use transfer learning (optional step).
- **Webcam issues**: `predict_live_stream.py` accepts a video file path as fallback input.
- **Haar Cascade misses faces**: Tune `scaleFactor` and `minNeighbors` parameters. Consider DNN-based face detector as backup.
