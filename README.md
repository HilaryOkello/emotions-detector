# Emotions Detector

Real-time facial emotion detection system using CNNs. Classifies 7 emotions (Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral) from a webcam video stream or recorded video.

## Global approach

1. **Emotion classifier** — A custom ResNet-style CNN is trained on the FER-2013 dataset (48×48 grayscale face images). The architecture uses residual blocks (skip connections) to avoid vanishing gradients, GlobalAveragePooling to reduce parameters, and label smoothing + class weighting to handle FER-2013's noisy annotations and class imbalance. TensorBoard monitors training; EarlyStopping and ReduceLROnPlateau prevent overfitting.

2. **Pre-trained model (optional)** — A MobileNetV2 backbone pretrained on ImageNet is fine-tuned on FER-2013 as an optional improvement over the custom CNN.

3. **Face detection** — OpenCV's Haar Cascade (`haarcascade_frontalface_default.xml`) detects and crops faces from each video frame in real time. The cropped region is converted to 48×48 grayscale to match the model's input format.

4. **Live inference** — The preprocessing and prediction pipeline is throttled to 1 prediction/second and prints the predicted emotion with its confidence at each timestamp.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

The dataset files are not included in the repository due to their size (~350 MB). Run the download script after cloning:

```bash
python scripts/download_data.py
```

This downloads and extracts the FER-2013 dataset (`train.csv`, `test.csv`, `test_with_emotions.csv`) into the `data/` directory automatically.

## Usage

### Train the model
```bash
python scripts/train.py
```

### Evaluate on test set
```bash
python scripts/predict.py
# Accuracy on test set: 68%
```

### Run live emotion detection (webcam)
```bash
python scripts/predict_live_stream.py
```

### Run live emotion detection (video file)
```bash
python scripts/predict_live_stream.py --input path/to/video.mp4
```

### Preprocess a video (extract face crops)
```bash
python scripts/preprocess.py --input results/preprocessing_test/input_video.mp4
# Outputs image0.png … imageN.png in results/preprocessing_test/
```

### Plot validation loss and accuracy
```bash
python scripts/validation_loss_accuracy.py
```

## Results

| File | Description |
|---|---|
| `results/model/final_emotion_model.keras` | Trained custom CNN (68% test accuracy) |
| `results/model/final_emotion_model_arch.txt` | Architecture summary + explanation of iterations |
| `results/model/learning_curves.png` | Train/val accuracy and loss curves |
| `results/model/tensorboard.png` | TensorBoard screenshot from training |
| `results/model/pre_trained_model.keras` | MobileNetV2 transfer learning model |
| `results/model/pre_trained_model_architecture.txt` | Pre-trained model architecture explanation |
| `results/preprocessing_test/input_video.mp4` | Test input video |
| `results/preprocessing_test/image*.png` | Extracted 48×48 grayscale face crops |
