# Emotions Detector

Real-time facial emotion detection system using CNNs. Classifies 7 emotions (Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral) from a webcam video stream.

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Download the FER-2013 dataset and place `train.csv` and `test.csv` in the `data/` directory.

## Usage

### Train the model
```bash
python scripts/train.py
```

### Evaluate on test set
```bash
python scripts/predict.py
```

### Run live emotion detection
```bash
python scripts/predict_live_stream.py
```

### Preprocess a video for testing
```bash
python scripts/preprocess.py --input results/preprocessing_test/input_video.mp4
```
