"""
Real-time emotion detection from webcam or video file.

Usage:
    python scripts/predict_live_stream.py
    python scripts/predict_live_stream.py --input path/to/video.mp4
"""
import os
import argparse
import time
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'results', 'model', 'final_emotion_model.keras')
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']


def preprocess_face(face_gray):
    face = cv2.resize(face_gray, (48, 48))
    face = face.astype('float32') / 255.0
    return face.reshape(1, 48, 48, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=None, help='Video file path (defaults to webcam)')
    args = parser.parse_args()

    model = tf.keras.models.load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    source = args.input if args.input else 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video source: {source}')

    print('Reading video stream ...')
    last_predict_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        if now - last_predict_time >= 1.0:
            last_predict_time = now
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            if len(faces) > 0:
                x, y, w, h = faces[0]
                face_input = preprocess_face(gray[y:y + h, x:x + w])

                print('Preprocessing ...')
                preds = model.predict(face_input, verbose=0)[0]
                emotion = EMOTIONS[np.argmax(preds)]
                confidence = int(np.max(preds) * 100)
                timestamp = time.strftime('%H:%M:%S')
                print(f'{timestamp}s : {emotion} , {confidence}%')

                # Draw on frame
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f'{emotion} {confidence}%', (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Emotion Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
