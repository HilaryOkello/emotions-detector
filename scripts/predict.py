import os
import numpy as np
import pandas as pd
import tensorflow as tf

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'results', 'model', 'final_emotion_model.keras')
IMG_SIZE = 48


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    pixels = df['pixels'].apply(lambda x: np.array(x.split(), dtype='float32'))
    X = np.stack(pixels.values).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = df['emotion'].values
    return X, y


def main():
    model = tf.keras.models.load_model(MODEL_PATH)

    test_path = os.path.join(DATA_DIR, 'test_with_emotions.csv')
    if not os.path.exists(test_path):
        test_path = os.path.join(DATA_DIR, 'test.csv')

    X_test, y_test = load_data(test_path)
    preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
    accuracy = np.mean(preds == y_test) * 100
    print(f'Accuracy on test set: {accuracy:.0f}%')


if __name__ == '__main__':
    main()
