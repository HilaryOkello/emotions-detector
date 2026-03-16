import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dense, Flatten,
                                      Dropout, BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                         TensorBoard, ModelCheckpoint)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'model')
LOGS_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs')
MODEL_PATH = os.path.join(RESULTS_DIR, 'final_emotion_model.keras')

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 100


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    pixels = df['pixels'].apply(lambda x: np.array(x.split(), dtype='float32'))
    X = np.stack(pixels.values).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = tf.keras.utils.to_categorical(df['emotion'].values, num_classes=7)
    return X, y


def build_model():
    model = Sequential([
        Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        Conv2D(256, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(256, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(7, activation='softmax'),
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def save_learning_curves(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'learning_curves.png')
    plt.savefig(path)
    print(f'Saved learning curves to {path}')


def save_architecture(model):
    path = os.path.join(RESULTS_DIR, 'final_emotion_model_arch.txt')
    with open(path, 'w') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
        f.write('\n--- Architecture Explanation ---\n')
        f.write('Three convolutional blocks, each with two Conv2D layers followed by BatchNormalization,\n')
        f.write('MaxPooling2D, and Dropout. Filter sizes increase from 64 to 128 to 256 to capture\n')
        f.write('progressively more abstract features. BatchNorm stabilizes training; Dropout prevents\n')
        f.write('overfitting. Two fully-connected Dense layers (512 and 256 units) with Dropout before\n')
        f.write('the final 7-class softmax output. Adam optimizer with lr=0.0001 for stable convergence.\n')
        f.write('Data augmentation (flips, shifts, zoom, rotation) and class weights compensate for\n')
        f.write('the class imbalance in FER-2013 (Disgust is underrepresented).\n')
    print(f'Saved architecture to {path}')


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    print('Loading training data...')
    X_train, y_train = load_data(os.path.join(DATA_DIR, 'train.csv'))
    print(f'Train samples: {len(X_train)}')

    # Split off 20% for validation
    split = int(len(X_train) * 0.8)
    X_val, y_val = X_train[split:], y_train[split:]
    X_train, y_train = X_train[:split], y_train[:split]

    # Class weights to handle imbalance
    class_labels = np.argmax(y_train, axis=1)
    weights = compute_class_weight('balanced', classes=np.arange(7), y=class_labels)
    class_weight = dict(enumerate(weights))

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )
    datagen.fit(X_train)

    model = build_model()
    model.summary()
    save_architecture(model)

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1),
        TensorBoard(log_dir=LOGS_DIR, histogram_freq=1),
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    ]

    print('Training...')
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weight,
        callbacks=callbacks,
    )

    save_learning_curves(history)

    history_path = os.path.join(RESULTS_DIR, 'training_history.csv')
    pd.DataFrame(history.history).to_csv(history_path, index=False)
    print(f'Saved training history to {history_path}')
    print(f'Model saved to {MODEL_PATH}')


if __name__ == '__main__':
    main()
