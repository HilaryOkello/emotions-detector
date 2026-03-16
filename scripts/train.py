import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dense, Dropout,
                                      BatchNormalization, Add, Activation,
                                      GlobalAveragePooling2D, Resizing, Lambda)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                         TensorBoard, ModelCheckpoint)

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'model')
LOGS_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs')
MODEL_PATH = os.path.join(RESULTS_DIR, 'final_emotion_model.keras')
PRETRAINED_PATH = os.path.join(RESULTS_DIR, 'pre_trained_model.keras')
PRETRAINED_ARCH_PATH = os.path.join(RESULTS_DIR, 'pre_trained_model_architecture.txt')

IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 100


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    pixels = df['pixels'].apply(lambda x: np.array(x.split(), dtype='float32'))
    X = np.stack(pixels.values).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = tf.keras.utils.to_categorical(df['emotion'].values, num_classes=7)
    return X, y


@tf.function
def augment_image(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    # Random crop: pad by 4px then crop back to original size
    image = tf.image.pad_to_bounding_box(image, 4, 4, IMG_SIZE + 8, IMG_SIZE + 8)
    image = tf.image.random_crop(image, [IMG_SIZE, IMG_SIZE, 1])
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def make_dataset(X, y, batch_size, augment=False, shuffle=False):
    """Build a tf.data.Dataset that repeats indefinitely (no generator exhaustion)."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 10000), reshuffle_each_iteration=True)
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.repeat()
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def residual_block(x, filters):
    shortcut = x
    x = Conv2D(filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, (1, 1), padding='same')(shortcut)
        shortcut = BatchNormalization()(shortcut)
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x


def build_model():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    x = Conv2D(64, (3, 3), padding='same', activation='relu')(inputs)
    x = BatchNormalization()(x)

    x = residual_block(x, 64)
    x = MaxPooling2D(2, 2)(x)
    x = Dropout(0.25)(x)

    x = residual_block(x, 128)
    x = MaxPooling2D(2, 2)(x)
    x = Dropout(0.25)(x)

    x = residual_block(x, 256)
    x = MaxPooling2D(2, 2)(x)
    x = Dropout(0.25)(x)

    x = residual_block(x, 512)
    x = GlobalAveragePooling2D()(x)

    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(7, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy'],
    )
    return model


def build_pretrained_model():
    """MobileNetV2 backbone. Upsamples 48x48 grayscale → 96x96 RGB."""
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = Resizing(96, 96)(inputs)
    x = Lambda(lambda t: tf.repeat(t, 3, axis=-1))(x)
    x = Lambda(lambda t: tf.keras.applications.mobilenet_v2.preprocess_input(t * 255.0))(x)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet',
    )
    base.trainable = False

    x = base(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(7, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy'],
    )
    return model, base


def save_learning_curves(history_dict, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history_dict['accuracy'], label='Train')
    ax1.plot(history_dict['val_accuracy'], label='Validation')
    ax1.set_title('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    ax2.plot(history_dict['loss'], label='Train')
    ax2.plot(history_dict['val_loss'], label='Validation')
    ax2.set_title('Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(path)
    print(f'Saved learning curves to {path}')


def save_architecture(model, path, notes):
    with open(path, 'w') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
        f.write('\n--- Architecture Explanation ---\n')
        f.write(notes)
    print(f'Saved architecture to {path}')


def make_callbacks(model_path, log_dir):
    return [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, verbose=1),
    ]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    print('Loading training data...')
    X, y = load_data(os.path.join(DATA_DIR, 'train.csv'))
    print(f'Total samples: {len(X)}')

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
    )
    print(f'Train: {len(X_train)}  Val: {len(X_val)}')

    class_labels = np.argmax(y_train, axis=1)
    weights = compute_class_weight('balanced', classes=np.arange(7), y=class_labels)
    class_weight = dict(enumerate(weights))

    steps_per_epoch = len(X_train) // BATCH_SIZE
    val_steps = len(X_val) // BATCH_SIZE

    train_ds = make_dataset(X_train, y_train, BATCH_SIZE, augment=True, shuffle=True)
    val_ds = make_dataset(X_val, y_val, BATCH_SIZE, augment=False, shuffle=False)

    # ── Custom CNN (required) ──────────────────────────────────────────────
    print('\n=== Training custom CNN ===')
    model = build_model()
    model.summary()
    save_architecture(model, os.path.join(RESULTS_DIR, 'final_emotion_model_arch.txt'),
        'ResNet-style architecture with residual blocks. Four stages of increasing filter '
        'depth (64→128→256→512), each with skip connections that prevent vanishing gradients. '
        'GlobalAveragePooling replaces Flatten to reduce parameters. Label smoothing (0.1) '
        'handles noisy FER-2013 labels. Adam lr=0.001 with ReduceLROnPlateau. '
        'tf.data.Dataset pipeline with repeat() for stable infinite training — fixes the '
        'generator exhaustion issue that plagued ImageDataGenerator. Stratified train/val '
        'split ensures balanced class representation across both sets.\n')

    history = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_ds,
        validation_steps=val_steps,
        class_weight=class_weight,
        callbacks=make_callbacks(MODEL_PATH, os.path.join(LOGS_DIR, 'custom')),
    )

    save_learning_curves(history.history, os.path.join(RESULTS_DIR, 'learning_curves.png'))
    pd.DataFrame(history.history).to_csv(
        os.path.join(RESULTS_DIR, 'training_history.csv'), index=False)
    print(f'Custom CNN saved to {MODEL_PATH}')

    # ── MobileNetV2 transfer learning (optional) ───────────────────────────
    print('\n=== Training MobileNetV2 transfer learning model (optional) ===')
    pretrained_model, base = build_pretrained_model()

    # Phase 1: head only (frozen backbone)
    h1 = pretrained_model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        epochs=20,
        validation_data=val_ds,
        validation_steps=val_steps,
        class_weight=class_weight,
        callbacks=make_callbacks(PRETRAINED_PATH, os.path.join(LOGS_DIR, 'pretrained_p1')),
    )

    # Phase 2: unfreeze top 50 layers and fine-tune at lower lr
    base.trainable = True
    for layer in base.layers[:-50]:
        layer.trainable = False

    pretrained_model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy'],
    )

    h2 = pretrained_model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_ds,
        validation_steps=val_steps,
        class_weight=class_weight,
        callbacks=make_callbacks(PRETRAINED_PATH, os.path.join(LOGS_DIR, 'pretrained_p2')),
    )

    combined = {k: h1.history[k] + h2.history[k] for k in h1.history}
    save_learning_curves(combined, os.path.join(RESULTS_DIR, 'pretrained_learning_curves.png'))
    pd.DataFrame(combined).to_csv(
        os.path.join(RESULTS_DIR, 'pretrained_training_history.csv'), index=False)

    save_architecture(pretrained_model, PRETRAINED_ARCH_PATH,
        'MobileNetV2 backbone (ImageNet pretrained). Input 48x48 grayscale upsampled to '
        '96x96 RGB (minimum viable size for MobileNetV2). Phase 1: frozen backbone, '
        'head-only training (20 epochs, lr=0.001). Phase 2: top 50 layers unfrozen, '
        'fine-tuning at lr=1e-4. Dense(512)+Dense(256) head with BatchNorm and Dropout.\n')
    print(f'Pretrained model saved to {PRETRAINED_PATH}')


if __name__ == '__main__':
    main()
