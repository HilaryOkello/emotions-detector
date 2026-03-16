"""
Plot validation loss and accuracy from a saved training history CSV.
Run train.py first — it saves history to results/model/training_history.csv.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'model')
HISTORY_PATH = os.path.join(RESULTS_DIR, 'training_history.csv')


def main():
    if not os.path.exists(HISTORY_PATH):
        print(f'History file not found: {HISTORY_PATH}')
        print('Run train.py first.')
        return

    df = pd.read_csv(HISTORY_PATH)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(df['val_accuracy'], label='Validation Accuracy')
    ax1.plot(df['accuracy'], label='Train Accuracy', linestyle='--')
    ax1.set_title('Validation vs Train Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    ax2.plot(df['val_loss'], label='Validation Loss')
    ax2.plot(df['loss'], label='Train Loss', linestyle='--')
    ax2.set_title('Validation vs Train Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, 'validation_loss_accuracy.png')
    plt.savefig(out)
    print(f'Saved to {out}')


if __name__ == '__main__':
    main()
