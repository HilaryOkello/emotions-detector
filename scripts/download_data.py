"""
Download and extract the FER-2013 dataset into the data/ directory.

Usage:
    python scripts/download_data.py
"""
import os
import zipfile
import shutil
import urllib.request

URL = 'https://assets.01-edu.org/ai-branch/project3/emotions-detector.zip'
DEST_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
ZIP_PATH = os.path.join(os.path.dirname(__file__), '..', 'emotions-detector.zip')


def download_with_progress(url, dest):
    print(f'Downloading dataset from {url} ...')

    def reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = min(count * block_size * 100 // total_size, 100)
            print(f'\r  {pct}%', end='', flush=True)

    urllib.request.urlretrieve(url, dest, reporthook)
    print()


def main():
    os.makedirs(DEST_DIR, exist_ok=True)

    download_with_progress(URL, ZIP_PATH)

    print('Extracting ...')
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(os.path.dirname(ZIP_PATH))

    # The zip extracts to emotions-detector/data/
    extracted_data = os.path.join(os.path.dirname(__file__), '..', 'emotions-detector', 'data')
    if os.path.exists(extracted_data):
        for fname in os.listdir(extracted_data):
            src = os.path.join(extracted_data, fname)
            dst = os.path.join(DEST_DIR, fname)
            shutil.move(src, dst)
            print(f'  Moved {fname}')
        shutil.rmtree(os.path.join(os.path.dirname(__file__), '..', 'emotions-detector'))
    else:
        print(f'WARNING: expected extracted folder not found at {extracted_data}')
        print('Please manually copy the CSV files into the data/ directory.')

    os.remove(ZIP_PATH)
    print(f'\nDone. Files in data/: {os.listdir(DEST_DIR)}')


if __name__ == '__main__':
    main()
