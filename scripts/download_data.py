"""
Download and extract the FER-2013 dataset into the data/ directory.

Usage:
    python scripts/download_data.py
"""
import os
import zipfile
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
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(project_root)

    os.remove(ZIP_PATH)
    print(f'\nDone. Files in data/: {os.listdir(DEST_DIR)}')


if __name__ == '__main__':
    main()
