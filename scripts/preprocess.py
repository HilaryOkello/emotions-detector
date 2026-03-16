"""
Preprocess a video file: extract 1 frame/second, detect and crop the face,
resize to 48x48 grayscale, and save as PNG images.

Usage:
    python scripts/preprocess.py --input results/preprocessing_test/input_video.mp4
"""
import os
import argparse
import cv2

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'preprocessing_test')
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'


def extract_faces(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Process one frame per second
        if frame_idx % int(fps) == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            if len(faces) > 0:
                x, y, w, h = faces[0]
                face = gray[y:y + h, x:x + w]
                face = cv2.resize(face, (48, 48))
                out_path = os.path.join(output_dir, f'image{saved}.png')
                cv2.imwrite(out_path, face)
                saved += 1
                print(f'Saved {out_path}')
            else:
                print(f'No face detected at second {frame_idx // int(fps)}')

        frame_idx += 1

    cap.release()
    print(f'\nDone. {saved} images saved to {output_dir}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Path to input video file')
    parser.add_argument('--output', default=OUTPUT_DIR, help='Output directory for images')
    args = parser.parse_args()
    extract_faces(args.input, args.output)


if __name__ == '__main__':
    main()
