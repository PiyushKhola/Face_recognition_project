# recognize_faces.py
# Usage: python recognize_faces.py
# Press 'q' to quit.

import cv2
import face_recognition
import os
from pathlib import Path
import numpy as np

DATASET_DIR = Path("dataset")

def load_known_faces(dataset_dir: Path):
    known_encodings = []
    known_names = []

    for person_dir in dataset_dir.iterdir():
        if person_dir.is_dir():
            label = person_dir.name
            print(f"Loading faces for: {label}")
            for image_path in person_dir.glob("*.jpg"):
                img = face_recognition.load_image_file(image_path)
                encodings = face_recognition.face_encodings(img)
                if len(encodings) > 0:
                    known_encodings.append(encodings[0])
                    known_names.append(label)
                else:
                    print(f"⚠️ No face found in {image_path}, skipping.")
    print(f"✅ Loaded {len(known_encodings)} known faces.")
    return known_encodings, known_names


def main():
    print("Initializing face recognition...")
    known_encodings, known_names = load_known_faces(DATASET_DIR)

    if len(known_encodings) == 0:
        print("No faces found in dataset. Please run capture_with_names.py first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces and encodings
        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        face_names = []
        for encoding in face_encodings:
            matches = face_recognition.compare_faces(known_encodings, encoding, tolerance=0.5)
            name = "Unknown"

            face_distances = face_recognition.face_distance(known_encodings, encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_names[best_match_index]

            face_names.append(name)

        # Display results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Scale back up since frame was scaled to 1/4 size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
