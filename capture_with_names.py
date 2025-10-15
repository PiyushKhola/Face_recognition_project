# capture_with_names.py
# Usage: python capture_with_names.py
# Press SPACE to capture an image for the current name, 'c' to change name, 'q' to quit.

import cv2
import os
import csv
from pathlib import Path
from datetime import datetime

DATASET_DIR = Path("dataset")
LABELS_CSV = DATASET_DIR / "labels.csv"

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def sanitize_label(label: str) -> str:
    # simple sanitization to use as folder name
    return "".join(c for c in label.strip() if c.isalnum() or c in (" ", "_", "-")).strip().replace(" ", "_") or "unknown"

def next_count(folder: Path) -> int:
    if not folder.exists():
        return 0
    return len(list(folder.glob("*.jpg")))

def append_label_csv(filename: str, label: str, timestamp: str):
    ensure_dir(DATASET_DIR)
    write_header = not LABELS_CSV.exists()
    with open(LABELS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["filename", "label", "timestamp"])
        writer.writerow([filename, label, timestamp])

def prompt_for_name():
    name = input("Enter person's name (leave blank => 'unknown'): ").strip()
    return sanitize_label(name if name != "" else "unknown")

def main():
    ensure_dir(DATASET_DIR)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Exiting.")
        return

    current_label = prompt_for_name()
    save_dir = DATASET_DIR / current_label
    ensure_dir(save_dir)
    count = next_count(save_dir)

    print("Controls: SPACE = capture image, 'c' = change name, 'q' = quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from webcam. Exiting.")
            break

        display = frame.copy()
        cv2.putText(display, f"Label: {current_label}   Count: {count}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(display, "SPACE=save, c=change name, q=quit", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        cv2.imshow("Capture (press SPACE to save)", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # change the current name
            cv2.destroyWindow("Capture (press SPACE to save)")
            print("\n-- Change label --")
            current_label = prompt_for_name()
            save_dir = DATASET_DIR / current_label
            ensure_dir(save_dir)
            count = next_count(save_dir)
            print(f"Switched to label: {current_label} (existing images: {count})")
        elif key == 32:  # SPACE
            # save image
            count += 1
            filename = save_dir / f"img_{count:04d}.jpg"
            success = cv2.imwrite(str(filename), frame)
            if success:
                timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
                rel_path = str(filename.relative_to(DATASET_DIR.parent)) if DATASET_DIR.parent in filename.parents else str(filename)
                append_label_csv(rel_path, current_label, timestamp)
                print(f"Saved {filename} [{current_label}]")
            else:
                print("Failed to save image.")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()