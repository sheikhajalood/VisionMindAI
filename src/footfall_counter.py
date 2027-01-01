import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


# ==========================================
# VISIONMIND AI - FOOTFALL COUNTER
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_FILE = PROJECT_DIR / "footfall_test.mp4"
MODEL_FILE = PROJECT_DIR / "yolo11n.pt"
VIDEO_OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_FILE = PROJECT_DIR / "outputs" / "footfall_report.csv"

CONFIDENCE = 0.20
IMAGE_SIZE = 640
LINE_POSITION_RATIO = 0.80   # 0.0 = top of video, 1.0 = bottom
LINE_MARGIN_RATIO = 0.02     # ignores small box jitter around the line
ENTRY_DIRECTION = "up"     # "down" or "up": the way people move when ENTERING


def side_of_line(foot_y, line_y, margin):
    """Return 'above', 'below', or None if too close to the line."""
    if foot_y < line_y - margin:
        return "above"
    if foot_y > line_y + margin:
        return "below"
    return None


def main():
    if not VIDEO_FILE.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_FILE}")
    if ENTRY_DIRECTION not in ("down", "up"):
        raise ValueError('ENTRY_DIRECTION must be "down" or "up"')

    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO model...", flush=True)
    model = YOLO(str(MODEL_FILE))

    capture = cv2.VideoCapture(str(VIDEO_FILE))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_FILE}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    if width <= 0 or height <= 0:
        raise RuntimeError("Could not read the video's dimensions.")
    if fps <= 0:
        fps = 25.0

    line_y = int(height * LINE_POSITION_RATIO)
    margin = int(height * LINE_MARGIN_RATIO)

    output_video = VIDEO_OUTPUT_DIR / "footfall_demo.mp4"
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    last_side = {}       # track ID -> side of the line it was last clearly on
    entries = 0
    exits = 0
    frames_processed = 0
    total_person_detections = 0

    try:
        results = model.track(
            source=str(VIDEO_FILE),
            tracker="bytetrack.yaml",
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            persist=True,
            stream=True,
            verbose=False,
        )

        for result in results:
            frame = result.orig_img.copy()
            frames_processed += 1

            if frames_processed % 25 == 0:
                print(f"Processing frame {frames_processed} / {total_frames}...", flush=True)

            cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 255), 2)

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                track_ids = result.boxes.id.int().cpu().tolist()
                total_person_detections += len(track_ids)

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    foot_x, foot_y = (x1 + x2) // 2, y2

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.circle(frame, (foot_x, foot_y), 5, (0, 0, 255), -1)
                    cv2.putText(frame, f"ID {track_id}", (x1, max(y1 - 8, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                    side = side_of_line(foot_y, line_y, margin)
                    if side is None:
                        continue

                    previous = last_side.get(track_id)
                    if previous is not None and previous != side:
                        direction = "down" if side == "below" else "up"
                        if direction == ENTRY_DIRECTION:
                            entries += 1
                        else:
                            exits += 1
                    last_side[track_id] = side

            cv2.rectangle(frame, (5, 5), (350, 75), (0, 0, 0), -1)
            cv2.putText(frame, f"Entries: {entries}  Exits: {exits}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {frames_processed}/{total_frames}", (15, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()

    rows = [
        ("Total entries", entries),
        ("Total exits", exits),
        ("Net movement", entries - exits),
        ("Person detections across frames", total_person_detections),
    ]
    with REPORT_FILE.open("w", newline="") as file:
        report = csv.writer(file)
        report.writerow(["Metric", "Value"])
        report.writerows(rows)

    print("\nVISIONMIND AI - FOOTFALL REPORT")
    for metric, value in rows:
        print(f"{metric}: {value}")
    print(f"Report: {REPORT_FILE}")
    print(f"Annotated video: {output_video}")


if __name__ == "__main__":
    main()