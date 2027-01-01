
from pathlib import Path
import csv
import shutil

import cv2
from ultralytics import YOLO


# ==========================================
# VISIONMIND AI - RETAIL FOOTFALL COUNTER
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_FILE = PROJECT_DIR / "data" / "raw" / "retail_video.mp4"
MODEL_FILE = PROJECT_DIR / "yolo11n.pt"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# Detection settings
CONFIDENCE = 0.20
IMAGE_SIZE = 640
MAX_MISSING_FRAMES = 30

# Reference coordinate system used for the entrance line
REFERENCE_WIDTH = 1365
REFERENCE_HEIGHT = 768

# Estimated entrance line.
# These coordinates must be verified against the actual video.
LINE_START = (881,320 )
LINE_END = (800,497 )

# Ignore small movements close to the line.
LINE_HYSTERESIS_PX = 8

# Minimum frames between counted crossings for the same track.
CROSSING_COOLDOWN_FRAMES = 15

# Add known staff tracking IDs only after reviewing the video.
# Tracking IDs may change, so this is not reliable staff recognition.
STAFF_TRACK_IDS = set()

# Verify these directions against the actual video.
NEGATIVE_TO_POSITIVE_LABEL = "EXIT"
POSITIVE_TO_NEGATIVE_LABEL = "ENTRY"


def get_line_points(width, height):
    """Scale reference line coordinates to the actual video size."""
    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    start = (
        round(LINE_START[0] * scale_x),
        round(LINE_START[1] * scale_y),
    )
    end = (
        round(LINE_END[0] * scale_x),
        round(LINE_END[1] * scale_y),
    )

    return start, end


def signed_distance(point, start, end):
    """Return signed perpendicular distance from a point to the line."""
    px, py = point
    x1, y1 = start
    x2, y2 = end

    dx = x2 - x1
    dy = y2 - y1
    line_length = (dx * dx + dy * dy) ** 0.5

    if line_length == 0:
        return 0.0

    cross = dx * (py - y1) - dy * (px - x1)
    return cross / line_length


def stable_side(distance):
    """Ignore positions too close to the counting line."""
    if distance > LINE_HYSTERESIS_PX:
        return 1
    if distance < -LINE_HYSTERESIS_PX:
        return -1
    return 0


def main():
    # 1. Validate input files
    if not VIDEO_FILE.exists():
        downloads_video = Path.home() / "Downloads" / "retail_video.mp4"

        if downloads_video.exists():
            print("Video found in Downloads. Copying it into data/raw/...")
            VIDEO_FILE.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloads_video, VIDEO_FILE)
        else:
            raise FileNotFoundError(
                f"Retail video not found: {VIDEO_FILE}\n"
                "Place retail_video.mp4 in data/raw/ or Downloads."
            )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"YOLO model not found: {MODEL_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_video = OUTPUT_DIR / "retail_video_annotated.mp4"
    output_csv = OUTPUT_DIR / "retail_footfall_events.csv"

    # 2. Load model and open video
    print("Loading YOLO model...", flush=True)
    model = YOLO(str(MODEL_FILE))
    capture = cv2.VideoCapture(str(VIDEO_FILE))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_FILE}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Could not read video dimensions.")

    if fps <= 0:
        fps = 25.0

    line_start, line_end = get_line_points(width, height)

    print("\n======================================")
    print(" VISIONMIND AI - RETAIL FOOTFALL")
    print("======================================")
    print(f"Video: {VIDEO_FILE}")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Duration: {total_frames / fps:.2f} seconds")
    print(f"Counting line: {line_start} -> {line_end}")
    print("Starting person tracking...", flush=True)

    # 3. Set up annotated-video writer
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            "Could not create output MP4. Check OpenCV codec support."
        )

    # 4. Tracking and counting state
    previous_stable_side = {}
    last_seen_frame = {}
    last_counted_frame = {}

    entries = 0
    exits = 0
    staff_crossings = 0
    total_person_detections = 0
    frames_processed = 0
    events = []

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            frames_processed += 1

            # Track people in the current frame.
            result = model.track(
                source=frame,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                persist=True,
                verbose=False,
            )[0]

            # Draw the counting line.
            cv2.line(frame, line_start, line_end, (0, 255, 255), 3)
            cv2.circle(frame, line_start, 7, (255, 255, 0), -1)
            cv2.circle(frame, line_end, 7, (255, 255, 0), -1)

            cv2.putText(
                frame,
                "FOOTFALL LINE",
                (line_start[0], max(line_start[1] - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )

            # 5. Process detections and tracking IDs.
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                track_ids = result.boxes.id.int().cpu().tolist()

                total_person_detections += len(track_ids)

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)

                    # Bottom-centre of the person bounding box.
                    foot_point = ((x1 + x2) // 2, y2)
                    is_staff = track_id in STAFF_TRACK_IDS

                    box_color = (0, 165, 255) if is_staff else (255, 0, 0)

                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2), box_color, 2
                    )
                    cv2.circle(frame, foot_point, 5, (0, 0, 255), -1)

                    label = (
                        f"STAFF ID {track_id}"
                        if is_staff
                        else f"Person ID {track_id}"
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        box_color,
                        2,
                    )

                    last_seen_frame[track_id] = frames_processed

                    distance = signed_distance(
                        foot_point, line_start, line_end
                    )
                    current_side = stable_side(distance)

                    # Wait until the person is clearly on one side.
                    if current_side == 0:
                        continue

                    previous_side = previous_stable_side.get(track_id)

                    # Initialise history without counting.
                    if previous_side is None:
                        previous_stable_side[track_id] = current_side
                        continue

                    # No side change means no crossing.
                    if current_side == previous_side:
                        continue

                    # Update side history even during cooldown.
                    previous_stable_side[track_id] = current_side

                    previous_count_frame = last_counted_frame.get(
                        track_id, -10**9
                    )

                    if (
                        frames_processed - previous_count_frame
                        < CROSSING_COOLDOWN_FRAMES
                    ):
                        continue

                    direction = (
                        NEGATIVE_TO_POSITIVE_LABEL
                        if previous_side == -1 and current_side == 1
                        else POSITIVE_TO_NEGATIVE_LABEL
                    )

                    # Track and display staff, but exclude configured IDs.
                    if is_staff:
                        staff_crossings += 1
                        last_counted_frame[track_id] = frames_processed
                        continue

                    if direction == "ENTRY":
                        entries += 1
                    else:
                        exits += 1

                    last_counted_frame[track_id] = frames_processed

                    event = {
                        "frame": frames_processed,
                        "time_seconds": round(frames_processed / fps, 2),
                        "track_id": track_id,
                        "direction": direction,
                        "staff": False,
                    }
                    events.append(event)

                    print(
                        f"{direction}: ID {track_id} "
                        f"at {event['time_seconds']:.2f}s",
                        flush=True,
                    )

                    cv2.putText(
                        frame,
                        direction,
                        (foot_point[0] + 8, foot_point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )

            # 6. Remove expired tracking history.
            expired_ids = [
                track_id
                for track_id, last_seen in last_seen_frame.items()
                if frames_processed - last_seen > MAX_MISSING_FRAMES
            ]

            for track_id in expired_ids:
                last_seen_frame.pop(track_id, None)
                previous_stable_side.pop(track_id, None)
                last_counted_frame.pop(track_id, None)

            # 7. Draw statistics panel.
            panel_height = 125
            cv2.rectangle(
                frame, (5, 5), (390, panel_height), (25, 25, 25), -1
            )

            stats = [
                f"Entries: {entries}",
                f"Exits: {exits}",
                f"Net crossings: {entries - exits}",
                f"Frame: {frames_processed}/{total_frames}",
            ]

            for index, text in enumerate(stats):
                cv2.putText(
                    frame,
                    text,
                    (16, 30 + index * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0) if index < 3 else (255, 255, 255),
                    2,
                )

            writer.write(frame)

            if frames_processed % 50 == 0:
                print(
                    f"Processed {frames_processed}/{total_frames} frames",
                    flush=True,
                )

    finally:
        capture.release()
        writer.release()

    # 8. Save crossing-event CSV.
    with open(output_csv, "w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "frame",
            "time_seconds",
            "track_id",
            "direction",
            "staff",
        ]
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(events)

    # Save dashboard-compatible summary report.
    report_path = PROJECT_DIR / "outputs" / "footfall_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", newline="", encoding="utf-8") as file:
        report = csv.writer(file)
        report.writerow(["Metric", "Value"])
        report.writerows([
            ("Total entries", entries),
            ("Total exits", exits),
            ("Net movement", entries - exits),
            ("Person detections across frames", total_person_detections),
        ])

    # 9. Final report.
    print("\n======================================")
    print(" VISIONMIND AI - FOOTFALL REPORT")
    print("======================================")
    print(f"Video: {VIDEO_FILE.name}")
    print(f"Frames processed: {frames_processed}")
    print(f"Person detections across frames: {total_person_detections}")
    print(f"Customer entry crossings: {entries}")
    print(f"Customer exit crossings: {exits}")
    print(f"Net crossings: {entries - exits}")
    print(f"Configured staff IDs: {sorted(STAFF_TRACK_IDS)}")
    print(f"Staff crossing events excluded: {staff_crossings}")
    print(f"Annotated video: {output_video}")
    print(f"Crossing event CSV: {output_csv}")
    print("--------------------------------------")
    print("Verify direction labels against the footage.")
    print("Counts are crossing events, not guaranteed unique customers.")
    print("Staff exclusion only works for correctly identified track IDs.")
    print("Net crossings are not an occupancy measurement.")
    print("======================================")


if __name__ == "__main__":
    main()
