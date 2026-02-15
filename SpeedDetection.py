import cv2
import os
import numpy as np
import time
import psutil
import csv
from datetime import datetime
from collections import deque, defaultdict
from ultralytics import YOLO
import supervision as sv

# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_PATH = r"C:\Users\farde\Downloads\Bellevue_150th_SE38th__2017-09-11_16-08-35.mp4"

if os.path.isdir(VIDEO_PATH):
    files = [
        os.path.join(VIDEO_PATH, f)
        for f in os.listdir(VIDEO_PATH)
        if f.endswith(".mp4")
    ]
    TARGET_VIDEO = files[0] if files else None
else:
    TARGET_VIDEO = VIDEO_PATH

SPEED_LIMIT = 40
VEHICLE_CLASSES = [2, 3, 5, 7]

FPS = 30
METERS_PER_SECOND_TO_KMH = 3.6
SMOOTHING_WINDOW = 5

LOG_FILE = "6Metadata.csv"

# Create CSV if not exists
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "vehicle_type",
            "speed_kmh",
            "direction"
        ])

# ============================================================
# UTILS
# ============================================================

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def get_calibration_roi(frame):
    pts = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))
            print(f"Point {len(pts)} recorded: {(x, y)}")

    window_name = "CALIBRATION - Click 4 Points"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)

    while len(pts) < 4:
        temp_frame = frame.copy()
        for p in pts:
            cv2.circle(temp_frame, p, 5, (0, 0, 255), -1)

        if len(pts) > 1:
            cv2.polylines(temp_frame, [np.array(pts)], False, (0, 255, 255), 2)

        cv2.imshow(window_name, temp_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit()

    cv2.destroyWindow(window_name)
    return order_points(np.array(pts))

# ============================================================
# MAIN
# ============================================================

def run_speed_estimation(video_path):

    if not video_path or not os.path.exists(video_path):
        print("Error: Video file not found.")
        return

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()

    if not ret:
        print("Error reading video.")
        return

    src_pts = get_calibration_roi(frame)

    try:
        real_width = float(input("Width (meters): "))
        real_height = float(input("Height (meters): "))
    except ValueError:
        real_width, real_height = 20.0, 20.0

    dst_pts = np.array([
        [0, 0],
        [real_width, 0],
        [real_width, real_height],
        [0, real_height]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    roi_poly = src_pts.astype(int)

    model = YOLO("yolov8n.pt")
    tracker = sv.ByteTrack()

    track_history = defaultdict(lambda: deque(maxlen=20))
    vehicle_speeds = {}
    vehicle_types = {}
    logged_ids = set()

    box_annotator = sv.BoxAnnotator(thickness=2)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ================= SYSTEM MONITOR =================
        cpu_usage = psutil.cpu_percent(interval=None)
        ram_usage = psutil.virtual_memory().percent
        print(f"[SYSTEM] CPU: {cpu_usage:.1f}% | RAM: {ram_usage:.1f}%")
        # ==================================================

        results = model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = detections[np.isin(detections.class_id, VEHICLE_CLASSES)]
        detections = tracker.update_with_detections(detections)

        cv2.polylines(frame, [roi_poly], True, (255, 255, 0), 2)

        points = detections.get_anchors_coordinates(
            anchor=sv.Position.BOTTOM_CENTER
        )

        for i, tracker_id in enumerate(detections.tracker_id):

            if tracker_id is None:
                continue

            tracker_id = int(tracker_id)

            # Store vehicle type
            class_id = int(detections.class_id[i])
            vehicle_types[tracker_id] = model.model.names[class_id]

            x, y = points[i]

            is_inside_zone = (
                cv2.pointPolygonTest(
                    roi_poly,
                    (int(x), int(y)),
                    False
                ) >= 0
            )

            pt_original = np.array([[[x, y]]], dtype="float32")
            pt_transformed = cv2.perspectiveTransform(
                pt_original,
                matrix
            )[0][0]

            current_time = time.time()

            track_history[tracker_id].append(
                (pt_transformed[0],
                 pt_transformed[1],
                 current_time)
            )

            if is_inside_zone and \
               len(track_history[tracker_id]) >= SMOOTHING_WINDOW:

                p_now = track_history[tracker_id][-1]
                p_old = track_history[tracker_id][-SMOOTHING_WINDOW]

                dx = p_now[0] - p_old[0]
                dy = p_now[1] - p_old[1]

                distance_meters = np.sqrt(dx**2 + dy**2)
                time_diff = p_now[2] - p_old[2]

                if time_diff > 0:
                    speed_mps = distance_meters / time_diff
                    speed_kmh = speed_mps * METERS_PER_SECOND_TO_KMH

                    if speed_kmh < 2:
                        speed_kmh = 0

                    vehicle_speeds[tracker_id] = int(speed_kmh)

                    # ---------------- DIRECTION ----------------
                    if abs(dx) > abs(dy):
                        direction = "EAST" if dx > 0 else "WEST"
                    else:
                        direction = "SOUTH" if dy > 0 else "NORTH"

                    # ---------------- LOG ONCE ----------------
                    if tracker_id not in logged_ids and speed_kmh > 0:

                        with open(LOG_FILE, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                vehicle_types.get(tracker_id, "Unknown"),
                                int(speed_kmh),
                                direction
                            ])

                        logged_ids.add(tracker_id)

        frame = box_annotator.annotate(scene=frame, detections=detections)

        for box, tracker_id in zip(detections.xyxy, detections.tracker_id):

            if tracker_id is None:
                continue

            tracker_id = int(tracker_id)
            speed = vehicle_speeds.get(tracker_id, 0)

            x1, y1, x2, y2 = map(int, box)

            color = (0, 255, 0)
            if speed > SPEED_LIMIT:
                color = (0, 0, 255)

            label = f"ID:{tracker_id} {speed} km/h"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        cv2.imshow("Accurate Speed Tracking", frame)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_speed_estimation(TARGET_VIDEO)
