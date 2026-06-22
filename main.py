import cv2
import numpy as np
from ultralytics import YOLO
from sort.sort import Sort

# Load YOLOv8 Nano Model
model = YOLO("yolov8n.pt")

# Initialize SORT Tracker
tracker = Sort()

# Open Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    success, frame = cap.read()

    if not success:
        print("Failed to read from webcam")
        break

    # YOLO Detection
    results = model(frame, conf=0.25, verbose=False)

    detections = np.empty((0, 5))

    for r in results:
        boxes = r.boxes

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]

            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            conf = float(box.conf[0])

            cls = int(box.cls[0])
            class_name = model.names[cls]

            # Add detection for SORT
            currentArray = np.array(
                [[x1, y1, x2, y2, conf]],
                dtype=np.float32
            )

            detections = np.vstack((detections, currentArray))

            # Draw detection box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"{class_name} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

    # SORT Tracking
    tracked_objects = tracker.update(detections)

    for result in tracked_objects:
        x1, y1, x2, y2, track_id = result

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            f"ID: {int(track_id)}",
            (x1, y2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imshow("YOLOv8 + SORT Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()