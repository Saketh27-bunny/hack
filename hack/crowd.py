from ultralytics import YOLO
import cv2
import numpy as np

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Threshold for people per segment
OVER_CROWD_THRESHOLD = 2

# Grid size (rows x cols)
ROWS, COLS = 3, 3

cap = cv2.VideoCapture(0)  # 0 = webcam

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    height, width, _ = frame.shape
    segment_counts = [[0 for _ in range(COLS)] for _ in range(ROWS)]

    # Run YOLOv8
    results = model(frame)

    annotated_frame = frame.copy()

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # person
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                cx = int((xyxy[0] + xyxy[2]) / 2)
                cy = int((xyxy[1] + xyxy[3]) / 2)

                row = min(ROWS - 1, cy * ROWS // height)
                col = min(COLS - 1, cx * COLS // width)
                segment_counts[row][col] += 1

                # Draw person bbox and center
                cv2.rectangle(annotated_frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                cv2.circle(annotated_frame, (cx, cy), 5, (0, 0, 255), -1)

    # Draw grid lines and alerts
    for i in range(1, ROWS):
        y = i * height // ROWS
        cv2.line(annotated_frame, (0, y), (width, y), (255, 255, 255), 1)

    for j in range(1, COLS):
        x = j * width // COLS
        cv2.line(annotated_frame, (x, 0), (x, height), (255, 255, 255), 1)

    # Display count and status per segment
    for i in range(ROWS):
        for j in range(COLS):
            x = j * width // COLS
            y = i * height // ROWS
            count = segment_counts[i][j]
            color = (0, 255, 0) if count < OVER_CROWD_THRESHOLD else (0, 0, 255)
            label = f"{count}"
            if count >= OVER_CROWD_THRESHOLD:
                label += " ⚠️"
            cv2.putText(annotated_frame, label, (x + 10, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Segmented Overcrowd Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
