from ultralytics import YOLO
import cv2
import os
import time

# Locate model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.pt")

# Load model
model = YOLO(MODEL_PATH)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

print("Webcam started. Press Q to exit.")

prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # Run detection
    results = model(frame, conf=0.30, stream=True)

    weapon_detected = False

    for r in results:

        boxes = r.boxes

        if boxes is None:
            continue

        for box in boxes:

            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = model.names[cls]

            if conf < 0.30:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            weapon_detected = True

            label = f"{name} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    if weapon_detected:
        cv2.putText(frame, "WEAPON DETECTED", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    # FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    cv2.putText(frame, f"FPS: {int(fps)}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # Show frame
    cv2.imshow("Weapon Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopping webcam...")
        break

cap.release()
cv2.destroyAllWindows()