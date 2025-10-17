from ultralytics import YOLO
import cv2
import torch
import time
from playsound import playsound
import threading
import os

# ✅ Auto-select device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {device.upper()}")

# ✅ Build model path safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "personbest.pt")

if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model file not found at {MODEL_PATH}")
    exit()

# ✅ Load YOLO model
model = YOLO(MODEL_PATH)
print(f"✅ Loaded model from: {MODEL_PATH}")

# ✅ Initialize camera
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Error: Could not open camera.")
    exit()

cap.set(3, 640)
cap.set(4, 480)

print("✅ Camera started. Press 'Q' to quit.")

# ✅ Define restricted zone
restricted_zone = (350, 150, 600, 400)

# ✅ Sound alert helper (background thread)
def play_alert():
    threading.Thread(target=playsound, args=("alert.mp3",), daemon=True).start()

alert_cooldown = 3  # seconds between alerts
last_alert_time = 0

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Failed to read frame.")
        break

    start = time.time()
    results = model.predict(frame, conf=0.5, device=device, verbose=False)
    annotated_frame = frame.copy()

    # Draw restricted area
    x1, y1, x2, y2 = restricted_zone
    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(annotated_frame, "Restricted Area", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # ✅ Detections
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        if label.lower() not in ["person", "worker"]:
            continue

        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
        cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2

        cv2.rectangle(annotated_frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
        cv2.circle(annotated_frame, (cx, cy), 4, (255, 255, 255), -1)
        cv2.putText(annotated_frame, label, (bx1, by1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # ✅ Alert if person in restricted zone
        if x1 < cx < x2 and y1 < cy < y2:
            now = time.time()
            if now - last_alert_time > alert_cooldown:
                print("🚨 ALERT: Worker in restricted area!")
                play_alert()
                last_alert_time = now

            cv2.putText(annotated_frame, "⚠ ALERT!", (bx1, by1 - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    # ✅ FPS display
    fps = 1 / (time.time() - start)
    cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Worker Safety System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("🟢 Detection stopped.")
