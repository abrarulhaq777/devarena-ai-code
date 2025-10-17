from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import cv2
import torch
import os
import time
import atexit
import requests
from datetime import datetime

app = FastAPI()

# ---------------------------
# Cooldown setup
# ---------------------------
last_detection_time = 0
DETECTION_COOLDOWN = 30  # 10 minutes = 600 seconds

# ---------------------------
# Paths
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "detections")
os.makedirs(IMAGES_DIR, exist_ok=True)

SERVER_URL = "http://localhost:8000"  # FastAPI server URL
NODE_SERVER_URL = "http://localhost:5000/api/detections"  # Node.js endpoint

# Serve saved detection images
app.mount("/detections", StaticFiles(directory=IMAGES_DIR), name="detections")

# ---------------------------
# Device setup
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {device.upper()}")

# ---------------------------
# Load models
# ---------------------------
PERSON_MODEL_PATH = os.path.join(BASE_DIR, "personbest.pt")
PPE_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
person_model = YOLO(PERSON_MODEL_PATH)
ppe_model = YOLO(PPE_MODEL_PATH)

# ---------------------------
# Webcam setup
# ---------------------------
cap = cv2.VideoCapture(1)
cap.set(3, 640)
cap.set(4, 480)

RESTRICTED_ALPHA = 0.2
restricted_side = "right"
MAX_FPS = 10
FRAME_INTERVAL = 1 / MAX_FPS

# ---------------------------
# Helper: save and send detection to Node.js
# ---------------------------
def send_detection_to_node(annotated_frame):
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"detection_{timestamp}.jpg"
        filepath = os.path.join(IMAGES_DIR, filename)

        # Save annotated image
        cv2.imwrite(filepath, annotated_frame)

        # Prepare URL
        image_url = f"{SERVER_URL}/detections/{filename}"

        # Send to Node.js
        data = {"timestamp": datetime.now().isoformat(), "image": image_url}
        response = requests.post(NODE_SERVER_URL, json=data)
        if response.status_code == 200:
            print(f"✅ Detection sent to Node.js: {image_url}")
        else:
            print(f"❌ Failed to send detection: {response.status_code}")
    except Exception as e:
        print("❌ Error sending detection:", e)

# ---------------------------
# Video feed endpoint
# ---------------------------
@app.get("/video_feed")
def video_feed(side: str = "right"):
    global restricted_side
    restricted_side = side

    def generate():
        global last_detection_time
        last_frame_time = 0

        while True:
            success, frame = cap.read()
            if not success:
                break

            current_time = time.time()
            if current_time - last_frame_time < FRAME_INTERVAL:
                continue
            last_frame_time = current_time

            annotated = frame.copy()
            img_height, img_width = frame.shape[:2]

            # Half-frame restricted area overlay
            if restricted_side == "left":
                x1, y1, x2, y2 = 0, 0, img_width // 2, img_height
            else:
                x1, y1, x2, y2 = img_width // 2, 0, img_width, img_height

            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)
            cv2.addWeighted(overlay, RESTRICTED_ALPHA, annotated, 1 - RESTRICTED_ALPHA, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(annotated, f"Restricted Area ({restricted_side.upper()})",
                        (x1 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

            # ---------------------------
            # Track highest confidence
            # ---------------------------
            highest_conf = 0
            best_frame = None

            # ---------------------------
            # Person detection
            # ---------------------------
            person_results = person_model.predict(frame, conf=0.3, device=device, verbose=False, imgsz=640)
            for box in person_results[0].boxes:
                cls_id = int(box.cls[0])
                label = person_model.names[cls_id]
                conf = float(box.conf[0])
                x1_box, y1_box, x2_box, y2_box = map(int, box.xyxy[0])
                cx, cy = (x1_box + x2_box) // 2, (y1_box + y2_box) // 2

                if x1 < cx < x2 and y1 < cy < y2 and label.lower() in ["person", "worker", "human", "man", "woman"]:
                    cv2.rectangle(annotated, (x1_box, y1_box), (x2_box, y2_box), (0, 255, 0), 2)
                    cv2.putText(annotated, f"{label} {conf:.2f}", (x1_box, y1_box - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(annotated, "⚠ ALERT!", (x1_box, y1_box - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                    if conf > highest_conf:
                        highest_conf = conf
                        best_frame = annotated.copy()

            # ---------------------------
            # PPE detection
            # ---------------------------
            ppe_results = ppe_model.predict(frame, conf=0.5, device=device, verbose=False)
            for box in ppe_results[0].boxes:
                cls_id = int(box.cls[0])
                label = ppe_model.names[cls_id]
                conf = float(box.conf[0])
                x1_box, y1_box, x2_box, y2_box = map(int, box.xyxy[0])

                if label.startswith("NO-") and conf >= 0.8:
                    cv2.rectangle(annotated, (x1_box, y1_box), (x2_box, y2_box), (0, 0, 255), 2)
                    cv2.putText(annotated, f"{label} {conf:.2f}", (x1_box, y1_box - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                    if conf > highest_conf:
                        highest_conf = conf
                        best_frame = annotated.copy()

            # ---------------------------
            # Send detection (once every 10 min)
            # ---------------------------
            if best_frame is not None and (current_time - last_detection_time > DETECTION_COOLDOWN):
                last_detection_time = current_time
                print(f"📸 Sending detection with confidence: {highest_conf:.2f}")
                send_detection_to_node(best_frame)
            else:
                if best_frame is not None:
                    remaining = int(DETECTION_COOLDOWN - (current_time - last_detection_time))
                    if remaining > 0:
                        print(f"⏳ Cooldown active — next alert in {remaining} sec")

            # Stream video frame
            ret, buffer = cv2.imencode('.jpg', annotated)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    return StreamingResponse(generate(), media_type='multipart/x-mixed-replace; boundary=frame')

# ---------------------------
# Cleanup on exit
# ---------------------------
@atexit.register
def cleanup():
    if cap.isOpened():
        cap.release()
    cv2.destroyAllWindows()
    print("🟢 Webcam released and OpenCV windows closed.")
