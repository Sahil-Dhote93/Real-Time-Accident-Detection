import torch
import cv2
import time
import sys
from pathlib import Path
from twilio.rest import Client
import requests

# Add yolov5 path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0] / 'yolov5'
sys.path.append(str(ROOT))

from models.common import DetectMultiBackend
from utils.general import non_max_suppression
from utils.torch_utils import select_device

# Twilio configuration
account_sid = 'Enter your SID '
auth_token = 'Enter your Token number'
client = Client(account_sid, auth_token)
FROM_NUMBER = 'Twilio Number'
TO_NUMBER = 'Enter Ambulance number'

# Get live location
def get_location_link():
    try:
        response = requests.get('https://ipinfo.io')
        data = response.json()
        loc = data.get('loc')
        city = data.get('city', '')
        region = data.get('region', '')
        country = data.get('country', '')
        if loc:
            maps_link = f"https://maps.google.com/?q={loc}"
            return f"{city}, {region}, {country} ({loc})\nMap: {maps_link}"
        else:
            return "Location unavailable"
    except:
        return "Location unavailable"

# Send alert via SMS
def send_alert(location):
    try:
        message = client.messages.create(
            body=f"🚨 Accident detected at:\n{location}",
            from_=FROM_NUMBER,
            to=TO_NUMBER
        )
        print(f"[+] SMS sent: {message.sid}")
    except Exception as error:
        print(f"[!] Failed to send SMS: {error}")

# Load detection model
device = select_device('')
model = DetectMultiBackend('yolov5s.pt', device=device)
model.warmup(imgsz=(1, 3, 640, 640))
names = model.names

# Start webcam
cap = cv2.VideoCapture(0)
print("[INFO] Webcam started")

accident_detected = False
last_alert_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read frame")
        break

    img = cv2.resize(frame, (640, 640))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
    tensor = tensor.unsqueeze(0)

    pred = model(tensor)
    detections = non_max_suppression(pred, conf_thres=0.4, iou_thres=0.5)

    vehicles = []
    for det in detections:
        if det is not None and len(det):
            for *xyxy, conf, cls in det:
                cls_name = names[int(cls)]
                if cls_name in ['car', 'truck', 'bus']:
                    center_x = (xyxy[0] + xyxy[2]) / 2
                    center_y = (xyxy[1] + xyxy[3]) / 2
                    vehicles.append(((xyxy[0], xyxy[1], xyxy[2], xyxy[3]), (center_x, center_y)))
                    cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])),
                                  (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
                    cv2.putText(frame, cls_name, (int(xyxy[0]), int(xyxy[1]) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    for i in range(len(vehicles)):
        for j in range(i + 1, len(vehicles)):
            c1 = vehicles[i][1]
            c2 = vehicles[j][1]
            distance = ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2) ** 0.5
            if distance < 50:
                cv2.putText(frame, "🚨 ACCIDENT DETECTED", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                if not accident_detected or time.time() - last_alert_time > 15:
                    loc_text = get_location_link()
                    send_alert(loc_text)
                    last_alert_time = time.time()
                    accident_detected = True

    cv2.imshow("Accident Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

