import cv2
from ultralytics import YOLO
import time
import winsound


model = YOLO("yolov8n.pt")


CONFIDENCE_THRESHOLD = 0.55
ALERT_INTERVAL = 3  
last_alert_time = 0


animal_alerts = {
   
    "dog": "MEDIUM ALERT",      
    "cat": "MEDIUM ALERT",        
    "cow": "MEDIUM ALERT",      
    "horse": "MEDIUM ALERT",    
    "sheep": "LOW ALERT",
    "bird": "LOW ALERT",
    "elephant": "HIGH ALERT",
    "bear": "HIGH ALERT",
    "zebra": "MEDIUM ALERT",
    "giraffe": "MEDIUM ALERT"
}


object_classes = [
   
    "bottle", "cup", "fork", "knife", "spoon", "bowl",
    "chair", "couch", "bed", "dining table",
    "clock", "book", "scissors",

    
    "sports ball", "frisbee", "skis", "snowboard", "kite",
    "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket",

    
    "backpack", "handbag", "suitcase"
]


vehicle_classes = [
    "bicycle", "car", "motorcycle", "bus",
    "truck", "train", "boat", "airplane"
]


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not accessible")
    exit()

print("✅ Detection Started | Press 'Q' to exit")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            if conf < CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            
            if label == "person":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"PERSON ({conf:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)
                continue

           
            if label in object_classes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"{label.upper()} ({conf:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 0, 0), 2)
                continue

            
            if label in vehicle_classes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, f"{label.upper()} ({conf:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 0), 2)
                continue

            
            if label in animal_alerts:
                alert_level = animal_alerts[label]

                if alert_level == "HIGH ALERT":
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame,
                            f"{label.upper()} - {alert_level} ({conf:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            color, 2)

                current_time = time.time()
                if current_time - last_alert_time > ALERT_INTERVAL:
                    print(f"⚠ ALERT: {label.upper()} detected ({alert_level})")

                    if alert_level == "MEDIUM ALERT":
                        winsound.Beep(900, 300)
                    elif alert_level == "HIGH ALERT":
                        winsound.Beep(1500, 1000)

                    last_alert_time = current_time

    cv2.imshow("Animal, Object & Vehicle Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
