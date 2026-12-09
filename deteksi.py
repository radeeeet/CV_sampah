import cv2
from ultralytics import YOLO

model = YOLO("best (2).pt")
url = "http://192.168.8.181:8080/video"
cap = cv2.VideoCapture(url)

organic_keywords = ["organic", "food", "fruit", "vegetable", "sisa"]

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.35)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id].lower()

            if any(k in class_name for k in organic_keywords):
                label = "Organik"
                color = (0, 255, 0)
            else:
                label = "Anorganik"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

    cv2.imshow("Deteksi Sampah", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()