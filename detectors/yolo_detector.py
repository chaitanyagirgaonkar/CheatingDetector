from ultralytics import YOLO

class YoloDetector:
    def __init__(self, model="yolov8s.pt"):
        self.model = YOLO(model)

    def detect(self, frame):
        results = self.model(frame, conf=0.5)
        boxes = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls = int(box.cls[0])
            conf = round(float(box.conf[0]), 2)
            boxes.append({
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "class_id": cls,
                "confidence": conf
            })
        return boxes
