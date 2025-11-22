import cv2

def draw_boxes(frame, boxes):
    for box in boxes:
        x1, y1, x2, y2 = box["bbox"]
        cls = box["class_id"]
        conf = box["confidence"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f"{cls}:{conf}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
