import cv2
import os
import time
from detectors.yolo_detector import YoloDetector
from detectors.pose_detector import PoseDetector
from utils.draw import draw_boxes
from utils.email_sender import send_email_with_attachment

# -----------------------------------------
# Ensure screenshot folder exists
# -----------------------------------------
if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

def save_screenshot(frame, label):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"screenshots/{label}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"[✔] Screenshot saved: {filename}")
    return filename


# -----------------------------------------
# Initialize Detectors
# -----------------------------------------
yolo = YoloDetector("yolov8s.pt")
pose = PoseDetector()

cap = cv2.VideoCapture(0)

alert_sent = False  # Send email only once


# -----------------------------------------
# Main Loop
# -----------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read camera.")
        break

    # YOLO detections
    detections = yolo.detect(frame)

    # 3D head pose detection
    direction, yaw = pose.get_head_direction(frame)

    # Draw YOLO boxes
    draw_boxes(frame, detections)

    # Display head direction text
    cv2.putText(frame, f"Head: {direction}  (Yaw: {yaw:.1f})",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255), 2)

    # -----------------------------------------
    # Detect cheating event
    # -----------------------------------------
    mobile_detected = False
    cheat_detected = False

    for d in detections:
        if d["class_id"] == 67:      # Mobile phone
            mobile_detected = True
            cv2.putText(frame, "MOBILE DETECTED!", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255), 3)

        if d["class_id"] in [73, 75]:   # Book, paper-like
            cheat_detected = True
            cv2.putText(frame, "CHEAT PAPER DETECTED!", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 3)

    if (mobile_detected or cheat_detected) and not alert_sent:

        label = "mobile" if mobile_detected else "cheat"
        screenshot_path = save_screenshot(frame, label)

        # Send Email
        send_email_with_attachment(
            to_email="receivermail@gmail.com",
            subject="⚠ Cheating Detected!",
            body="Cheating detected. Screenshot attached.",
            attachment_path=screenshot_path
        )

        alert_sent = True

        print("\n[⚠] Cheating detected. Email sent. Program terminating...\n")
        break  # EXIT loop immediately


    # -----------------------------------------
    # SHOW WINDOW
    # -----------------------------------------
    cv2.imshow("Cheating Detection + Email Alert", frame)

    # Handle window close or 'q' key
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or cv2.getWindowProperty("Cheating Detection + Email Alert", 0) < 0:
        print("\n[INFO] Window closed by user. Exiting program.\n")
        break


# -----------------------------------------
# CLEAN EXIT
# -----------------------------------------
cap.release()
cv2.destroyAllWindows()
exit()   # Ensure program stops fully
