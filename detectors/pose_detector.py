import cv2
import mediapipe as mp
import numpy as np

class PoseDetector:
    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # 3D model points (nose, chin, eyes, mouth corners)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -63.6, -12.5),         # Chin
            (-43.3, 32.7, -26.0),        # Left eye left corner
            (43.3, 32.7, -26.0),         # Right eye right corner
            (-28.9, -28.9, -24.1),       # Left mouth corner
            (28.9, -28.9, -24.1)         # Right mouth corner
        ])

    def get_head_direction(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return "UNKNOWN", 0

        lm = results.multi_face_landmarks[0].landmark

        # 6 key FaceMesh landmarks (indices from MediaPipe)
        nose = (lm[1].x * w, lm[1].y * h)
        chin = (lm[152].x * w, lm[152].y * h)
        left_eye = (lm[33].x * w, lm[33].y * h)
        right_eye = (lm[263].x * w, lm[263].y * h)
        left_mouth = (lm[61].x * w, lm[61].y * h)
        right_mouth = (lm[291].x * w, lm[291].y * h)

        image_points = np.array([
            nose,
            chin,
            left_eye,
            right_eye,
            left_mouth,
            right_mouth
        ], dtype="double")

        # Camera matrix
        focal_length = w
        cam_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ])

        dist_coeffs = np.zeros((4, 1))

        success, rvec, tvec = cv2.solvePnP(
            self.model_points, image_points, cam_matrix, dist_coeffs
        )

        if not success:
            return "UNKNOWN", 0

        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)

        yaw = angles[1]  # left/right rotation

        # Direction logic
        if yaw > 15:
            return "LOOKING RIGHT", yaw
        elif yaw < -15:
            return "LOOKING LEFT", yaw
        elif abs(yaw) > 35:
            return "TURNING BACK", yaw
        else:
            return "FORWARD", yaw
