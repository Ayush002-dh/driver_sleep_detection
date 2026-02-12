import cv2
import mediapipe as mp
import numpy as np
import winsound

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)
eye_closed_frames = 0

# EAR threshold
EAR_THRESHOLD = 0.20

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            h, w, _ = frame.shape

            # Left eye landmarks
            left_eye_idx = [33, 160, 158, 133, 153, 144]
            left_eye = np.array([
                [int(face_landmarks.landmark[i].x * w),
                 int(face_landmarks.landmark[i].y * h)]
                for i in left_eye_idx
            ])

            ear = eye_aspect_ratio(left_eye)

            if ear < EAR_THRESHOLD:
                eye_closed_frames += 1
                cv2.putText(frame, "EYES CLOSED", (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                eye_closed_frames = 0
                cv2.putText(frame, "EYES OPEN", (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if eye_closed_frames > 10:
                cv2.putText(frame, "WAKE UP!", (150, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                winsound.Beep(1200, 800)

    cv2.imshow("High Accuracy Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
