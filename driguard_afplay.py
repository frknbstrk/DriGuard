import cv2
import mediapipe as mp
import os
import time

LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

EYE_THRESHOLD = 1.0
ALARM_INTERVAL = 1.0
REQUIRED_SLEEP_TIME = 2.0

alarm_triggered = False
last_alarm_time = 0
eye_closed_start_time = None

def get_eye_ratio(landmarks, eye_points):
    left = landmarks[eye_points[1]]
    right = landmarks[eye_points[5]]
    top = landmarks[eye_points[2]]
    bottom = landmarks[eye_points[4]]
    hor = ((left.x - right.x) ** 2 + (left.y - right.y) ** 2) ** 0.5
    ver = ((top.x - bottom.x) ** 2 + (top.y - bottom.y) ** 2) ** 0.5
    return hor / ver

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        mesh = results.multi_face_landmarks[0].landmark
        left_ratio = get_eye_ratio(mesh, LEFT_EYE_INDICES)
        right_ratio = get_eye_ratio(mesh, RIGHT_EYE_INDICES)
        avg_ratio = (left_ratio + right_ratio) / 2

        cv2.putText(frame, f"Goz Orani: {avg_ratio:.2f}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        current_time = time.time()

        if avg_ratio < EYE_THRESHOLD:
            if eye_closed_start_time is None:
                eye_closed_start_time = current_time
            elif current_time - eye_closed_start_time >= REQUIRED_SLEEP_TIME:
                if current_time - last_alarm_time >= ALARM_INTERVAL:
                    os.system("afplay alarm.wav &")
                    last_alarm_time = current_time
                    cv2.putText(frame, "UYKU ALGILANDI!", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        else:
            eye_closed_start_time = None
            last_alarm_time = 0

    cv2.imshow("DriGuard - Pro", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
