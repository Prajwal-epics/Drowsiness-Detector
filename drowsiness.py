import cv2
import mediapipe as mp
import pygame
import time

# __define-ocg__ using mediapipe instead of dlib
varOcg = 0  

# Initialize alarm sound
pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                  refine_landmarks=True, min_detection_confidence=0.5)

# Eye landmark points
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_points):
    p1 = landmarks[eye_points[0]]
    p2 = landmarks[eye_points[1]]
    p3 = landmarks[eye_points[2]]
    p4 = landmarks[eye_points[3]]
    p5 = landmarks[eye_points[4]]
    p6 = landmarks[eye_points[5]]

    vertical1 = ((p2.x - p6.x)**2 + (p2.y - p6.y)**2)**0.5
    vertical2 = ((p3.x - p5.x)**2 + (p3.y - p5.y)**2)**0.5
    horizontal = ((p1.x - p4.x)**2 + (p1.y - p4.y)**2)**0.5

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

cap = cv2.VideoCapture(0)

EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 0
ALARM_FRAMES = 15  # how long eyes closed before alarm triggers

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)

            ear = (left_ear + right_ear) / 2

            if ear < EAR_THRESHOLD:
                CLOSED_FRAMES += 1
            else:
                CLOSED_FRAMES = 0
                pygame.mixer.music.stop()

            if CLOSED_FRAMES > ALARM_FRAMES:
                pygame.mixer.music.play()

            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Drowsiness Detector (MediaPipe)", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

