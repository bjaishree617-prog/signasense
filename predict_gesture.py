import cv2
import mediapipe as mp
import joblib
import pyttsx3
import time

# Load trained model
model = joblib.load("gesture_model.pkl")

# Initialize voice engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

current_gesture = "Detecting..."
last_spoken = ""
last_spoken_time = 0
speak_interval = 3   # Speak every 3 seconds (stable demo)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])

            prediction = model.predict([landmarks])
            current_gesture = prediction[0]
    else:
        current_gesture = "No Hand Detected"

    # ===== Voice Logic =====
    current_time = time.time()

    if (
        current_gesture != "No Hand Detected" and
        current_time - last_spoken_time > speak_interval
    ):
        engine.say(current_gesture)
        engine.runAndWait()
        last_spoken_time = current_time

    # ===== Professional UI Overlay =====
    cv2.rectangle(frame, (0, 0), (600, 110), (0, 0, 0), -1)

    cv2.putText(
        frame,
        "SignaSense - Live Detection",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Detected: {current_gesture}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("SignaSense - Gesture Prediction", frame)

    # ===== Screenshot Feature =====
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        cv2.imwrite("captured_result.jpg", frame)
        print("Screenshot saved as captured_result.jpg")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()