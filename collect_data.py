import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Counters
hello_count = 0
yes_count = 0
no_count = 0
thankyou_count = 0

# Create dataset folder if not exists
if not os.path.exists("dataset"):
    os.makedirs("dataset")

file_path = "dataset/gestures.csv"

# Create CSV file if not exists
if not os.path.isfile(file_path):
    with open(file_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = []
        for i in range(21):
            header += [f"x{i}", f"y{i}"]
        header.append("label")
        writer.writerow(header)

print("Press:")
print("H for Hello")
print("Y for Yes")
print("N for No")
print("T for ThankYou")
print("Q to Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    label = None
    landmarks = []

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])

    cv2.imshow("Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('h'):
        label = "hello"
    elif key == ord('y'):
        label = "yes"
    elif key == ord('n'):
        label = "no"
    elif key == ord('t'):
        label = "thankyou"
    elif key == ord('q'):
        break

    # Save data
    if label and result.multi_hand_landmarks:
        with open(file_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(landmarks + [label])

        if label == "hello":
            hello_count += 1
            print(f"Hello count: {hello_count}")

        elif label == "yes":
            yes_count += 1
            print(f"Yes count: {yes_count}")

        elif label == "no":
            no_count += 1
            print(f"No count: {no_count}")

        elif label == "thankyou":
            thankyou_count += 1
            print(f"ThankYou count: {thankyou_count}")

cap.release()
cv2.destroyAllWindows()