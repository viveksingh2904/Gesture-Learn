import cv2
import mediapipe as mp
import pandas as pd
import os

GESTURE = input("Enter gesture label (A-Z): ").upper()
SAMPLES = int(input("Number of samples (e.g. 100): "))

os.makedirs("data/raw", exist_ok=True)
csv_path = f"data/raw/{GESTURE}.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
cap = cv2.VideoCapture(0)

data = []
count = 0

while cap.isOpened() and count < SAMPLES:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            row = []
            for lm in hand.landmark:
                row.extend([lm.x, lm.y, lm.z])
            row.append(GESTURE)
            data.append(row)
            count += 1

    cv2.putText(frame, f"Samples: {count}/{SAMPLES}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Collecting", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

cols = [f"f{i}" for i in range(63)] + ["label"]
df = pd.DataFrame(data, columns=cols)
df.to_csv(csv_path, index=False)

print(f"Saved {count} samples to {csv_path}")
