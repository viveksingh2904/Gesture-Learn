import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/gesture_model.h5")
data = np.load("data/dataset.npz", allow_pickle=True)
classes = data["classes"]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
cap = cv2.VideoCapture(0)

while cap.isOpened():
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

            X = np.array(row).reshape(1,21,3,1)
            pred = model.predict(X)
            label = classes[np.argmax(pred)]

            cv2.putText(frame, label, (50,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

    cv2.imshow("GestureLearn", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
