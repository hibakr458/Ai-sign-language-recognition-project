from collections import Counter, deque

import cv2
import mediapipe as mp
import joblib
import numpy as np
from hand_features import normalize_landmarks

PREDICTION_WINDOW = 7
MIN_STABLE_PREDICTIONS = 5
MIN_CONFIDENCE = 0.8

# Load model
model = joblib.load("models/gesture_model.pkl")

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Camera
cap = cv2.VideoCapture(0)
recent_predictions = deque(maxlen=PREDICTION_WINDOW)

while True:
    success, img = cap.read()

    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Extract landmarks
            landmarks = []

            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            data = normalize_landmarks(landmarks).reshape(1, -1)

            # Prediction
            prediction = model.predict(data)[0]

            # Confidence
            probabilities = model.predict_proba(data)
            confidence = np.max(probabilities)

            # Add only confident predictions to the smoothing window.
            if confidence >= MIN_CONFIDENCE:
                recent_predictions.append(prediction)
            else:
                recent_predictions.append(None)

            # Display a label only after it appears consistently.
            confident_predictions = [
                item for item in recent_predictions if item is not None
            ]
            if confident_predictions:
                most_common_label, count = Counter(
                    confident_predictions
                ).most_common(1)[0]
                display_text = (
                    most_common_label
                    if count >= MIN_STABLE_PREDICTIONS
                    else "..."
                )
            else:
                display_text = "..."

            cv2.putText(
                img,
                f"Letter/Word: {display_text}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Confidence
            cv2.putText(
                img,
                f"Confidence: {confidence * 100:.2f}%",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    else:
        # Nothing detected
        recent_predictions.clear()
        cv2.putText(
            img,
            "Letter/Word: ...",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # Show camera
    cv2.imshow("AI Sign Language Recognition", img)

    # Quit
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cap.release()
hands.close()
cv2.destroyAllWindows()
