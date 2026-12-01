import cv2
import mediapipe as mp


# Initialisation MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils


# Ouvrir la caméra
cap = cv2.VideoCapture(0)


while True:

    success, img = cap.read()

    if not success:
        break


    # OpenCV utilise BGR, MediaPipe utilise RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


    # Détection de la main
    results = hands.process(img_rgb)


    # Si une main est détectée
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Dessiner les points et connexions
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


    # Affichage
    cv2.imshow(
        "AI Hand Tracking - Press Q to quit",
        img
    )


    # Quitter avec Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()


