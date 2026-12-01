import cv2
import mediapipe as mp
import pandas as pd
import os
import uuid

ALLOWED_LABELS = {
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "HELLO", "MY", "NO", "THANK YOU", "YES"
}


# Création du dossier data
if not os.path.exists("data"):
    os.makedirs("data")


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils


data = []

while True:
    label = input(
        "Enter gesture label (A, B, C, D, E, F, G, H, I, HELLO, MY, NO, THANK YOU, YES): "
    ).strip().upper()
    if label in ALLOWED_LABELS:
        break
    print("Unknown label. Please choose one of the listed labels.")

while True:
    dataset_split = input("Use this session for training or testing? (train/test): ").strip().lower()
    if dataset_split in {"train", "test"}:
        break
    print("Please enter 'train' or 'test'.")

session_id = uuid.uuid4().hex[:12]

print("Collecting data for:", label)
print("Press Q to stop")


cap = cv2.VideoCapture(0)


while True:

    success, img = cap.read()

    if not success:
        break


    img_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(img_rgb)


    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            landmarks = []

            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)
                landmarks.append(lm.z)


            landmarks.append(label)

            data.append(landmarks)


            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


    cv2.putText(
        img,
        f"Collecting: {label} Samples: {len(data)}",
        (10,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )


    cv2.imshow(
        "Data Collection",
        img
    )


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break



cap.release()
cv2.destroyAllWindows()


# Sauvegarde CSV

columns = []

for i in range(21):
    columns += [
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ]

columns.append("label")


df = pd.DataFrame(
    data,
    columns=columns
)
df["session_id"] = session_id
df["split"] = dataset_split


file_path = "data/gestures.csv"


if os.path.exists(file_path):

    old = pd.read_csv(file_path)

    # Existing examples predate session tracking; keep them as training data.
    if "session_id" not in old.columns:
        old["session_id"] = "legacy"
    else:
        old["session_id"] = old["session_id"].fillna("legacy")

    if "split" not in old.columns:
        old["split"] = "train"
    else:
        old["split"] = old["split"].fillna("train")

    df = pd.concat(
        [old, df],
        ignore_index=True
    )


df.to_csv(
    file_path,
    index=False
)


print("Dataset saved!")
print(df.tail())
