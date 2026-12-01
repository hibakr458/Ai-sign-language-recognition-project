import pandas as pd
import os
import joblib
from hand_features import normalize_dataset

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Charger les données
df = pd.read_csv("data/gestures.csv")


print("Dataset shape:")
print(df.shape)


# Use complete collection sessions assigned to each split.
if "split" not in df.columns:
    raise ValueError(
        "The dataset has no 'split' column. Collect at least one session "
        "with the updated collect_data.py and mark it as test."
    )

train_df = df[df["split"] == "train"]
test_df = df[df["split"] == "test"]

if train_df.empty:
    raise ValueError("No training examples found. Collect a session marked 'train'.")
if test_df.empty:
    raise ValueError(
        "No test examples found. Collect a separate session marked 'test' "
        "for each gesture you want to evaluate."
    )

if "session_id" in df.columns:
    train_sessions = set(train_df["session_id"].dropna().astype(str))
    test_sessions = set(test_df["session_id"].dropna().astype(str))
    overlap = train_sessions & test_sessions
    if overlap:
        raise ValueError("A collection session cannot be both train and test.")

print("Training examples:", len(train_df))
print("Test examples:", len(test_df))
unseen_test_labels = sorted(set(test_df["label"]) - set(train_df["label"]))
if unseen_test_labels:
    raise ValueError(
        "These test labels have no training examples: "
        + ", ".join(unseen_test_labels)
    )


# Séparer X et y

X_train = normalize_dataset(
    train_df.drop(columns=["label", "session_id", "split"], errors="ignore").to_numpy()
)
y_train = train_df["label"]
X_test = normalize_dataset(
    test_df.drop(columns=["label", "session_id", "split"], errors="ignore").to_numpy()
)
y_test = test_df["label"]


# Création du modèle

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


print("Training model...")


# Entraînement

model.fit(
    X_train,
    y_train
)


# Evaluation

predictions = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    predictions
)


print("\nAccuracy:")
print(accuracy)


print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=sorted(set(y_train) | set(y_test)),
        zero_division=0
    )
)


# Sauvegarde

if not os.path.exists("models"):
    os.makedirs("models")


joblib.dump(
    model,
    "models/gesture_model.pkl"
)


print("\nModel saved successfully!")
