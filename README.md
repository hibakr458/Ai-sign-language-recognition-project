# Reconnaissance de gestes de la main

Prototype Python de reconnaissance de gestes statiques à partir d'une webcam. MediaPipe détecte les points de la main, puis un modèle Random Forest entraîné avec scikit-learn prédit une classe.

## Fonctionnement

1. La webcam fournit une image.
2. MediaPipe détecte jusqu'à une main et calcule 21 points (landmarks), avec leurs coordonnées `x`, `y` et `z`.
3. Le script de collecte enregistre ces 63 valeurs avec l'étiquette du geste dans un fichier CSV.
4. Les coordonnées sont recentrées sur le poignet et mises à l'échelle par la taille de la paume.
5. Le script d'entraînement apprend à associer ces caractéristiques normalisées aux étiquettes.
6. Le script de reconnaissance applique le même traitement et affiche la prédiction en direct.

## Gestes présents dans les données

Le fichier `data/gestures.csv` contient actuellement 27 744 exemples et 14 classes : `A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`, `I`, `HELLO`, `MY`, `NO`, `THANK YOU` et `YES`.

Les étiquettes décrivent les classes présentes dans le fichier. Elles ne signifient pas que le système traduit une langue des signes complète.

## Prérequis

- Windows (les commandes ci-dessous sont écrites pour PowerShell)
- Python 3.11 recommandé
- Une webcam

Bibliothèques utilisées : OpenCV (`opencv-python`), MediaPipe, Pandas, NumPy, scikit-learn, Joblib et pyttsx3 (uniquement pour le test vocal).

## Installation

Dans PowerShell, depuis le dossier du projet :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloque l'activation de l'environnement, tu peux appeler directement son interpréteur sans l'activer :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

L'environnement `venv` déjà présent dans ce dépôt est propre à la machine qui l'a créé. Il est préférable de créer ton propre environnement avec les commandes ci-dessus.

## Utilisation

### 1. Vérifier le suivi de la main

```powershell
python test_hand_tracking.py
```

Une fenêtre caméra affiche la main détectée et ses points. Appuie sur `Q` pour quitter.

### 2. Collecter des exemples

```powershell
python collect_data.py
```

Saisis l'étiquette du geste, puis choisis `train` ou `test` pour cette séance. Garde la main visible devant la caméra ; appuie sur `Q` pour arrêter. Chaque lancement reçoit un identifiant de séance et les exemples sont ajoutés à `data/gestures.csv`.

Choisis `train` pour les exemples utilisés par le modèle. Choisis `test` pour une séance distincte qui servira seulement à l'évaluation. Les anciennes lignes du CSV sont conservées et considérées comme données d'entraînement ; comme elles n'ont pas d'identifiant de séance, elles restent regroupées comme données historiques.

### 3. Entraîner le modèle

```powershell
python train_model.py
```

Le script entraîne le modèle uniquement sur les séances `train` et évalue les résultats sur les séances `test`. Il vérifie qu'une séance n'est pas utilisée dans les deux groupes, puis sauvegarde le modèle dans `models/gesture_model.pkl`. Pour une évaluation utile, collecte une séance de test séparée pour chaque classe que tu veux mesurer.

### 4. Lancer la reconnaissance

```powershell
python recognize_gesture.py
```

Le script affiche le geste prédit lorsque la confiance dépasse 80 %, ainsi que la confiance estimée. Appuie sur `Q` pour quitter.

### Test vocal facultatif

```powershell
python test_voice.py
```

Ce script vérifie séparément la synthèse vocale. Elle n'est pas reliée aux prédictions de gestes.

## Fichiers du projet

| Fichier ou dossier | Rôle |
| --- | --- |
| `collect_data.py` | Collecte des coordonnées de main et les ajoute au CSV |
| `train_model.py` | Entraîne, évalue et sauvegarde le classifieur |
| `recognize_gesture.py` | Reconnaît les gestes en direct depuis la webcam |
| `hand_features.py` | Normalise les landmarks de la même façon pour l'entraînement et la reconnaissance |
| `test_hand_tracking.py` | Démo de détection et de suivi de la main |
| `test_voice.py` | Test indépendant de synthèse vocale |
| `requirements.txt` | Dépendances Python avec versions fixées |
| `data/gestures.csv` | Exemples de coordonnées et étiquettes |
| `models/gesture_model.pkl` | Modèle entraîné utilisé par la reconnaissance |

## Limites connues

- Le prototype classe des postures de main à partir d'une image ; il ne reconnaît pas encore les gestes définis par un mouvement ou des séquences.
- Il suit une seule main et prédit une classe à la fois. Il ne traduit pas des phrases ni une langue des signes complète.
- La normalisation réduit les effets de la position et de la taille de la main dans l'image, mais ne compense pas toutes les différences d'orientation, de caméra ou de personne.
- L'évaluation actuelle utilise un découpage aléatoire des lignes. Si des exemples proches issus de la même séance se retrouvent dans les deux groupes, le score peut surestimer les performances sur de nouvelles personnes ou séances.
- Le score de confiance du classifieur n'est pas une garantie que la prédiction est correcte.

Les anciennes lignes du CSV ne contiennent pas d'identifiant de séance et sont regroupées en données historiques d'entraînement. Les nouvelles séances portent un identifiant et sont affectées explicitement à l'entraînement ou au test.

## Pistes d'amélioration

- Valider les étiquettes lors de la collecte et mesurer le nombre d'exemples par classe.
- Évaluer sur des séances ou participants absents de l'entraînement et examiner une matrice de confusion.
- Lisser les prédictions sur plusieurs images pour stabiliser l'affichage.
- Ajouter un fichier de dépendances avec des versions testées et une courte vidéo de démonstration.
