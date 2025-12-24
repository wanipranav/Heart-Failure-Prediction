import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score

# ---------------------------
# Load dataset
# ---------------------------
DATA_URL = "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"
df = pd.read_csv(DATA_URL)

X = df.drop("target", axis=1)
y = df["target"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# KNN + PCA pipeline
# ---------------------------
knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=5)),
    ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance"))
])

knn_pipeline.fit(X_train, y_train)

# Calibrate KNN
knn_calibrated = CalibratedClassifierCV(
    knn_pipeline, method="sigmoid", cv=5
)
knn_calibrated.fit(X_train, y_train)

# ---------------------------
# Logistic Regression + PCA
# ---------------------------
logreg_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=5)),
    ("logreg", LogisticRegression(max_iter=1000))
])

logreg_pipeline.fit(X_train, y_train)

# Calibrate Logistic Regression
logreg_calibrated = CalibratedClassifierCV(
    logreg_pipeline, method="sigmoid", cv=5
)
logreg_calibrated.fit(X_train, y_train)

# ---------------------------
# Evaluation
# ---------------------------
for name, model in {
    "KNN Calibrated": knn_calibrated,
    "LogReg Calibrated": logreg_calibrated
}.items():
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name} accuracy: {acc:.4f}")

# ---------------------------
# Save calibrated models
# ---------------------------
joblib.dump(knn_calibrated, "models/knn_pca.joblib")
joblib.dump(logreg_calibrated, "models/logreg_pca.joblib")

print("✅ Calibrated models saved successfully")
