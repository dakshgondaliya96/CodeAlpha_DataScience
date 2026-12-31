# TASK 1: Iris Flower Classification
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Load the data (keep Iris.csv in the same folder)
df = pd.read_csv("Iris.csv")
print(df.head())
print(df["Species"].value_counts())

# 2. Inputs = the 4 measurements, output = species (Id is only a row number)
X = df.drop(columns=["Id", "Species"])
y = df["Species"]

# 3. Split: 80% training, 20% testing, same class balance in both
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Compare models using 5-fold cross-validation on the training data only
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC()),
}
scores = {}
for name, m in models.items():
    scores[name] = cross_val_score(m, X_train, y_train, cv=5).mean()
    print(f"{name}: CV accuracy = {scores[name]:.3f}")

# 5. Train the best model
best = max(scores, key=scores.get)
model = models[best].fit(X_train, y_train)

# 6. Evaluate on unseen test data
pred = model.predict(X_test)
print("\nBest model:", best)
print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred))
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
plt.title(f"Confusion Matrix - {best}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# 7. Predict a new flower
new = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
print("Prediction for new flower:", model.predict(new)[0])
