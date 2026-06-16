from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import os

# Create results folder
os.makedirs("results", exist_ok=True)

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Binary classification
# Keep only Setosa and Versicolor
mask = y != 2

X = X[mask]
y = y[mask]

# Scale features
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Create confusion matrix
disp = ConfusionMatrixDisplay.from_estimator(
    model,
    X_test,
    y_test,
    display_labels=[
        "Setosa",
        "Versicolor"
    ]
)

plt.title("Logistic Regression Confusion Matrix")

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

print(
    "Saved: results/confusion_matrix.png"
)

plt.show()