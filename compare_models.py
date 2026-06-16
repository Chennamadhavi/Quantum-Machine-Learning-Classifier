from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# =========================
# Load Dataset
# =========================

iris = load_iris()

X = iris.data
y = iris.target

# Keep only Setosa (0) and Versicolor (1)
mask = y != 2

X = X[mask]
y = y[mask]

# =========================
# Scale Features
# =========================

scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# =========================
# Train/Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Models
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# =========================
# Train & Evaluate
# =========================

print("\nCLASSICAL MODEL COMPARISON")
print("=" * 40)

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    results[name] = accuracy

    print(f"{name:<25} {accuracy:.4f}")

# =========================
# Add Quantum Result
# =========================

quantum_accuracy = 0.80   # Replace with your latest VQC result

results["Quantum VQC"] = quantum_accuracy

print(f"{'Quantum VQC':<25} {quantum_accuracy:.4f}")

print("\nFINAL COMPARISON")
print("=" * 40)

for model, score in sorted(
    results.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{model:<25} {score:.4f}")