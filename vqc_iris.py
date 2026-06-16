from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.algorithms import VQC
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler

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

print(f"Dataset Size: {len(X)} samples")

# =========================
# Feature Scaling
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

print(f"Training Samples: {len(X_train)}")
print(f"Testing Samples: {len(X_test)}")

# =========================
# Quantum Feature Map
# =========================

feature_map = ZZFeatureMap(
    feature_dimension=4,
    reps=2
)

# =========================
# Variational Circuit
# =========================

ansatz = RealAmplitudes(
    num_qubits=4,
    reps=4
)

# =========================
# Optimizer
# =========================

optimizer = COBYLA(
    maxiter=500
)

# =========================
# Sampler
# =========================

sampler = StatevectorSampler()

# =========================
# Training Callback
# =========================

objective_values = []

def callback(weights, objective):
    objective_values.append(objective)

    if len(objective_values) % 10 == 0:
        print(
            f"Iteration {len(objective_values)} | "
            f"Loss = {objective:.6f}"
        )

# =========================
# Quantum Classifier
# =========================

vqc = VQC(
    sampler=sampler,
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer,
    callback=callback
)

# =========================
# Train
# =========================

print("\nTraining Quantum Classifier...\n")

vqc.fit(X_train, y_train)

# =========================
# Predictions
# =========================

predictions = vqc.predict(X_test)

# =========================
# Evaluation
# =========================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n=========================")
print("RESULTS")
print("=========================")

print(f"Quantum Accuracy: {accuracy:.4f}")

print("\nPredictions:")
print(predictions)

print("\nActual Labels:")
print(y_test)

# =========================
# Final Statistics
# =========================

print("\nTotal Optimization Steps:",
      len(objective_values))

if len(objective_values) > 0:
    print(
        "Final Loss:",
        objective_values[-1]
    )