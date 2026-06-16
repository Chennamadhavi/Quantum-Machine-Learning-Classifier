# Quantum Machine Learning Classifier using the Iris Dataset

## Overview

This project implements and compares Classical Machine Learning and Quantum Machine Learning approaches for classification on the Iris dataset.

The goal is to explore how Variational Quantum Classifiers (VQC) perform compared to traditional machine learning algorithms such as Logistic Regression, Support Vector Machines (SVM), and Random Forests.

The project was developed using Qiskit Machine Learning and Scikit-Learn.

---

## Project Objectives

* Understand the fundamentals of Quantum Machine Learning.
* Implement a Variational Quantum Classifier (VQC).
* Compare quantum and classical machine learning models.
* Analyze the strengths and limitations of current quantum algorithms.

---

## Technologies Used

### Programming Language

* Python 3.14

### Classical Machine Learning

* Scikit-Learn
* NumPy
* Pandas
* Matplotlib

### Quantum Computing

* Qiskit
* Qiskit Machine Learning
* Qiskit Algorithms

---

## Project Structure

```text
QuantumMLClassifier/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── classical_iris.py
│   ├── quantum_test.py
│   ├── vqc_iris.py
│   └── compare_models.py
│
├── results/
│   ├── confusion_matrix.png
│   ├── accuracy_comparison.png
│   └── results.txt
│
└── docs/
    └── project_report.pdf
```

---

## Dataset

### Iris Dataset

The Iris dataset contains 150 flower samples with four numerical features:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

For the quantum classification experiment, the dataset was converted into a binary classification problem:

| Class      | Label |
| ---------- | ----- |
| Setosa     | 0     |
| Versicolor | 1     |

Virginica samples were removed to simplify the quantum classification task.

---

## Classical Machine Learning Models

The following classical models were implemented:

### Logistic Regression

A linear classification algorithm commonly used as a baseline model.

### Support Vector Machine (SVM)

A powerful classifier that finds the optimal separating hyperplane.

### Random Forest

An ensemble learning method based on multiple decision trees.

---

## Quantum Machine Learning Model

### Variational Quantum Classifier (VQC)

The quantum model consists of:

1. Feature Encoding using ZZFeatureMap
2. Variational Quantum Circuit using RealAmplitudes
3. Optimization using COBYLA
4. Classification using VQC

Quantum Pipeline:

```text
Iris Dataset
      ↓
Feature Scaling
      ↓
ZZFeatureMap
      ↓
Variational Circuit
      ↓
COBYLA Optimizer
      ↓
VQC
      ↓
Prediction
```

---

## Experimental Results

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | ~96%     |
| SVM                 | ~100%    |
| Random Forest       | ~100%    |
| Quantum VQC         | ~80%     |

Results may vary slightly depending on optimization and train-test splits.

---

## Key Findings

### Classical Models

* Achieved higher accuracy on this small dataset.
* Trained faster.
* Required less computational overhead.

### Quantum Model

* Successfully classified Iris samples using a quantum circuit.
* Demonstrated the complete Quantum Machine Learning workflow.
* Achieved competitive performance despite limited quantum resources.

### Observation

Quantum Machine Learning does not automatically outperform classical machine learning. Current quantum models remain an active area of research and are most promising for future large-scale optimization and learning tasks.

---

## Future Improvements

* Train on larger datasets.
* Experiment with different feature maps.
* Explore deeper variational circuits.
* Implement Quantum Neural Networks (QNN).
* Develop Hybrid Quantum-Classical Models using PennyLane and PyTorch.
* Evaluate performance on real quantum hardware.

---

## How to Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the classical model:

```bash
python src/classical_iris.py
```

Run the quantum classifier:

```bash
python src/vqc_iris.py
```

Compare all models:

```bash
python src/compare_models.py
```

---

## Author

Quantum Machine Learning Project developed as part of a practical exploration of Quantum Computing, Variational Quantum Algorithms, and Quantum Artificial Intelligence.
