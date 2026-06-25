"""
ML Classifier Module
Supports SVM, Random Forest, and Neural Network classifiers for ASD detection.
"""
import os
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from config import (
    MODEL_DIR, CLASSIFIER_TYPE, RANDOM_SEED,
    RF_N_ESTIMATORS, RF_MAX_DEPTH,
    SVM_KERNEL, SVM_C,
    NN_HIDDEN_LAYERS, NN_EPOCHS, NN_LEARNING_RATE,
    CLASS_NAMES, TEST_SPLIT,
)


def build_classifier(model_type=CLASSIFIER_TYPE):
    """Build a classifier of the specified type."""
    if model_type == "svm":
        return SVC(
            kernel=SVM_KERNEL, C=SVM_C,
            probability=True, random_state=RANDOM_SEED
        )
    elif model_type == "rf":
        return RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    elif model_type == "nn":
        return MLPClassifier(
            hidden_layer_sizes=tuple(NN_HIDDEN_LAYERS),
            max_iter=NN_EPOCHS,
            learning_rate_init=NN_LEARNING_RATE,
            random_state=RANDOM_SEED,
            early_stopping=True,
            validation_fraction=0.1,
        )
    else:
        raise ValueError(f"Unknown classifier type: {model_type}")


def train_classifier(X, y, model_type=CLASSIFIER_TYPE):
    """
    Train a classifier on the provided features and labels.

    Args:
        X: numpy array of shape (n_samples, n_features)
        y: numpy array of shape (n_samples,)  — 0 or 1
        model_type: "svm", "rf", or "nn"

    Returns:
        model: trained classifier
        scaler: fitted StandardScaler
        report: classification report dict
    """
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    # Train
    model = build_classifier(model_type)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"Classifier: {model_type.upper()}")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
    print(f"Confusion Matrix:\n{cm}")
    print(f"{'='*50}\n")

    return model, scaler, report


def save_model(model, scaler, model_type=CLASSIFIER_TYPE):
    """Save trained model and scaler to disk."""
    model_path = os.path.join(MODEL_DIR, f"{model_type}_classifier.pkl")
    scaler_path = os.path.join(MODEL_DIR, f"{model_type}_scaler.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Model saved to {model_path}")
    return model_path


def load_model(model_type=CLASSIFIER_TYPE):
    """Load a trained model and scaler from disk."""
    model_path = os.path.join(MODEL_DIR, f"{model_type}_classifier.pkl")
    scaler_path = os.path.join(MODEL_DIR, f"{model_type}_scaler.pkl")

    if not os.path.exists(model_path):
        return None, None

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def predict(model, scaler, features):
    """
    Make a prediction on a single feature vector.

    Returns:
        label: 0 or 1
        probability: float (probability of the predicted class)
        proba_array: array of probabilities for each class
    """
    features = features.reshape(1, -1)
    features_scaled = scaler.transform(features)
    label = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0]
    return int(label), float(proba[label]), proba


if __name__ == "__main__":
    # Quick test with random data
    np.random.seed(42)
    X = np.random.randn(200, 675)  # 200 samples, 675 features (512+64+99)
    y = np.random.randint(0, 2, 200)

    model, scaler, report = train_classifier(X, y, model_type="rf")
    save_model(model, scaler, model_type="rf")

    # Test prediction
    test_feat = np.random.randn(675)
    label, prob, proba = predict(model, scaler, test_feat)
    print(f"Prediction: {label}, Probability: {prob:.4f}, Proba: {proba}")
