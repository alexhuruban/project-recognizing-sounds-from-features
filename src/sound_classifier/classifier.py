from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sound_classifier.audio_io import load_wav_mono
from sound_classifier.features import extract_features
def load_dataset(split_dir: str, target_sr: int = 16000) -> tuple[np.ndarray, list[str], list[str]]:
    paths = sorted(Path(split_dir).rglob("*.wav"))
    features = []
    labels = []
    names = []
    for p in paths:
        samples = load_wav_mono(str(p), target_sr=target_sr)
        vec = extract_features(samples, target_sr)
        features.append(vec)
        labels.append(p.parent.name)
        names.append(p.name)
    return np.vstack(features), labels, names
def main() -> None:
    X_train, y_train, _ = load_dataset("data/train")
    X_test, y_test, test_names = load_dataset("data/test")
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Train samples: {len(y_train)}, Test samples: {len(y_test)}")
    print(f"Test accuracy: {acc:.2%}\n")
    for name, true_lbl, pred_lbl in zip(test_names, y_test, y_pred):
        print(f"{name:25s} | true: {true_lbl:10s} | pred: {pred_lbl}")
    print("\n" + classification_report(y_test, y_pred, zero_division=0))
if __name__ == "__main__":
    main()
