from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .config import MODEL_PATH, REPORT_DIR
from .data import load_mnist
from .predict import load_model


def evaluate() -> None:
    model = load_model(MODEL_PATH)
    (_, _), (x_test, y_test) = load_mnist()
    probabilities = model.predict(x_test, verbose=0)
    y_pred = probabilities.argmax(axis=1)

    report = classification_report(y_test, y_pred, digits=4)
    matrix = confusion_matrix(y_test, y_pred)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    np.savetxt(REPORT_DIR / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")

    print(report)
    print(f"Confusion matrix saved to {REPORT_DIR / 'confusion_matrix.csv'}")


if __name__ == "__main__":
    evaluate()
