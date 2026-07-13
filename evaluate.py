"""
evaluate.py
Evaluates the trained model on the validation/test set and prints
accuracy, precision, recall, F1-score, and a confusion matrix.

Run:
    python evaluate.py --model glasses_model.h5
"""

import argparse
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

from model import IMG_SIZE

DATA_DIR = "data"


def main(model_path, batch_size):
    model = load_model(model_path)

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        f"{DATA_DIR}/val",
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="binary",
        classes=["no_glasses", "glasses"],
        shuffle=False,
    )

    preds = model.predict(test_gen, verbose=1)
    y_pred = (preds > 0.5).astype(int).flatten()
    y_true = test_gen.classes

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["no_glasses", "glasses"]))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="glasses_model.h5")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    main(args.model, args.batch_size)
