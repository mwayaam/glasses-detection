"""
train.py
Trains the glasses/no_glasses classifier using transfer learning.

Expected data layout (ImageFolder style):

data/
├── train/
│   ├── glasses/       (images of people wearing glasses)
│   └── no_glasses/    (images of people not wearing glasses)
└── val/
    ├── glasses/
    └── no_glasses/

Run:
    python train.py --epochs 15 --batch_size 32
"""

import argparse
import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from model import build_model, IMG_SIZE

DATA_DIR = "data"
MODEL_OUT = "glasses_model.h5"


def get_generators(batch_size):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        shear_range=0.1,
        brightness_range=[0.8, 1.2],
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="binary",
        classes=["no_glasses", "glasses"],  # index 0 = no_glasses, 1 = glasses
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "val"),
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="binary",
        classes=["no_glasses", "glasses"],
    )
    return train_gen, val_gen


def plot_history(history, out_path="training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["accuracy"], label="train_acc")
    axes[0].plot(history.history["val_accuracy"], label="val_acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train_loss")
    axes[1].plot(history.history["val_loss"], label="val_loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved training curves to {out_path}")


def main(args):
    train_gen, val_gen = get_generators(args.batch_size)

    print("Class indices:", train_gen.class_indices)

    model = build_model(input_shape=(*IMG_SIZE, 3), fine_tune=False)

    callbacks = [
        ModelCheckpoint(MODEL_OUT, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Optional fine-tuning stage: unfreeze top layers of the backbone
    if args.fine_tune_epochs > 0:
        print("\nStarting fine-tuning stage...")
        model = build_model(input_shape=(*IMG_SIZE, 3), fine_tune=True)
        model.load_weights(MODEL_OUT)
        history_ft = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
        )
        for k in history.history:
            history.history[k] += history_ft.history[k]

    plot_history(history)
    print(f"\nTraining complete. Best model saved as {MODEL_OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine_tune_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    main(args)
