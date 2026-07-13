"""
model.py
Defines the CNN architecture for the Glasses Detection System using
transfer learning on top of MobileNetV2 (lightweight, fast, great for
real-time webcam inference).
"""

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

IMG_SIZE = (128, 128)  # width, height fed into the network


def build_model(input_shape=(128, 128, 3), fine_tune=False):
    """
    Builds a binary classifier (glasses / no_glasses) on top of a
    MobileNetV2 backbone pretrained on ImageNet.

    Args:
        input_shape: shape of input images (H, W, C)
        fine_tune: if True, unfreezes the last 20 layers of the backbone
                   for fine-tuning (use only after initial training).

    Returns:
        A compiled tf.keras Model.
    """
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )

    base_model.trainable = fine_tune
    if fine_tune:
        # Only unfreeze the last 20 layers to avoid destroying learned features
        for layer in base_model.layers[:-20]:
            layer.trainable = False

    inputs = Input(shape=input_shape)
    x = base_model(inputs, training=fine_tune)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(1, activation="sigmoid")(x)  # binary output

    model = Model(inputs, outputs)

    lr = 1e-5 if fine_tune else 1e-4
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
