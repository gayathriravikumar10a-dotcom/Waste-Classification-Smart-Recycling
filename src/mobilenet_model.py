import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = 224
NUM_CLASSES = 6

def build_mobilenet_model():
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10)
    ])

    x = augmentation(inputs)

    # MobileNetV2 expects pixel values scaled to [-1, 1].
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1)(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="MobileNetV2_Waste_Classifier"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_mobilenet_model()
    model.summary()

    model.save("models/mobilenetv2_initial.keras")

    print("\nMOBILENETV2 MODEL CREATED SUCCESSFULLY!")
