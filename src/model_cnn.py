import tensorflow as tf
from tensorflow.keras import layers, models

def build_mobilenet_model(num_classes: int = 3, input_size: int = 224) -> tf.keras.Model:
    """
    Build a transfer-learning MobileNetV2 model.
    
    Args:
        num_classes (int): Number of output classes.
        input_size (int): Image size (MobileNetV2 default = 224).
        
    Returns:
        tf.keras.Model: Compiled CNN model.
    """

    # Load MobileNetV2 base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(input_size, input_size, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False  # Freeze layers for speed & stability

    # Build model
    inputs = layers.Input(shape=(input_size, input_size, 3))

    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)

    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_mobilenet_model(num_classes=3)
    model.summary()
