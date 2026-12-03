
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.model_selection import train_test_split

# Configuration
DATASET_PATH = "dataset/GTSRB/Final_Training/Images"
MODEL_PATH = "models/traffic_sign_model.keras"

IMG_SIZE = (32, 32)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 43

tf.keras.utils.set_random_seed(42)

# 1. Load dataset
images = []
labels = []

print("Loading Traffic Sign Dataset...")

for class_id in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_id)

    if not os.path.isdir(class_path):
        continue

    csv_path = os.path.join(class_path, f"GT-{class_id}.csv")
    df = pd.read_csv(csv_path, sep=";")

    for _, row in df.iterrows():

        image_path = os.path.join(class_path, row["Filename"])

        try:
            image = Image.open(image_path).convert("RGB")
            image = image.resize(IMG_SIZE)

            images.append(np.array(image))
            labels.append(int(row["ClassId"]))

        except Exception as error:
            print("Skipping:", image_path, error)

print("Dataset loading completed!")

# 2. Convert into NumPy arrays
X = np.array(images, dtype=np.uint8)
y = np.array(labels, dtype=np.int64)

# 3. Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

del X, y, images, labels

# 4. Create TensorFlow datasets
train_ds = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train)
)

train_ds = (
    train_ds
    .shuffle(10000)
    .batch(BATCH_SIZE)
    .map(
        lambda x, y: (
            tf.cast(x, tf.float32) / 255.0,
            y
        ),
        num_parallel_calls=1
    )
    .prefetch(1)
)

val_ds = tf.data.Dataset.from_tensor_slices(
    (X_val, y_val)
)

val_ds = (
    val_ds
    .batch(BATCH_SIZE)
    .map(
        lambda x, y: (
            tf.cast(x, tf.float32) / 255.0,
            y
        ),
        num_parallel_calls=1
    )
    .prefetch(1)
)

del X_train, X_val, y_train, y_val

# 5. Build CNN architecture
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(32, 32, 3)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])

# 6. Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN Model Summary:")
model.summary()

# 7. Training callbacks
os.makedirs("models", exist_ok=True)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

# 8. Train model
print("\nStarting CNN Training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# 9. Evaluate model
print("\nEvaluating Model...")

loss, accuracy = model.evaluate(val_ds)

print("\nTraining Completed!")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(f"Validation Loss: {loss:.4f}")

model.save(MODEL_PATH)

print("Model saved at:", MODEL_PATH)
