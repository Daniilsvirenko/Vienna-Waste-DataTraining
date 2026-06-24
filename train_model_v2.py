import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Settings.
DATA_DIR = "Vienna_Waste_Dataset_V2"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32 # Legion can handle 32 comfortably.

print("Loading dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE)

class_names = train_ds.class_names
with open("labels_v2.txt", "w") as f:
    f.write("\n".join(class_names))
print(f"\nNew 6 categories: {class_names}")

# Optimization.
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# New augmentation to reduce glare sensitivity.
# ==========================================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(factor=0.2), # Helps the model ignore overexposed highlights.
    layers.RandomContrast(factor=0.2),   # Emphasizes bag texture.
])

# ==========================================
# Stage 1: warmup (train only the top layers).
# ==========================================
print("\nStage 1: Building the architecture and warming up the top layers...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build the model with the Functional API for more reliable TFLite conversion.
inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = layers.Rescaling(1./127.5, offset=-1)(x) # Built-in normalization.
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# Warm up for 8 epochs so the base adapts to the new colors from RandomBrightness.
history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8
)

# ==========================================
# Stage 2: fine-tuning with callbacks.
# ==========================================
print("\nStage 2: Unfreezing the AI for deeper training...")

base_model.trainable = True

fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# --- Advanced callbacks ---
early_stopping = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=6, # Allow a little more patience because the dataset is large.
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=1e-7
)

print("\nStarting final training! Up to 50 epochs with smart stopping enabled.")
TOTAL_EPOCHS = 50

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=TOTAL_EPOCHS,
    callbacks=[early_stopping, reduce_lr]
)

# ==========================================
# Stage 3: export.
# ==========================================
print("\nTraining complete! The model reached its best available result.")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('vienna_waste_model_V2.tflite', 'wb') as f:
    f.write(tflite_model)

print("V2 model saved as 'vienna_waste_model_V2.tflite'!")
