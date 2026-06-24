import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ==========================================
# 1. Settings.
# ==========================================
DATA_DIR = "Vienna_Waste_Dataset_V3" # New target dataset folder.
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading balanced V3 dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
with open("labels_v3.txt", "w") as f:
    f.write("\n".join(class_names))
print(f"\nEight visual categories: {class_names}")

# Optimization.
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 2. Augmentation to reduce glare sensitivity.
# ==========================================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(factor=0.2),
    layers.RandomContrast(factor=0.2),
])

# ==========================================
# 3. Stage 1: warmup (EfficientNetB0).
# ==========================================
print("\nStage 1: Creating the EfficientNetB0 architecture...")

# EfficientNetB0 does not need a Rescaling(1./127.5) layer here.
base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x) # Strong dropout against overfitting.
outputs = layers.Dense(len(class_names), activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

print("\nWarming up the top layers for 10 epochs...")
history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# ==========================================
# 4. Stage 2: fine-tuning.
# ==========================================
print("\nStage 2: Unfreezing 30% of the AI for texture recognition...")

base_model.trainable = True

# Unfreeze only the top 30% of layers.
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# --- Professional callbacks ---
# Save the best model during training.
checkpoint = callbacks.ModelCheckpoint(
    'best_model_v3.keras', # Use the modern .keras format instead of .h5.
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'
)

early_stopping = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=7,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-7
)

print("\nStarting final training! Up to 50 epochs.")
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=[checkpoint, early_stopping, reduce_lr]
)

# ==========================================
# 5. Export (TFLite).
# ==========================================
print("\nTraining complete! Converting the best model to TFLite...")

# Load the best-performing version.
best_model = tf.keras.models.load_model('best_model_v3.keras')

converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
# Optimize the model for mobile without losing too much quality.
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('vienna_waste_model_V3.tflite', 'wb') as f:
    f.write(tflite_model)

print("V3 model saved as 'vienna_waste_model_V3.tflite'!")
print("File with 8 labels saved as 'labels_v3.txt'!")
