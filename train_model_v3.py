import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ==========================================
# 1. НАСТРОЙКИ
# ==========================================
DATA_DIR = "Vienna_Waste_Dataset_V3" # Наша новая идеальная папка!
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("📦 Загрузка сбалансированного датасета V3...")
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
print(f"\n📝 Наши 8 идеальных визуальных категорий: {class_names}")

# Оптимизация
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 2. АУГМЕНТАЦИЯ (Убийца бликов)
# ==========================================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(factor=0.2),
    layers.RandomContrast(factor=0.2),
])

# ==========================================
# 3. ЭТАП 1: ПРОГРЕВ (EfficientNetB0)
# ==========================================
print("\n🔥 ЭТАП 1: Создаем архитектуру EfficientNetB0...")

# ВАЖНО: EfficientNetB0 не нуждается в слое Rescaling(1./127.5)!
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
x = layers.Dropout(0.5)(x) # Жесткий дропаут против переобучения!
outputs = layers.Dense(len(class_names), activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

print("\n🚀 Греем верхние слои (10 эпох)...")
history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# ==========================================
# 4. ЭТАП 2: FINE-TUNING (Глубокое обучение)
# ==========================================
print("\n🧠 ЭТАП 2: Размораживаем 30% ИИ для распознавания текстур...")

base_model.trainable = True

# Размораживаем только верхние 30% слоев
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# --- ПРОФЕССИОНАЛЬНЫЕ КОЛЛБЭКИ ---
# Сохраняем ЛУЧШУЮ модель в процессе
checkpoint = callbacks.ModelCheckpoint(
    'best_model_v3.keras', # Используем современный формат .keras вместо .h5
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

print("\n🚀 Начинаем финальное обучение! (До 50 эпох)")
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=[checkpoint, early_stopping, reduce_lr]
)

# ==========================================
# 5. ЭКСПОРТ (TFLITE)
# ==========================================
print("\n💾 Обучение завершено! Конвертация лучшей модели в TFLite...")

# Загружаем ту версию, которая показала себя лучше всего на экзамене
best_model = tf.keras.models.load_model('best_model_v3.keras')

converter = tf.lite.TFLiteConverter.from_keras_model(best_model)
# Делаем модель легкой для телефона без потери качества
converter.optimizations = [tf.lite.Optimize.DEFAULT] 
tflite_model = converter.convert()

with open('vienna_waste_model_V3.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ Идеальная V3-модель сохранена как 'vienna_waste_model_V3.tflite'!")
print("✅ Файл с 8 лейблами сохранен как 'labels_v3.txt'!")