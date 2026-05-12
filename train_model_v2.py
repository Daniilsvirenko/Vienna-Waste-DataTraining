import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# Настройки
DATA_DIR = "Vienna_Waste_Dataset_V2"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32 # Legion легко потянет 32

print("📦 Загрузка датасета...")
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
print(f"\n📝 Наши новые 6 категорий: {class_names}")

# Оптимизация
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 🌪 НОВАЯ АУГМЕНТАЦИЯ (Убийца бликов!)
# ==========================================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(factor=0.2), # <--- ВАЖНО: Учит игнорировать засветы
    layers.RandomContrast(factor=0.2),   # <--- ВАЖНО: Подчеркивает текстуру пакетиков
])

# ==========================================
# ЭТАП 1: ПРОГРЕВ (Обучение только верхушки)
# ==========================================
print("\n🔥 ЭТАП 1: Собираем архитектуру и греем верхние слои...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False, 
    weights='imagenet'
)
base_model.trainable = False 

# Собираем модель (Functional API надежнее для конвертации в TFLite)
inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = layers.Rescaling(1./127.5, offset=-1)(x) # Встроенная нормализация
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

# Греем 8 эпох (базе нужно чуть больше времени, чтобы привыкнуть к новым цветам от RandomBrightness)
history_warmup = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8 
)

# ==========================================
# ЭТАП 2: FINE-TUNING (Глубокое дообучение с коллбэками)
# ==========================================
print("\n🧠 ЭТАП 2: Размораживаем мозг ИИ для глубокого обучения...")

base_model.trainable = True

fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# --- ТВОИ ПРОДВИНУТЫЕ КОЛЛБЭКИ ---
early_stopping = callbacks.EarlyStopping(
    monitor='val_accuracy', 
    patience=6, # Дадим чуть больше терпения, так как данных много
    restore_best_weights=True 
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.2, 
    patience=2, 
    min_lr=1e-7
)

print("\n🚀 Начинаем финальное обучение! (До 50 эпох, умная остановка включена)")
TOTAL_EPOCHS = 50

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=TOTAL_EPOCHS,
    callbacks=[early_stopping, reduce_lr]
)

# ==========================================
# ЭТАП 3: ЭКСПОРТ
# ==========================================
print("\n💾 Обучение завершено! Модель взяла свой абсолютный максимум.")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('vienna_waste_model_V2.tflite', 'wb') as f:
    f.write(tflite_model)
    
print("✅ Идеальная V2-модель сохранена как 'vienna_waste_model_V2.tflite'!")