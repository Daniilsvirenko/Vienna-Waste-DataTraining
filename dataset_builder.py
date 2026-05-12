import os
import shutil

# --- 1. НАСТРОЙКИ ПУТЕЙ ---
# Так как папки лежат прямо в корне проекта, указываем пути напрямую:
TRASHNET_PATH = "./trashnet"
GARBAGE_V2_PATH = "./garbage_v2"
REALWASTE_PATH = "./realwaste"

# Папка, где будет лежать наш финальный объединенный датасет
OUTPUT_DATASET_PATH = "./Vienna_Waste_Dataset"

# --- 2. ПРАВИЛА ОБЪЕДИНЕНИЯ (LABEL MAPPING) ---
# Ключ: Название итоговой папки (категория Вены)
# Значение: Список папок из исходных датасетов, которые пойдут в эту категорию
VIENNA_CATEGORIES = {
    "Altpapier": ["paper", "cardboard", "Paper", "Cardboard"],
    "Plastik_Dosen": ["plastic", "metal", "Plastic", "Metal"],
    "Biomuell": ["biological", "Food Organics", "Vegetation"],
    "Restmuell": ["trash", "Miscellaneous Trash"],
    "Glas": ["glass", "Glass"]
    # Заметь: классы 'shoes', 'clothes', 'battery' из Garbage V2 сюда не попали, 
    # скрипт их просто проигнорирует (как мы и хотели).
}

# --- 3. ФУНКЦИЯ ДЛЯ КОПИРОВАНИЯ ---
def merge_datasets():
    # Создаем базовую папку для готового датасета
    if not os.path.exists(OUTPUT_DATASET_PATH):
        os.makedirs(OUTPUT_DATASET_PATH)
        print(f"📁 Создана главная папка: {OUTPUT_DATASET_PATH}")

    # Создаем подпапки для каждой венской категории
    for category in VIENNA_CATEGORIES.keys():
        cat_path = os.path.join(OUTPUT_DATASET_PATH, category)
        if not os.path.exists(cat_path):
            os.makedirs(cat_path)

    # Список наших исходных датасетов (имя_префикса, путь_к_папке)
    source_datasets = [
        ("trashnet", TRASHNET_PATH),
        ("garbageV2", GARBAGE_V2_PATH),
        ("realwaste", REALWASTE_PATH)
    ]

    total_images_copied = 0

    # Проходимся по каждому исходному датасету
    for prefix, dataset_path in source_datasets:
        if not os.path.exists(dataset_path):
            print(f"⚠️ ВНИМАНИЕ: Папка {dataset_path} не найдена. Пропускаем.")
            continue
            
        print(f"\n🔄 Обработка датасета: {prefix}...")
        
        # Смотрим все папки внутри исходного датасета
        for original_class in os.listdir(dataset_path):
            source_class_dir = os.path.join(dataset_path, original_class)
            
            if not os.path.isdir(source_class_dir):
                continue
                
            # Ищем, к какой Венской категории относится этот исходный класс
            target_category = None
            for vienna_cat, original_names in VIENNA_CATEGORIES.items():
                if original_class in original_names:
                    target_category = vienna_cat
                    break
            
            # Если класс не найден в наших правилах (например, 'battery') - пропускаем
            if target_category is None:
                print(f"  ⏭️ Пропущен класс: '{original_class}' (не нужен по правилам)")
                continue
                
            # Если класс нужный, копируем картинки
            target_dir = os.path.join(OUTPUT_DATASET_PATH, target_category)
            
            images = [f for f in os.listdir(source_class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            copied_count = 0
            
            for img_name in images:
                src_img_path = os.path.join(source_class_dir, img_name)
                # Добавляем префикс датасета, чтобы имена не совпали (напр: trashnet_paper1.jpg)
                new_img_name = f"{prefix}_{img_name}"
                dst_img_path = os.path.join(target_dir, new_img_name)
                
                shutil.copy2(src_img_path, dst_img_path)
                copied_count += 1
                total_images_copied += 1
                
            print(f"  ✅ {copied_count} фото из '{original_class}' скопировано в -> '{target_category}'")

    print(f"\n🎉 ГОТОВО! Успешно скопировано {total_images_copied} изображений.")
    print("Твой датасет 'Vienna_Waste_Dataset' готов к обучению ИИ!")

# Запускаем скрипт
if __name__ == "__main__":
    merge_datasets()