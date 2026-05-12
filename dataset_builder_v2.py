import os
import shutil
import uuid

# Имя новой главной папки
OUTPUT_DIR = "Vienna_Waste_Dataset_V2"

# Наши 6 новых классов
TARGET_CLASSES = [
    "Altpapier", 
    "Plastik_Rigid", 
    "Plastik_Soft", 
    "Glas", 
    "Biomuell", 
    "Restmuell"
]

# Карта распределения: какие исходные папки идут в какие классы Вены
CLASS_MAPPING = {
    "Altpapier": ["cardboard", "paper", "paper_extra"],
    
    # СНАЧАЛА проверяем мягкий пластик (чтобы слово plastic не перехватило его)
    "Plastik_Soft": ["soft_plastic"],
    
    # И только ПОТОМ проверяем все остальные жесткие пластики и металл
    "Plastik_Rigid": ["plastic", "metal", "plastic bottle", "aluminium can", "plastic milk bottle"], 
    
    "Glas": ["glass", "glass bottle"],
    
    "Biomuell": ["biological", "food organics", "vegetation"],
    
    "Restmuell": ["trash", "miscellaneous trash", "clothes", "shoes", "battery", "textile trash"]
}

# Список папок, в которых мы будем искать картинки
SOURCE_DIRS = [
    "custom_data",
    "garbage_v2",
    "realwaste",
    "trashnet",
    "drinking_waste"
]

def create_structure():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    for cls in TARGET_CLASSES:
        cls_dir = os.path.join(OUTPUT_DIR, cls)
        if not os.path.exists(cls_dir):
            os.makedirs(cls_dir)

def normalize_name(name):
    # Приводим к нижнему регистру и заменяем пробелы на подчеркивания для удобства сравнения
    return name.lower().replace(" ", "_").replace("-", "_")

def get_target_class(folder_name):
    norm_folder = normalize_name(folder_name)
    for target_class, keywords in CLASS_MAPPING.items():
        for keyword in keywords:
            if normalize_name(keyword) in norm_folder:
                return target_class
    return None

def build_dataset():
    create_structure()
    copied_count = {cls: 0 for cls in TARGET_CLASSES}
    
    for source_base in SOURCE_DIRS:
        if not os.path.exists(source_base):
            print(f"⚠️ Папка {source_base} не найдена. Пропускаем.")
            continue
            
        print(f"🔍 Сканирую папку: {source_base}...")
        
        # Рекурсивно обходим все подпапки
        for root, dirs, files in os.walk(source_base):
            folder_name = os.path.basename(root)
            target_class = get_target_class(folder_name)
            
            if target_class:
                for file in files:
                    # Берем только картинки
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                        src_path = os.path.join(root, file)
                        
                        # Генерируем уникальное имя, чтобы файлы из разных датасетов не перезаписали друг друга
                        ext = os.path.splitext(file)[1]
                        unique_filename = f"{source_base}_{uuid.uuid4().hex[:8]}{ext}"
                        dest_path = os.path.join(OUTPUT_DIR, target_class, unique_filename)
                        
                        try:
                            shutil.copy2(src_path, dest_path)
                            copied_count[target_class] += 1
                        except Exception as e:
                            print(f"Ошибка копирования {src_path}: {e}")

    print("\n✅ Сборка датасета V2 завершена!")
    print("-" * 30)
    total = 0
    for cls, count in copied_count.items():
        print(f"📁 {cls}: {count} изображений")
        total += count
    print("-" * 30)
    print(f"ИТОГО СОБРАНО: {total} картинок")

if __name__ == "__main__":
    build_dataset()