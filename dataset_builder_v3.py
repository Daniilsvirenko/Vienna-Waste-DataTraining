import os
import shutil
import uuid
import random

# Имя новой главной папки
OUTPUT_DIR = "Vienna_Waste_Dataset_V3"

# Лимит картинок на один класс (Балансировка данных!)
MAX_IMAGES_PER_CLASS = 3000

# Наши 8 ВИЗУАЛЬНЫХ классов (разделяем по внешнему виду!)
TARGET_CLASSES = [
    "Altpapier",       # Плоская бумага/картон
    "Papier_Rollen",   # Цилиндрическая бумага (втулки)
    "Plastik_Rigid",   # Прозрачные/жесткие пластиковые бутылки
    "Plastik_Soft",    # Мягкие пакеты/обертки
    "Metall",          # Алюминиевые банки, фольга, жестянки
    "Glas",            # Стеклянные бутылки
    "Biomuell",        # Органика
    "Restmuell"        # Остаточный мусор
]

# Карта распределения 
CLASS_MAPPING = {
    "Papier_Rollen": ["paper_extra"],
    "Altpapier": ["cardboard", "paper"],
    
    "Plastik_Soft": ["soft_plastic", "soft_plastic_cleaned"],
    
    # ИЗОЛИРУЕМ МЕТАЛЛ!
    "Metall": ["metal", "aluminium can"],
    
    # Теперь тут только чистый жесткий пластик
    "Plastik_Rigid": ["plastic", "plastic bottle", "plastic milk bottle"], 
    
    "Glas": ["glass", "glass bottle"],
    "Biomuell": ["biological", "food organics", "vegetation"],
    "Restmuell": ["trash", "miscellaneous trash", "clothes", "shoes", "battery", "textile trash"]
}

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
    
    collected_files = {cls: [] for cls in TARGET_CLASSES}
    
    # 1. СБОР ФАЙЛОВ
    for source_base in SOURCE_DIRS:
        if not os.path.exists(source_base):
            print(f"⚠️ Папка {source_base} не найдена. Пропускаем.")
            continue
            
        print(f"🔍 Сканирую папку: {source_base}...")
        for root, dirs, files in os.walk(source_base):
            folder_name = os.path.basename(root)
            target_class = get_target_class(folder_name)
            
            if target_class:
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                        src_path = os.path.join(root, file)
                        collected_files[target_class].append((src_path, source_base))

    print("\n⚖️ БАЛАНСИРОВКА И КОПИРОВАНИЕ...")
    total_copied = 0
    
    # 2. ПЕРЕМЕШИВАНИЕ И КОПИРОВАНИЕ
    for cls in TARGET_CLASSES:
        files_for_class = collected_files[cls]
        
        random.shuffle(files_for_class)
        
        if len(files_for_class) > MAX_IMAGES_PER_CLASS:
            files_for_class = files_for_class[:MAX_IMAGES_PER_CLASS]
            
        cls_dir = os.path.join(OUTPUT_DIR, cls)
        copied_for_this_class = 0
        
        for src_path, source_base in files_for_class:
            file_name = os.path.basename(src_path)
            ext = os.path.splitext(file_name)[1]
            unique_filename = f"{source_base}_{uuid.uuid4().hex[:8]}{ext}"
            dest_path = os.path.join(cls_dir, unique_filename)
            
            try:
                shutil.copy2(src_path, dest_path)
                copied_for_this_class += 1
            except Exception as e:
                pass
                
        print(f"📁 {cls}: {copied_for_this_class} изображений (было найдено {len(collected_files[cls])})")
        total_copied += copied_for_this_class

    print("-" * 40)
    print(f"✅ Сборка V3 завершена! ИТОГО: {total_copied} сбалансированных картинок")

if __name__ == "__main__":
    build_dataset()