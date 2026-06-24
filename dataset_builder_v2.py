import os
import shutil
import uuid

# Name of the new main folder.
OUTPUT_DIR = "Vienna_Waste_Dataset_V2"

# The six target classes.
TARGET_CLASSES = [
    "Altpapier",
    "Plastik_Rigid",
    "Plastik_Soft",
    "Glas",
    "Biomuell",
    "Restmuell"
]

# Mapping from source folders to Vienna waste classes.
CLASS_MAPPING = {
    "Altpapier": ["cardboard", "paper", "paper_extra"],

    # Check soft plastic first so the generic "plastic" rule does not catch it.
    "Plastik_Soft": ["soft_plastic"],

    # Then map the remaining rigid plastics and metal.
    "Plastik_Rigid": ["plastic", "metal", "plastic bottle", "aluminium can", "plastic milk bottle"],

    "Glas": ["glass", "glass bottle"],

    "Biomuell": ["biological", "food organics", "vegetation"],

    "Restmuell": ["trash", "miscellaneous trash", "clothes", "shoes", "battery", "textile trash"]
}

# Folders that are scanned for images.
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
    # Normalize names to make folder matching easier.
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
            print(f"WARNING: Folder {source_base} was not found. Skipping.")
            continue

        print(f"Scanning folder: {source_base}...")

        # Recursively scan all subfolders.
        for root, dirs, files in os.walk(source_base):
            folder_name = os.path.basename(root)
            target_class = get_target_class(folder_name)

            if target_class:
                for file in files:
                    # Keep only image files.
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                        src_path = os.path.join(root, file)

                        # Generate a unique filename so datasets do not overwrite each other.
                        ext = os.path.splitext(file)[1]
                        unique_filename = f"{source_base}_{uuid.uuid4().hex[:8]}{ext}"
                        dest_path = os.path.join(OUTPUT_DIR, target_class, unique_filename)

                        try:
                            shutil.copy2(src_path, dest_path)
                            copied_count[target_class] += 1
                        except Exception as e:
                            print(f"Copy error for {src_path}: {e}")

    print("\nDataset V2 build complete!")
    print("-" * 30)
    total = 0
    for cls, count in copied_count.items():
        print(f"{cls}: {count} images")
        total += count
    print("-" * 30)
    print(f"TOTAL COLLECTED: {total} images")

if __name__ == "__main__":
    build_dataset()
