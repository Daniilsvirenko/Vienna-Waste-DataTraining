import os
import shutil

# --- 1. Path settings ---
# The source folders are expected directly in the project root.
TRASHNET_PATH = "./trashnet"
GARBAGE_V2_PATH = "./garbage_v2"
REALWASTE_PATH = "./realwaste"

# Folder for the final merged dataset.
OUTPUT_DATASET_PATH = "./Vienna_Waste_Dataset"

# --- 2. Merge rules (label mapping) ---
# Key: final folder name (Vienna category).
# Value: source dataset folders that should be merged into that category.
VIENNA_CATEGORIES = {
    "Altpapier": ["paper", "cardboard", "Paper", "Cardboard"],
    "Plastik_Dosen": ["plastic", "metal", "Plastic", "Metal"],
    "Biomuell": ["biological", "Food Organics", "Vegetation"],
    "Restmuell": ["trash", "Miscellaneous Trash"],
    "Glas": ["glass", "Glass"]
    # The Garbage V2 classes 'shoes', 'clothes', and 'battery' are intentionally ignored.
}

# --- 3. Copying function ---
def merge_datasets():
    # Create the base folder for the prepared dataset.
    if not os.path.exists(OUTPUT_DATASET_PATH):
        os.makedirs(OUTPUT_DATASET_PATH)
        print(f"Created main folder: {OUTPUT_DATASET_PATH}")

    # Create subfolders for each Vienna category.
    for category in VIENNA_CATEGORIES.keys():
        cat_path = os.path.join(OUTPUT_DATASET_PATH, category)
        if not os.path.exists(cat_path):
            os.makedirs(cat_path)

    # Source datasets as (filename prefix, folder path).
    source_datasets = [
        ("trashnet", TRASHNET_PATH),
        ("garbageV2", GARBAGE_V2_PATH),
        ("realwaste", REALWASTE_PATH)
    ]

    total_images_copied = 0

    # Process each source dataset.
    for prefix, dataset_path in source_datasets:
        if not os.path.exists(dataset_path):
            print(f"WARNING: Folder {dataset_path} was not found. Skipping.")
            continue

        print(f"\nProcessing dataset: {prefix}...")

        # Inspect every class folder in the source dataset.
        for original_class in os.listdir(dataset_path):
            source_class_dir = os.path.join(dataset_path, original_class)

            if not os.path.isdir(source_class_dir):
                continue

            # Find the Vienna category for this source class.
            target_category = None
            for vienna_cat, original_names in VIENNA_CATEGORIES.items():
                if original_class in original_names:
                    target_category = vienna_cat
                    break

            # Skip classes that are not part of the merge rules.
            if target_category is None:
                print(f"  Skipped class: '{original_class}' (not needed by the rules)")
                continue

            # Copy images for classes that are part of the target dataset.
            target_dir = os.path.join(OUTPUT_DATASET_PATH, target_category)

            images = [f for f in os.listdir(source_class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            copied_count = 0

            for img_name in images:
                src_img_path = os.path.join(source_class_dir, img_name)
                # Add the dataset prefix so filenames do not collide.
                new_img_name = f"{prefix}_{img_name}"
                dst_img_path = os.path.join(target_dir, new_img_name)

                shutil.copy2(src_img_path, dst_img_path)
                copied_count += 1
                total_images_copied += 1

            print(f"  Copied {copied_count} photos from '{original_class}' to -> '{target_category}'")

    print(f"\nDone! Successfully copied {total_images_copied} images.")
    print("Dataset 'Vienna_Waste_Dataset' is ready for AI training!")

# Run the script.
if __name__ == "__main__":
    merge_datasets()
