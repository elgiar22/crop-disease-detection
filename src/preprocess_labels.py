import os
import glob
from tqdm import tqdm

# Mapping from original Roboflow IDs to the user's new 9-class system
# Based on the Roboflow dataset: fyp-advun/crop-disease-2rilx/1
MAPPING = {
    0: 0,   # Chili Anthracnose fruit -> Chili___Anthracnose_fruit
    15: 1,  # Tomato Antrhacnose fruit -> Tomato___Antrhacnose_fruit
    16: 2,  # Tomato Bacterial spot leaf -> Tomato___Bacterial_spot_leaf
    17: 3,  # Tomato Early blight leaf -> Tomato___Early_blight_leaf
    18: 4,  # Tomato Healthy fruit -> Tomato___Healthy_fruit
    19: 5,  # Tomato Healthy leaf -> Tomato___Healthy_leaf
    20: 6,  # Tomato Late blight leaf -> Tomato___Late_blight_leaf
    21: 7,  # Tomato Leaf mold -> Tomato___Leaf_mold
    22: 8,  # Tomato yellow leaf curl virus -> Tomato___Tomato_yellow_leaf_curl_virus
}

def preprocess_labels(dataset_dir):
    print(f"Filtering and mapping labels in {dataset_dir}...")
    
    label_files = glob.glob(os.path.join(dataset_dir, "**", "labels", "*.txt"), recursive=True)
    
    modified_count = 0
    removed_instances = 0
    
    for label_path in tqdm(label_files, desc="Processing"):
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        new_lines = []
        changed = False
        
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            cls_id = int(parts[0])
            if cls_id in MAPPING:
                new_cls_id = MAPPING[cls_id]
                new_line = f"{new_cls_id} {' '.join(parts[1:])}\n"
                new_lines.append(new_line)
                if new_cls_id != cls_id:
                    changed = True
            else:
                # This class is not in the target 9-class set (e.g. Eggplant, Potato)
                changed = True
                removed_instances += 1
        
        if changed:
            with open(label_path, 'w') as f:
                f.writelines(new_lines)
            modified_count += 1
            
    print(f"Done! Modified {modified_count} label files.")
    print(f"Removed {removed_instances} instances of excluded classes (Potato/Eggplant/etc.).")

if __name__ == "__main__":
    dataset_path = "D:/PR/crop-disease-project/dataset"
    preprocess_labels(dataset_path)
    
    # Also delete the cache files so YOLO regenerates them
    cache_files = glob.glob(os.path.join(dataset_path, "**", "*.cache"), recursive=True)
    for cache in cache_files:
        print(f"Removing cache: {cache}")
        os.remove(cache)
