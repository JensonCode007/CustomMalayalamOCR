import os
import shutil

# ==========================================
# FILE PATHS
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')

# The file containing the names of the images you want to move
LABELS_FILE = os.path.join(DATA_DIR, "labels_batch2_auto.txt")

# The folder where your 112 images currently live
SOURCE_DIR = os.path.join(DATA_DIR, "words") 

# The folder where all 30,000 Kaggle images live (where you want them to go)
DEST_DIR = os.path.join(DATA_DIR, "all_words") 

# ==========================================
# THE COPY LOGIC
# ==========================================
# Make sure the destination folder actually exists just in case
os.makedirs(DEST_DIR, exist_ok=True)

copied_count = 0
missing_count = 0

print(f"Reading filenames from: {LABELS_FILE}")
print("Copying images...")

try:
    with open(LABELS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            # Split the line by the tab to separate the image name from the text
            parts = line.strip().split('\t')
            if len(parts) >= 1:
                img_name = parts[0].strip()
                
                # Create the full file paths
                src_path = os.path.join(SOURCE_DIR, img_name)
                dest_path = os.path.join(DEST_DIR, img_name)
                
                # If the image exists in the original folder, copy it over!
                if os.path.exists(src_path):
                    # copy2 preserves the original metadata (like creation date)
                    shutil.copy2(src_path, dest_path)
                    copied_count += 1
                else:
                    print(f"  -> Warning: '{img_name}' not found in {SOURCE_DIR}.")
                    missing_count += 1

except FileNotFoundError:
    print(f"❌ ERROR: Could not find '{LABELS_FILE}'.")

print("\n" + "="*40)
print("COPY OPERATION COMPLETE")
print(f"Successfully copied: {copied_count} images")
print(f"Missing images:      {missing_count}")
print("="*40)