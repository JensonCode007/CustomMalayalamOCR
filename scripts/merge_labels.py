import os
import csv

# ==========================================
# FILE PATHS
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')

# 1. Your original custom labels
CUSTOM_LABELS = os.path.join(DATA_DIR, "labels_batch2_auto.txt")

# 2. The Kaggle CSV file (Make sure it is named labels.csv and is in the data folder!)
KAGGLE_CSV = os.path.join(DATA_DIR, "labels_kaggle.csv") 

# 3. The new master file we are going to create
MASTER_LABELS = os.path.join(DATA_DIR, "master_labels.txt")

# ==========================================
# THE MERGE LOGIC
# ==========================================
print("Starting label merge...")

total_custom = 0
total_kaggle = 0

with open(MASTER_LABELS, 'w', encoding='utf-8') as master_file:
    
    # --- PART 1: Copy your custom manuscript labels ---
    print(f"Reading custom labels from {CUSTOM_LABELS}...")
    try:
        with open(CUSTOM_LABELS, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip(): # Skip empty lines
                    master_file.write(line)
                    total_custom += 1
    except FileNotFoundError:
        print(f"Warning: Could not find {CUSTOM_LABELS}.")

    # --- PART 2: Read and format the Kaggle CSV labels ---
    print(f"Reading Kaggle labels from {KAGGLE_CSV}...")
    try:
        # csv.reader naturally handles commas inside the text column
        with open(KAGGLE_CSV, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            headers = next(reader) # Skip the 'filename' and 'text' header row
            
            for row in reader:
                if len(row) >= 2:
                    img_name = row[0].strip()
                    word = row[1].strip()
                    
                    # Ensure the image name ends with .png
                    if not (img_name.endswith('.png') or img_name.endswith('.jpg')):
                        img_name += '.png' 
                        
                    # Write to the master file using the strict [TAB] separator (\t)
                    master_file.write(f"{img_name}\t{word}\n")
                    total_kaggle += 1
    except FileNotFoundError:
        print(f"Error: Could not find {KAGGLE_CSV}. Did you put it in the data folder and name it labels.csv?")

print("\n" + "="*40)
print("MERGE COMPLETE!")
print(f"Custom Images added: {total_custom}")
print(f"Kaggle Images added: {total_kaggle}")
print(f"Total dataset size:  {total_custom + total_kaggle}")
print(f"Saved to: {MASTER_LABELS}")
print("="*40)