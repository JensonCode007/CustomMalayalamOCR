import os
from datasets import Dataset
from PIL import Image

IMAGE_DIR = "data/lines"
LABEL_FILE = "data/labels_cleaned.txt"

data = []

with open(LABEL_FILE, "r", encoding="utf-8") as f:
    for line in f:
        filename, text = line.strip().split("\t")

        img_path = os.path.join(IMAGE_DIR, filename)

        if not os.path.exists(img_path):
            continue

        data.append({
            "image": img_path,
            "text": text
        })

# Convert to HuggingFace Dataset
dataset = Dataset.from_list(data)

# Save
dataset.save_to_disk("data/hf_dataset")

print("✅ Dataset ready at data/hf_dataset")