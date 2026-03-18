# import pytesseract
# import os
# from PIL import Image

# # 🔧 SET THIS PATH (IMPORTANT for Windows)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# INPUT_DIR = "data/lines"
# OUTPUT_FILE = "data/labels.txt"

# lines_data = []

# for file in os.listdir(INPUT_DIR):
#     if file.endswith(".png"):
#         path = os.path.join(INPUT_DIR, file)

#         img = Image.open(path)

#         # 🔥 Malayalam OCR
#         text = pytesseract.image_to_string(
#             img,
#             lang="mal",
#             config="--psm 6"
#         )

#         # Clean text
#         text = text.strip().replace("\n", " ")

#         if len(text) > 0:
#             lines_data.append(f"{file}\t{text}")

# # Save labels
# with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
#     for line in lines_data:
#         f.write(line + "\n")

# print(f"✅ Labels saved to {OUTPUT_FILE}")

import pytesseract
import os
from PIL import Image

# 🔧 SET THIS PATH (IMPORTANT for Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# 🔥 CHANGED: Pointing to the new words folder
INPUT_DIR = "data/words"
OUTPUT_FILE = "data/labels.txt"

lines_data = []

print("⏳ Running Tesseract on word images...")

for file in os.listdir(INPUT_DIR):
    if file.endswith(".png"):
        path = os.path.join(INPUT_DIR, file)

        img = Image.open(path)

        # 🔥 Malayalam OCR
        # psm 7 is often better for single lines/words than psm 6
        text = pytesseract.image_to_string(
            img,
            lang="mal",
            config="--psm 7"
        )

        # Clean text
        text = text.strip().replace("\n", " ")

        if len(text) > 0:
            lines_data.append(f"{file}\t{text}")

# Save labels
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for line in lines_data:
        f.write(line + "\n")

print(f"✅ Labels saved to {OUTPUT_FILE}. Extracted {len(lines_data)} labels.")