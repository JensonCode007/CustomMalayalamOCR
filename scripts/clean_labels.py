import re

INPUT_FILE = "data/labels.txt"
OUTPUT_FILE = "data/labels_cleaned.txt"

cleaned_lines = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")

        if len(parts) != 2:
            continue

        filename, text = parts

        # 🔥 Remove English garbage
        text = re.sub(r"[A-Za-z0-9]", "", text)

        # 🔥 Remove weird symbols
        text = re.sub(r"[^\u0D00-\u0D7F\s]", "", text)

        # 🔥 Remove extra spaces
        text = " ".join(text.split())

        # 🔥 FIX: Now only skips empty or 1-character noise
        if len(text) < 2:
            continue

        cleaned_lines.append(f"{filename}\t{text}")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for line in cleaned_lines:
        f.write(line + "\n")

print(f"✅ Cleaned {len(cleaned_lines)} labels and saved to {OUTPUT_FILE}")