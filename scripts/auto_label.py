import os
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# =========================
# CONFIG
# =========================
WORDS_DIR = "data/words"
FINISHED_LABELS = "data/labels_batch1.txt"    # The file you already corrected
OUTPUT_FILE = "data/labels_batch2_auto.txt"   # Where the new AI predictions will go
MODEL_PATH = "models/trocr_finetuned"         # Your newly trained model
BATCH_SIZE = 200                              # How many new words to predict

device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print("🔍 Finding unannotated images...")
    
    # 1. Figure out which images we already processed
    finished_images = set()
    if os.path.exists(FINISHED_LABELS):
        with open(FINISHED_LABELS, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 1:
                    finished_images.add(parts[0])

    # 2. Get the next batch of completely new images
    all_images = [f for f in os.listdir(WORDS_DIR) if f.endswith(".png")]
    new_images = [f for f in all_images if f not in finished_images][:BATCH_SIZE]

    if not new_images:
        print("✅ No new images found. You have labeled everything!")
        return

    print(f"🚀 Auto-labeling the next {len(new_images)} images...")

    # 3. Load YOUR custom trained model
    processor = TrOCRProcessor.from_pretrained(MODEL_PATH)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH).to(device)

    # 4. Predict
    results = []
    for i, img_name in enumerate(new_images):
        img_path = os.path.join(WORDS_DIR, img_name)
        image = Image.open(img_path).convert("RGB")
        
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        results.append(f"{img_name}\t{text}")

        if (i + 1) % 10 == 0 or (i + 1) == len(new_images):
            print(f"✅ Predicted {i + 1}/{len(new_images)}...")

    # 5. Save the predictions
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for line in results:
            f.write(line + "\n")

    print(f"🎉 Auto-labeled batch saved to {OUTPUT_FILE}!")
    print("👉 NEXT STEP: Open that file, manually fix the mistakes, and add it to your training set!")

if __name__ == "__main__":
    main()