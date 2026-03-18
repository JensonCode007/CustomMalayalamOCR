import os
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

# =========================
# CONFIG
# =========================
DATA_DIR = "data/words"
LABEL_FILE = "data/labels_batch1.txt"
MODEL_NAME = "microsoft/trocr-base-handwritten"
OUTPUT_DIR = "models/trocr_finetuned"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# DATASET CLASS
# =========================
class OCRDataset(Dataset):
    def __init__(self, root_dir, label_file, processor):
        self.root_dir = root_dir
        self.processor = processor
        self.samples = []

        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                img_name, text = parts
                self.samples.append((img_name, text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, text = self.samples[idx]
        img_path = os.path.join(self.root_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze()

        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=128,
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze()

        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }

# =========================
# MAIN FUNCTION
# =========================
def main():
    print("🚀 Script started")

    # Load processor + model
    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

    # 🔥 CRITICAL FIX (TOKEN CONFIG)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id

    model.to(DEVICE)

    # Load dataset
    dataset = OCRDataset(DATA_DIR, LABEL_FILE, processor)
    print("📊 Dataset size:", len(dataset))

    if len(dataset) == 0:
        print("❌ Dataset is empty. Check labels.txt")
        return

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        learning_rate=5e-5,
        num_train_epochs=10,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,  # ✅ Windows fix
        report_to="none"
    )

    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    print("🔥 Starting training...")
    trainer.train()

    # Save model
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print("✅ Training complete. Model saved at:", OUTPUT_DIR)


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()