import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

MODEL_PATH = "models/trocr_finetuned"
IMAGE_PATH = "data\lines\page_0009_line_0.png"  # put any test image here

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
processor = TrOCRProcessor.from_pretrained(MODEL_PATH)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH).to(device)

# Load image
image = Image.open(IMAGE_PATH).convert("RGB")

# Preprocess
pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

# Generate text
generated_ids = model.generate(
    pixel_values,
    max_new_tokens=100,
    num_beams=4,
    early_stopping=True,
    )

# Decode
text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("📝 Prediction:", text)