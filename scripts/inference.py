import os
import torch
from PIL import Image

# Import the custom classes from your other files
from dataset_loader import build_vocab, ResizeAndPad
from model import CRNN

# ==========================================
# CONFIGURATION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')

# 1. UPDATE THIS to point to the new master dictionary!
LABELS_FILE = os.path.join(DATA_DIR, "master_labels.txt")
MODEL_WEIGHTS = os.path.join(SCRIPT_DIR, "malayalam_ocr_model_finetuned.pth")

# 2. UPDATE THIS to the image that failed earlier!
TARGET_IMAGE_NAME = "test_image.png" 

# Make sure it looks in the "all_words" folder now
TEST_IMAGE_PATH = os.path.join(DATA_DIR, "all_words", TARGET_IMAGE_NAME)



# ==========================================
# HELPER FUNCTION: DECODE PREDICTIONS
# ==========================================
def decode_predictions(preds, idx_to_char):
    """Translates the model's numerical output back into Malayalam text."""
    _, max_indices = torch.max(preds, dim=2) 
    
    decoded_words = []
    for sequence in max_indices:
        word = ""
        prev_char_idx = -1
        for char_idx in sequence:
            char_idx = char_idx.item()
            # CTC decoding rule: ignore blanks (0) and consecutive duplicate characters
            if char_idx != 0 and char_idx != prev_char_idx:
                if char_idx != 1: # Ignore <UNK>
                    word += idx_to_char[char_idx]
            prev_char_idx = char_idx
        decoded_words.append(word)
    return decoded_words

# ==========================================
# THE MAIN INFERENCE PIPELINE
# ==========================================
def predict_image(image_path):
    print(f"Loading image: {image_path}")
    
    # 1. Load Vocabulary
    vocab = build_vocab(LABELS_FILE)
    idx_to_char = {v: k for k, v in vocab.items()}
    NUM_CLASSES = len(vocab)
    
    # 2. Setup Device and Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Loading trained model weights...")
    model = CRNN(img_channel=1, num_class=NUM_CLASSES, hidden_size=256).to(device)
    
    try:
        model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    except FileNotFoundError:
        print(f"\n❌ ERROR: Could not find '{MODEL_WEIGHTS}'. Did the training script finish saving it?")
        return
        
    # IMPORTANT: Set model to evaluation mode (disables dropout, batchnorm updates, etc.)
    model.eval() 
    
    # 3. Load and Preprocess the Image
    transform = ResizeAndPad(target_height=32, max_width=256)
    
    try:
        image = Image.open(image_path).convert('L')
    except FileNotFoundError:
        print(f"\n❌ ERROR: Image not found at '{image_path}'. Please check the filename.")
        return

    # Apply transform and add a batch dimension so the shape becomes [1, 1, 32, 256]
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # 4. Run the AI!
    print("Running inference...")
    with torch.no_grad(): # Disable gradient calculation for speed
        preds = model(image_tensor)
        
    # 5. Decode the output
    prediction = decode_predictions(preds, idx_to_char)[0]
    
    print("\n" + "★" * 50)
    print(f" File: {TARGET_IMAGE_NAME}")
    print(f" Predicted Text: {prediction}")
    print("★" * 50 + "\n")

if __name__ == "__main__":
    predict_image(TEST_IMAGE_PATH)