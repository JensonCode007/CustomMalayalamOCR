import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm  # The progress bar library!

# Import the custom classes from your other files
from dataset_loader import MalayalamOCRDataset, build_vocab, ResizeAndPad, ocr_collate_fn
from model import CRNN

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
                if char_idx != 1:  # Ignore <UNK>
                    word += idx_to_char[char_idx]
            prev_char_idx = char_idx
        decoded_words.append(word)
    return decoded_words

# ==========================================
# MAIN EXECUTION BLOCK
# (Required on Windows when using num_workers > 0)
# ==========================================
if __name__ == '__main__':
    # ------------------------------------------
    # HYPERPARAMETERS & SETUP
    # ------------------------------------------
    BATCH_SIZE = 16
    LEARNING_RATE = 0.001
    EPOCHS = 30 # Great starting point for 30k images

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

    # Paths
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')
    
    # Pointing to the new master file and the combined image folder!
    LABELS_FILE = os.path.join(DATA_DIR, "master_labels.txt")
    IMAGE_DIR = os.path.join(DATA_DIR, "all_words") 

    # ------------------------------------------
    # 1. LOAD DATA (WITH AUGMENTATION)
    # ------------------------------------------
    print("\nPreparing Data...")
    vocab = build_vocab(LABELS_FILE)
    NUM_CLASSES = len(vocab) 

    idx_to_char = {v: k for k, v in vocab.items()}

    # Data Augmentation Pipeline
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05), shear=2, fill=255),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
        ResizeAndPad(target_height=32, max_width=256)
    ])

    dataset = MalayalamOCRDataset(LABELS_FILE, IMAGE_DIR, vocab, transform=train_transform)
    
    # Added num_workers=4 for speed. 
    # NOTE: If Windows throws a "FreezeSupport" or "BrokenPipe" error, change this back to 0!
    train_loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=ocr_collate_fn,
        num_workers=4 
    )

    # ------------------------------------------
    # 2. INITIALIZE MODEL, LOSS, AND OPTIMIZER
    # ------------------------------------------
    print("Initializing Model...")
    model = CRNN(img_channel=1, num_class=NUM_CLASSES, hidden_size=256).to(device)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ------------------------------------------
    # 3. THE TRAINING LOOP (Now with tqdm!)
    # ------------------------------------------
    print("\nStarting Training...\n")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        # Wrap the dataloader in tqdm for the interactive progress bar
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]", leave=True)
        
        for batch_idx, (images, labels, target_lengths, texts) in enumerate(loop):
            images = images.to(device)
            labels = labels.to(device)
            
            preds = model(images) 
            
            preds_log_softmax = preds.log_softmax(2)
            preds_log_softmax = preds_log_softmax.permute(1, 0, 2) 
            
            batch_size_curr = images.size(0)
            input_lengths = torch.full(size=(batch_size_curr,), fill_value=63, dtype=torch.long)
            
            loss = criterion(preds_log_softmax, labels, input_lengths, target_lengths)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Update the progress bar with the current real-time loss
            loop.set_postfix(loss=f"{loss.item():.4f}")
            
        avg_loss = total_loss / len(train_loader)
        print(f"\nEnd of Epoch {epoch+1} | Average Loss: {avg_loss:.4f}")
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                sample_preds = decode_predictions(preds, idx_to_char)
                print("-" * 40)
                print(f"Sample Target : {texts[0]}")
                print(f"Sample Predict: {sample_preds[0]}")
                print("-" * 40)

    print("\nTraining Complete!")
    torch.save(model.state_dict(), os.path.join(SCRIPT_DIR, "malayalam_ocr_model.pth"))
    print("Model saved as 'malayalam_ocr_model.pth'")