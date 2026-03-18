import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

from dataset_loader import MalayalamOCRDataset, build_vocab, ResizeAndPad, ocr_collate_fn
from model import CRNN

def decode_predictions(preds, idx_to_char):
    _, max_indices = torch.max(preds, dim=2) 
    decoded_words = []
    for sequence in max_indices:
        word = ""
        prev_char_idx = -1
        for char_idx in sequence:
            char_idx = char_idx.item()
            if char_idx != 0 and char_idx != prev_char_idx:
                if char_idx != 1: 
                    word += idx_to_char[char_idx]
            prev_char_idx = char_idx
        decoded_words.append(word)
    return decoded_words

if __name__ == '__main__':
    # ==========================================
    # HYPERPARAMETERS (Tailored for Fine-Tuning)
    # ==========================================
    BATCH_SIZE = 8 # Smaller batch size helps it focus on individual manuscript quirks
    LEARNING_RATE = 0.0001 # 10x smaller! We only want to TWEAK the weights, not reset them
    EPOCHS = 50 

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Fine-Tuning on device: {device}")

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')
    
    # CRITICAL: We MUST use the master file for the vocabulary so the model structure matches!
    MASTER_LABELS = os.path.join(DATA_DIR, "master_labels.txt")
    
    # But we ONLY train on your 112 custom manuscript images!
    CUSTOM_LABELS = os.path.join(DATA_DIR, "labels_batch2_auto.txt")
    IMAGE_DIR = os.path.join(DATA_DIR, "all_words") 
    MODEL_WEIGHTS = os.path.join(SCRIPT_DIR, "malayalam_ocr_model.pth")
    FINETUNED_WEIGHTS = os.path.join(SCRIPT_DIR, "malayalam_ocr_model_finetuned.pth")

    print("\nPreparing Data...")
    vocab = build_vocab(MASTER_LABELS) # Load the giant brain
    NUM_CLASSES = len(vocab) 
    idx_to_char = {v: k for k, v in vocab.items()}

    # Slightly lighter augmentation since we want it to learn this exact manuscript
    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=1, translate=(0.01, 0.01), scale=(0.98, 1.02), fill=255),
        ResizeAndPad(target_height=32, max_width=256)
    ])

    # Load dataset using ONLY the 112 labels
    dataset = MalayalamOCRDataset(CUSTOM_LABELS, IMAGE_DIR, vocab, transform=train_transform)
    
    train_loader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=ocr_collate_fn,
        num_workers=4 
    )

    print("Loading Pre-Trained Model...")
    model = CRNN(img_channel=1, num_class=NUM_CLASSES, hidden_size=256).to(device)
    
    # Load the weights from your incredible 30k training run!
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\nStarting Fine-Tuning on {len(dataset)} images...\n")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]", leave=True)
        
        for batch_idx, (images, labels, target_lengths, texts) in enumerate(loop):
            images = images.to(device)
            labels = labels.to(device)
            
            preds = model(images) 
            preds_log_softmax = preds.log_softmax(2).permute(1, 0, 2) 
            
            batch_size_curr = images.size(0)
            input_lengths = torch.full(size=(batch_size_curr,), fill_value=63, dtype=torch.long)
            
            loss = criterion(preds_log_softmax, labels, input_lengths, target_lengths)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")
            
        avg_loss = total_loss / len(train_loader)
        
        # Only print the sample every 10 epochs to keep the terminal clean
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"\nEnd of Epoch {epoch+1} | Average Loss: {avg_loss:.4f}")
            model.eval()
            with torch.no_grad():
                sample_preds = decode_predictions(preds, idx_to_char)
                print("-" * 40)
                print(f"Sample Target : {texts[0]}")
                print(f"Sample Predict: {sample_preds[0]}")
                print("-" * 40)

    print("\nFine-Tuning Complete!")
    torch.save(model.state_dict(), FINETUNED_WEIGHTS)
    print(f"Saved specialized model as '{FINETUNED_WEIGHTS}'")