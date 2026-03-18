import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from PIL import Image
import torchvision.transforms as transforms

# ==========================================
# STEP 1: THE VOCABULARY BUILDER
# ==========================================
def build_vocab(labels_file):
    """Scans the labels file and maps every unique Malayalam character to a number."""
    unique_chars = set()
    
    with open(labels_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                text = parts[1].strip()
                for char in text:
                    unique_chars.add(char)
                    
    # Sort for consistency across different runs
    sorted_chars = sorted(list(unique_chars))
    
    # CTC Loss in PyTorch requires index 0 to be a <BLANK> token
    char_to_idx = {'<BLANK>': 0, '<UNK>': 1}
    
    # Assign a unique integer to every Malayalam character starting from 2
    for idx, char in enumerate(sorted_chars, start=2):
        char_to_idx[char] = idx
        
    return char_to_idx

# ==========================================
# STEP 2: CUSTOM IMAGE TRANSFORM (PADDING)
# ==========================================
class ResizeAndPad(object):
    """
    Resizes the image to a fixed height while maintaining aspect ratio,
    then pads the right side with white space to reach a fixed max width.
    """
    def __init__(self, target_height=32, max_width=256):
        self.target_height = target_height
        self.max_width = max_width

    def __call__(self, img):
        w, h = img.size
        
        # 1. Calculate the new width to maintain the original aspect ratio
        aspect_ratio = w / h
        new_w = int(self.target_height * aspect_ratio)
        
        # 2. Cap the width so it doesn't exceed our tensor limits
        new_w = min(new_w, self.max_width)
        
        # 3. Resize the image smoothly
        try:
            resample_filter = Image.Resampling.BILINEAR
        except AttributeError:
            resample_filter = Image.BILINEAR
            
        img = img.resize((new_w, self.target_height), resample_filter)
        
        # 4. Create a blank white canvas of the final target size (255 = white)
        padded_img = Image.new('L', (self.max_width, self.target_height), color=255)
        
        # 5. Paste the resized image onto the blank canvas (aligned to the left)
        padded_img.paste(img, (0, 0))
        
        # 6. Convert to a PyTorch Tensor
        return transforms.ToTensor()(padded_img)

# ==========================================
# STEP 3: THE PYTORCH DATASET CLASS
# ==========================================
class MalayalamOCRDataset(Dataset):
    def __init__(self, labels_file, img_dir, char_to_idx, transform=None):
        self.img_dir = img_dir
        self.char_to_idx = char_to_idx
        self.transform = transform
        self.data = []

        with open(labels_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t') 
                if len(parts) >= 2:
                    img_name = parts[0].strip()
                    text = parts[1].strip()
                    self.data.append((img_name, text))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, text = self.data[idx]
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert('L')

        if self.transform:
            image = self.transform(image)

        # Map text to numbers using our vocab dictionary
        label = [self.char_to_idx.get(char, 1) for char in text]
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image, label_tensor, text

# ==========================================
# STEP 4: THE BATCH COLLATOR
# ==========================================
def ocr_collate_fn(batch):
    """
    Takes a list of individual items from the Dataset and groups them into a batch.
    Pads the variable-length text labels so they can be stacked into a single tensor.
    """
    images, labels, texts = zip(*batch)
    
    # Stack images into a single batch tensor: Shape [batch_size, 1, 32, 256]
    images = torch.stack(images, 0)
    
    # Record the actual length of each label BEFORE padding (Required for CTC Loss)
    target_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
    
    # Pad the labels to match the longest label in this batch (0 = <BLANK>)
    labels_padded = pad_sequence(labels, batch_first=True, padding_value=0)
    
    return images, labels_padded, target_lengths, texts

# ==========================================
# STEP 5: RUN AND TEST THE CODE
# ==========================================
if __name__ == "__main__":
    import os
    
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')
    LABELS_FILE = os.path.join(DATA_DIR, "labels_batch2_auto.txt")
    IMAGE_DIR = os.path.join(DATA_DIR, "words") 
    
    print("Building vocabulary...")
    my_vocab = build_vocab(LABELS_FILE)
    print(f"Total unique characters found: {len(my_vocab)}")
    
    my_transform = ResizeAndPad(target_height=32, max_width=256)
    
    print("\nLoading Dataset...")
    dataset = MalayalamOCRDataset(
        labels_file=LABELS_FILE, 
        img_dir=IMAGE_DIR, 
        char_to_idx=my_vocab, 
        transform=my_transform
    )
    print(f"Total images loaded: {len(dataset)}")
    
    # --- NEW: TEST THE DATALOADER ---
    print("\nCreating DataLoader...")
    train_loader = DataLoader(
        dataset, 
        batch_size=16, 
        shuffle=True,  
        collate_fn=ocr_collate_fn
    )

    # Pull one batch to verify
    for batch_images, batch_labels, target_lengths, batch_texts in train_loader:
        print("\n--- BATCH SUCCESS ---")
        print(f"Batch Image Tensor Shape: {batch_images.shape}")
        print(f"Padded Labels Shape: {batch_labels.shape}")
        print(f"Target Lengths: {target_lengths}")
        break