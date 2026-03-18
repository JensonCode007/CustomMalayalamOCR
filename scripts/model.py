import torch
import torch.nn as nn

class CRNN(nn.Module):
    def __init__(self, img_channel=1, num_class=60, hidden_size=256):
        """
        img_channel: 1 for grayscale images
        num_class: Size of your vocabulary + 1 (for the <BLANK> token)
        hidden_size: Number of features in the LSTM layers
        """
        super(CRNN, self).__init__()

        # ---------------------------------------------------------
        # 1. CNN FEATURE EXTRACTOR
        # Input shape: [Batch, 1, Height=32, Width=256]
        # ---------------------------------------------------------
        self.cnn = nn.Sequential(
            # Layer 1
            nn.Conv2d(img_channel, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            # Output: [Batch, 64, 16, 128]

            # Layer 2
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            # Output: [Batch, 128, 8, 64]

            # Layer 3
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            
            # Layer 4 - Note the pooling! We crush the height (2) but keep the width (1)
            # This is crucial for keeping the horizontal sequence of text intact.
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)), 
            # Output: [Batch, 256, 4, 64]

            # Layer 5
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            
            # Layer 6
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)), 
            # Output: [Batch, 512, 2, 64]

            # Layer 7 (Final compression)
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(True)
            # Output: [Batch, 512, 1, 63]
        )

        # ---------------------------------------------------------
        # 2. RNN SEQUENCE MODELER (Bidirectional LSTM)
        # ---------------------------------------------------------
        self.rnn = nn.Sequential(
            nn.LSTM(input_size=512, hidden_size=hidden_size, bidirectional=True, batch_first=True),
        )
        # Add a second LSTM layer (PyTorch requires them to be separated if we want to extract output cleanly in a sequential block, or we just define it directly)
        self.rnn_layer2 = nn.LSTM(input_size=hidden_size * 2, hidden_size=hidden_size, bidirectional=True, batch_first=True)

        # ---------------------------------------------------------
        # 3. CLASSIFIER (Produces final character probabilities)
        # ---------------------------------------------------------
        # hidden_size * 2 because it's a Bidirectional LSTM (forward + backward context)
        self.fc = nn.Linear(hidden_size * 2, num_class)

    def forward(self, x):
        # 1. Pass image through CNN
        conv = self.cnn(x)
        
        # Current shape: [Batch, Channels=512, Height=1, Width=63]
        # We need to drop the Height dimension since it's 1
        b, c, h, w = conv.size()
        conv = conv.squeeze(2) # Shape becomes: [Batch, Channels=512, Width=63]
        
        # PyTorch RNNs expect the sequence (Width) to be the middle dimension: [Batch, Sequence, Features]
        conv = conv.permute(0, 2, 1) # Shape becomes: [Batch, Width=63, Channels=512]
        
        # 2. Pass features through RNN
        rnn_out, _ = self.rnn(conv)
        rnn_out, _ = self.rnn_layer2(rnn_out)
        
        # 3. Pass through Fully Connected Layer
        output = self.fc(rnn_out) 
        
        # Final shape: [Batch, Sequence=63, Num_Classes]
        return output

# ==========================================
# TEST THE MODEL ARCHITECTURE
# ==========================================
if __name__ == "__main__":
    # Create a dummy tensor that matches the shape of your dataloader output
    dummy_input = torch.randn(16, 1, 32, 256) 
    
    # Instantiate the model
    # Note: num_class is 60 (59 unique characters + 1 BLANK token)
    model = CRNN(img_channel=1, num_class=60, hidden_size=256)
    
    # Run the dummy data through the model
    dummy_output = model(dummy_input)
    
    print("--- MODEL SUCCESS ---")
    print(f"Input Shape:  {dummy_input.shape}")
    print(f"Output Shape: {dummy_output.shape}")
    print("Meaning: For 16 images, we generated 63 time-steps. At each time-step, we have 60 probabilities for our characters.")