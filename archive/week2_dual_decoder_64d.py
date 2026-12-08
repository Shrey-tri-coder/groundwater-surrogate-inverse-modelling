import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 1. MODEL ARCHITECTURE
# ==========================================
class K_H_DualDecoderCNN(nn.Module):
    def __init__(self, latent_dim=64):
        super(K_H_DualDecoderCNN, self).__init__()
        
        # ENCODER: Maps K (32x32 padded) -> Latent Space Z
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), # 16x16
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 8x8
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # 4x4
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, latent_dim)
        )
        
        # DECODER 1: Maps Z -> Reconstructed K (32x32)
        self.decoder_k = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # 8x8
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1), # 16x16
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),  # 32x32
        )
        
        # DECODER 2: Maps Z -> Predicted H (16x16)
        self.decoder_h = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # 8x8
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1), # 16x16
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1) # Keeps it 16x16
        )

    def forward(self, k):
        # Pad K from 31x31 to 32x32 for symmetric conv operations
        k_padded = F.pad(k, (0, 1, 0, 1), mode='replicate') 
        
        z = self.encoder(k_padded)
        
        k_hat_padded = self.decoder_k(z)
        k_hat = k_hat_padded[:, :, :31, :31] # Crop back to 31x31
        
        h_hat = self.decoder_h(z)
        
        return z, k_hat, h_hat

# ==========================================
# 2. INVERSE PROBLEM FUNCTION (Estimate K from H)
# ==========================================
def estimate_k_from_h(model, h_observed, latent_dim=64, num_steps=1000, lr=0.01):
    """
    Optimizes the latent vector Z to find a K field that produces the observed H.
    """
    model.eval()
    for param in model.parameters():
        param.requires_grad = False # Freeze network weights
        
    z_opt = nn.Parameter(torch.randn(1, latent_dim, device=h_observed.device))
    z_optimizer = optim.Adam([z_opt], lr=lr)
    h_criterion = nn.MSELoss()
    
    for step in range(num_steps):
        z_optimizer.zero_grad()
        h_hat_pred = model.decoder_h(z_opt)
        loss = h_criterion(h_hat_pred, h_observed)
        loss.backward()
        z_optimizer.step()
        
    with torch.no_grad():
        k_estimated_padded = model.decoder_k(z_opt)
        k_estimated = k_estimated_padded[:, :, :31, :31]
        
    return k_estimated

# ==========================================
# 3. DATA LOADING AND PREPARATION
# ==========================================
if __name__ == "__main__":
    print("Loading data...")
    # Load the Monte Carlo generated data
    k_data = np.load("Problem1-k_fields_HR_.npy")
    h_data = np.load("Problem1-heads_HR_.npy")

    # It's highly recommended to use log(K) for Neural Networks if K varies by orders of magnitude
    # Uncomment the next line if your K data is not already in log scale:
    # k_data = np.log10(k_data) 

    k_tensor = torch.tensor(k_data, dtype=torch.float32).unsqueeze(1)
    h_tensor = torch.tensor(h_data, dtype=torch.float32).unsqueeze(1)

    # Downsample H to 16x16 if it was saved as 31x31
    if h_tensor.shape[-1] != 16:
        h_tensor = F.interpolate(h_tensor, size=(16, 16), mode='bilinear', align_corners=False)

    batch_size = 32
    dataset = TensorDataset(k_tensor, h_tensor)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ==========================================
    # 4. TRAINING LOOP
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = K_H_DualDecoderCNN(latent_dim=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    num_epochs = 100
    alpha = 1.0  # Weight for K autoencoder reconstruction
    beta = 5.0   # Weight for H forward prediction

    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for k_batch, h_batch in train_loader:
            k_batch, h_batch = k_batch.to(device), h_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            z, k_hat, h_hat = model(k_batch)
            
            # Calculate losses
            loss_k = criterion(k_hat, k_batch)
            loss_h = criterion(h_hat, h_batch)
            
            # Combined multi-task objective
            total_loss = alpha * loss_k + beta * loss_h
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        avg_loss = running_loss / len(train_loader)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:03d}/{num_epochs}], Loss: {avg_loss:.6f}")

    print("Training Complete!")
    
    # Optional: Save the trained weights
    torch.save(model.state_dict(), "dual_decoder_cnn.pth")
    print("Model saved to 'dual_decoder_cnn.pth'")