import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Configuration
num_epochs = 1000
target_mse = 1e-5  # Target MSE threshold recommended by Prof. Anshuman
lr = 1e-3
alpha = 1.0  # Loss weight for K reconstruction
beta = 5.0   # Loss weight for H forward prediction

optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.MSELoss()

# Learning rate scheduler: reduces LR if validation loss plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50, verbose=True)

train_losses, val_losses = [], []
best_val_loss = float('inf')

print(f"Starting training for up to {num_epochs} epochs (Target MSE: {target_mse})...")

for epoch in range(num_epochs):
    # --- TRAINING ---
    model.train()
    running_train_loss = 0.0
    for k_batch, h_batch in train_loader:
        k_batch, h_batch = k_batch.to(device), h_batch.to(device)
        
        optimizer.zero_grad()
        z, k_hat, h_hat = model(k_batch)
        
        loss_k = criterion(k_hat, k_batch)
        loss_h = criterion(h_hat, h_batch)
        total_loss = alpha * loss_k + beta * loss_h
        
        total_loss.backward()
        optimizer.step()
        running_train_loss += total_loss.item()
        
    avg_train_loss = running_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # --- VALIDATION ---
    model.eval()
    running_val_loss = 0.0
    val_h_mse = 0.0
    with torch.no_grad():
        for k_val, h_val in val_loader:
            k_val, h_val = k_val.to(device), h_val.to(device)
            z_val, k_val_hat, h_val_hat = model(k_val)
            
            loss_k_val = criterion(k_val_hat, k_val)
            loss_h_val = criterion(h_val_hat, h_val)
            
            running_val_loss += (alpha * loss_k_val + beta * loss_h_val).item()
            val_h_mse += loss_h_val.item()
            
    avg_val_loss = running_val_loss / len(val_loader)
    avg_h_mse = val_h_mse / len(val_loader)
    val_losses.append(avg_val_loss)
    
    # Step the scheduler based on validation loss
    scheduler.step(avg_val_loss)
    
    # Save best model checkpoint
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), "dual_decoder_cnn_best.pth")
        
    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:4d}/{num_epochs}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Val H-MSE: {avg_h_mse:.7f}")
        
    # Check if target MSE threshold is reached
    if avg_h_mse <= target_mse:
        print(f"\n[!] Target MSE ({target_mse}) reached at Epoch {epoch+1}! Stopping training early.")
        break

print("Training completed. Best weights saved to 'dual_decoder_cnn_best.pth'.")