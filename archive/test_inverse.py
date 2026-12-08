import numpy as np
import torch
import matplotlib.pyplot as plt

# Import the model architecture and the inverse function from your week2 script
# (week2.py, kept here as week2_dual_decoder_64d.py)
from week2_dual_decoder_64d import K_H_DualDecoderCNN, estimate_k_from_h

def main():
    device = torch.device("cpu") # Using CPU as per your training output
    print("Loading saved model...")
    
    # 1. Initialize the model and load the trained weights
    model = K_H_DualDecoderCNN(latent_dim=64).to(device)
    model.load_state_dict(torch.load("dual_decoder_cnn.pth", map_location=device))
    model.eval() # Set to evaluation mode

    # 2. Load the data to pick a test sample
    print("Loading test sample...")
    k_data = np.load("Problem1-k_fields_HR_.npy")
    h_data = np.load("Problem1-heads_HR_.npy")
    
    # Let's test on the 5th sample in your dataset (index 4)
    test_idx = 4
    true_k = k_data[test_idx]
    observed_h = h_data[test_idx]

    # Convert observed H to a tensor and format shape: (Batch=1, Channels=1, H, W)
    observed_h_tensor = torch.tensor(observed_h, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    # Downsample H to 16x16 (since the model expects 16x16)
    import torch.nn.functional as F
    if observed_h_tensor.shape[-1] != 16:
        observed_h_tensor = F.interpolate(observed_h_tensor, size=(16, 16), mode='bilinear', align_corners=False)
    
    observed_h_tensor = observed_h_tensor.to(device)

    # 3. Perform the Inverse Optimization
    print("Running inverse optimization (this may take a few seconds)...")
    # We are asking the model: "Find the K field that produces this H field"
    estimated_k_tensor = estimate_k_from_h(model, observed_h_tensor, latent_dim=64, num_steps=1500, lr=0.01)
    
    # Convert result back to numpy for plotting
    estimated_k = estimated_k_tensor.squeeze().cpu().numpy()

    # 4. Plot the results to compare!
    print("Plotting results...")
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot True K
    im0 = axs[0].imshow(true_k.T, cmap='jet', origin='lower')
    axs[0].set_title("True K Field (Ground Truth)")
    fig.colorbar(im0, ax=axs[0])
    
    # Plot Observed H
    im1 = axs[1].imshow(observed_h.T, cmap='jet', origin='lower')
    axs[1].set_title("Observed H Field (Input)")
    fig.colorbar(im1, ax=axs[1])
    
    # Plot Estimated K
    im2 = axs[2].imshow(estimated_k.T, cmap='jet', origin='lower')
    axs[2].set_title("Estimated K Field (CNN Output)")
    fig.colorbar(im2, ax=axs[2])
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()