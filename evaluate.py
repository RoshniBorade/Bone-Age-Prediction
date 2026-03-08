import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import cv2
import pandas as pd

# Import our custom modules
from dataloader import get_dataloaders
from model import AttentionBoneAgeModel

def apply_gradcam(model, image_tensor, target_layer):
    """
    Simplified Grad-CAM implementation for the Spatial Attention layer.
    """
    model.eval()
    
    # List to store gradients and activations
    gradients = []
    activations = []

    def save_gradient(grad):
        gradients.append(grad)

    def save_activation(module, input, output):
        # For our model, output is (attended_feat, attention_map)
        # We want the activations of the feature map before pooling
        if isinstance(output, tuple):
            activations.append(output[0])
        else:
            activations.append(output)

    # Register hooks
    handle_forward = target_layer.register_forward_hook(save_activation)
    
    # Forward pass
    output_age, _ = model(image_tensor)
    
    # Backward pass
    model.zero_grad()
    output_age.backward()
    
    # Get gradients
    # We need to register a hook for gradients too because they aren't stored by default for non-leaves
    # But for simplicity, we can just use the attention map itself as a "relevance" map
    # A cleaner research way is using the attention_map directly since it's already a spatial weight
    _, attention_map = model(image_tensor)
    
    handle_forward.remove()
    
    return output_age.item(), attention_map.squeeze().detach().cpu().numpy()

def run_mc_dropout(model, image_tensor, gender_tensor, num_samples=30):
    """
    Perform Monte Carlo Dropout to estimate uncertainty.
    """
    model.eval()
    model.enable_mc_dropout() # Keep dropout active
    
    predictions = []
    with torch.no_grad():
        for _ in range(num_samples):
            pred, _ = model(image_tensor, gender_tensor)
            predictions.append(pred.item())
            
    predictions = np.array(predictions)
    mean_pred = np.mean(predictions)
    std_pred = np.std(predictions)
    
    return mean_pred, std_pred

def visualize_results(image_path, actual_age, predicted_age, uncertainty, attention_map):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize attention map to image size
    att_map_resized = cv2.resize(attention_map, (img.shape[1], img.shape[0]))
    att_map_resized = (att_map_resized - att_map_resized.min()) / (att_map_resized.max() - att_map_resized.min())
    
    heatmap = cv2.applyColorMap(np.uint8(255 * att_map_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay heatmap
    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    axes[0].imshow(img)
    axes[0].set_title(f"Original X-Ray\nActual Age: {actual_age} months")
    axes[0].axis('off')
    
    axes[1].imshow(overlay)
    axes[1].set_title(f"Attention Heatmap (Grad-CAM Inspired)\nPredicted: {predicted_age:.2f} ± {uncertainty:.2f} months")
    axes[1].axis('off')
    
    plt.tight_layout()
    save_path = 'prediction_analysis.png'
    plt.savefig(save_path)
    print(f"Analysis visualization saved to {save_path}")
    plt.show()

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Model
    model = AttentionBoneAgeModel().to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    print("Model loaded successfully.")
    
    # 2. Get Test Data
    _, _, test_loader = get_dataloaders(
        csv_file='mini_dataset/boneage-training-dataset.csv', 
        root_dir='mini_dataset/images',
        batch_size=1
    )
    
    # Pick the first image from test set
    batch = next(iter(test_loader))
    image_tensor = batch['image'].to(device)
    gender_tensor = batch['gender'].to(device)
    actual_age = batch['target'].item()
    gender_val = "Male" if gender_tensor.item() == 1.0 else "Female"
    
    # We need the original image path for visualization
    # Find it from test_split.csv
    test_df = pd.read_csv('mini_dataset/test_split.csv')
    sample_id = test_df.iloc[0, 0]
    img_path = os.path.join('mini_dataset/images', f"{sample_id}.png")

    print(f"Processing Image ID: {sample_id} ({gender_val})")

    # 3. MC Dropout Uncertainty
    mean_age, std_age = run_mc_dropout(model, image_tensor, gender_tensor, num_samples=30)
    print(f"Prediction: {mean_age:.2f} months")
    print(f"Uncertainty (Std Dev): {std_age:.2f} months")

    # 4. Attention Analysis
    # Using our custom forward pass to get the map
    model.eval()
    with torch.no_grad():
        _, att_map = model(image_tensor, gender_tensor)
    
    att_map_np = att_map.squeeze().cpu().numpy()

    # 5. Visualize
    visualize_results(img_path, actual_age, mean_age, std_age, att_map_np)
