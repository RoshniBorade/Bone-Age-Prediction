import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import matplotlib.pyplot as plt

# Import our custom modules
from dataloader import get_dataloaders
from model import AttentionBoneAgeModel

def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001, device='cpu'):
    # Loss Function: Mean Absolute Error (L1Loss) is standard for age regression
    criterion = nn.L1Loss()
    
    # Optimizer: AdamW is generally robust and fast
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    print(f"Starting training on device: {device}")
    
    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_train_loss = 0.0
        
        # tqdm for a nice progress bar
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in train_bar:
            images = batch['image'].to(device)
            gender = batch['gender'].to(device)
            targets = batch['target'].to(device).unsqueeze(1) # [batch_size, 1]

            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass (now includes gender)
            outputs, _ = model(images, gender)
            
            # Calculate loss
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_train_loss += loss.item() * images.size(0)
            train_bar.set_postfix({'loss': loss.item()})
            
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        # --- Validation Phase ---
        model.eval()
        running_val_loss = 0.0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]  ")
            for batch in val_bar:
                images = batch['image'].to(device)
                gender = batch['gender'].to(device)
                targets = batch['target'].to(device).unsqueeze(1)
                
                outputs, _ = model(images, gender)
                loss = criterion(outputs, targets)
                
                running_val_loss += loss.item() * images.size(0)
                val_bar.set_postfix({'loss': loss.item()})
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        # Step the scheduler based on validation loss
        scheduler.step(epoch_val_loss)

        print(f"Epoch [{epoch+1}/{num_epochs}] - Train MAE: {epoch_train_loss:.4f} months | Val MAE: {epoch_val_loss:.4f} months")

        # Save Best Model Weight
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"--> Saved improved model with Val MAE: {best_val_loss:.4f}")

    # Plot the learning curve
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss (MAE)')
    plt.plot(val_losses, label='Validation Loss (MAE)')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Mean Absolute Error (Months)')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_curve.png')
    print("Training curve saved to 'training_curve.png'")
    
    return model, train_losses, val_losses

if __name__ == '__main__':
    # Determine the device (use GPU if available, else CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Get Dataloaders (using the mini dataset we prepared)
    csv_file_path = 'mini_dataset/boneage-training-dataset.csv'
    root_dir_path = 'mini_dataset/images'
    
    train_loader, val_loader, test_loader = get_dataloaders(
        csv_file=csv_file_path, 
        root_dir=root_dir_path,
        batch_size=16, # smaller batch size for the subset
        img_size=(224, 224)
    )

    # 2. Initialize Model
    model = AttentionBoneAgeModel(dropout_rate=0.2).to(device)

    # 3. Train the Model for 10 Epochs (fast prototyping)
    trained_model, t_loss, v_loss = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=10, # Keep it short to confirm logic
        learning_rate=1e-4, # Start with a sensible learning rate for pretrained backbone
        device=device
    )
    
    print("Training phase complete. Run test script next to test uncertainty and CAM.")
