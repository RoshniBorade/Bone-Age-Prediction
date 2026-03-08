import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from dataloader import get_dataloaders
from model import AttentionBoneAgeModel
from tqdm import tqdm

def calculate_metrics():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Model
    model = AttentionBoneAgeModel().to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.eval()
    
    # 2. Get Test Data
    _, _, test_loader = get_dataloaders(
        csv_file='mini_dataset/boneage-training-dataset.csv', 
        root_dir='mini_dataset/images',
        batch_size=16
    )
    
    y_true = []
    y_pred = []
    
    print("Calculating final metrics on test set...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch['image'].to(device)
            gender = batch['gender'].to(device)
            targets = batch['target'].to(device)
            
            outputs, _ = model(images, gender)
            
            y_true.extend(targets.cpu().numpy())
            y_pred.extend(outputs.squeeze().cpu().numpy())
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n--- Model Performance Report ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f} months")
    print(f"R-squared Score (Accuracy proxy): {r2*100:.2f}%")
    print(f"Average clinical error: {mae/12:.2f} years")

if __name__ == '__main__':
    calculate_metrics()
