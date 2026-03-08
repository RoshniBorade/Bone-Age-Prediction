import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
import torch

class BoneAgeDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.boneage_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.boneage_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.root_dir,
                                str(self.boneage_frame.iloc[idx, 0]) + '.png')
        image = Image.open(img_name).convert('RGB')
        
        # Bone age as target
        boneage = self.boneage_frame.iloc[idx, 1]
        
        # Gender as a feature (1 for male, 0 for female)
        male = 1.0 if self.boneage_frame.iloc[idx, 2] else 0.0

        if self.transform:
            image = self.transform(image)

        return {
            'image': image, 
            'gender': torch.tensor(male, dtype=torch.float32),
            'target': torch.tensor(boneage, dtype=torch.float32)
        }

def get_dataloaders(csv_file, root_dir, batch_size=32, img_size=(224, 224), test_split=0.2, val_split=0.1):
    # Standard transform (no complex augmentations for the baseline testing)
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(), # valid for hands
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # We read the CSV and split train/val/test
    full_df = pd.read_csv(csv_file)
    
    # Stratified or simple split? Since it's age regression, we do a random split
    train_df, test_df = train_test_split(full_df, test_size=test_split, random_state=42)
    
    # Calculate relative validation split length
    val_rel = val_split / (1.0 - test_split)
    train_df, val_df = train_test_split(train_df, test_size=val_rel, random_state=42)
    
    # Save splits temporarily so datasets can read them, or we modify dataset to take dataframe
    train_df.to_csv('mini_dataset/train_split.csv', index=False)
    val_df.to_csv('mini_dataset/val_split.csv', index=False)
    test_df.to_csv('mini_dataset/test_split.csv', index=False)
    
    # Create datasets
    train_dataset = BoneAgeDataset(csv_file='mini_dataset/train_split.csv',
                                   root_dir=root_dir,
                                   transform=train_transform)
    
    val_dataset = BoneAgeDataset(csv_file='mini_dataset/val_split.csv',
                                   root_dir=root_dir,
                                   transform=val_transform)
                                   
    test_dataset = BoneAgeDataset(csv_file='mini_dataset/test_split.csv',
                                   root_dir=root_dir,
                                   transform=val_transform)
                                   
    # Create Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    train_l, val_l, test_l = get_dataloaders(
        csv_file='mini_dataset/boneage-training-dataset.csv', 
        root_dir='mini_dataset/images'
    )
    print(f"Train batches: {len(train_l)}")
    print(f"Val batches: {len(val_l)}")
    print(f"Test batches: {len(test_l)}")
    
    for batch in train_l:
        print(f"Image batch shape: {batch['image'].shape}")
        print(f"Target batch shape: {batch['target'].shape}")
        break
