import torch
import torch.nn as nn
import torchvision.models as models

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Calculate max and average pooling along the channel dimension
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate and pass through a convolutional layer
        x_att = torch.cat([avg_out, max_out], dim=1)
        x_att = self.conv1(x_att)
        attention_map = self.sigmoid(x_att)
        
        # Multiply the input feature maps by the attention map
        return x * attention_map, attention_map

class AttentionBoneAgeModel(nn.Module):
    def __init__(self, dropout_rate=0.2):
        super(AttentionBoneAgeModel, self).__init__()
        
        # Load a pretrained lightweight model (ResNet18)
        # ResNet18 provides a great balance of feature extraction speed and capability
        resnet = models.resnet18(pretrained=True)
        
        # Remove the final pooling and fully connected layers from base model
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        
        # Add our Spatial Attention Module
        self.spatial_attention = SpatialAttention(kernel_size=7)
        
        # Global Average Pooling to reduce dimensions
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Dropout for Monte Carlo (MC) Uncertainty Estimation
        self.dropout = nn.Dropout(p=dropout_rate)
        
        # Final Regressor predicting Bone Age in months
        # We concatenate image features (512) and gender (1) = 513
        self.fc = nn.Sequential(
            nn.Linear(512 + 1, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 1)
        )

    def forward(self, x, gender):
        # 1. Feature Extraction (CNN)
        x = self.features(x)
        
        # 2. Spatial Attention
        x_attended, attention_map = self.spatial_attention(x)
        
        # 3. Pooling
        x_pooled = self.global_pool(x_attended)
        x_pooled = x_pooled.view(x_pooled.size(0), -1) # Flatten (Batch_size, 512)
        
        # Combine image features and gender
        # gender must be [batch_size, 1]
        x_combined = torch.cat([x_pooled, gender.unsqueeze(1)], dim=1)
        
        # 4. Final layers
        age = self.fc(x_combined)
        
        return age, attention_map

    def enable_mc_dropout(self):
        """
        Force standard dropout layers to stay active during model.eval(). 
        This is how Monte Carlo Dropout works.
        """
        for m in self.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

# Test the architecture dynamically
if __name__ == '__main__':
    model = AttentionBoneAgeModel()
    dummy_input = torch.randn(8, 3, 224, 224) 
    dummy_gender = torch.ones(8) # Simulated gender
    output_age, att_map = model(dummy_input, dummy_gender)
    print("--- Model Architecture Test ---")
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Age Shape: {output_age.shape} -> Expected: (8, 1)")
    print(f"Attention Map Shape: {att_map.shape} -> Expected: (8, 1, 7, 7)")
    
    # Verify Uncertainty configuration
    model.eval()
    model.enable_mc_dropout()
    print("MC Dropout ready: Dropout layers are active even in Eval mode.")
