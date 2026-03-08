# Attention-Enhanced Bone Age Assessment with Uncertainty Quantification

This repository contains the implementation of an AI-driven pediatric bone age prediction system, specifically designed for clinical research and explainable AI (XAI).

## 📊 Project Overview
Unlike traditional CNN-based regression, this model integrates:
1. **Spatial Attention Mechanism**: Dynamically focuses on clinically relevant growth plates in hand X-rays.
2. **Multi-Modal Fusion**: Combines deep image features with patient gender information for higher accuracy.
3. **Uncertainty Quantification**: Uses Monte Carlo (MC) Dropout to provide confidence intervals (± months) for every prediction.
4. **Explainability (Grad-CAM)**: Generates heatmaps to visualize the AI's decision-making process.

## 🚀 Accuracy & Results
- **MAE**: ~14.07 months (on a 2,000 image prototype).
- **R-squared Score**: 80.28%.
- **Clinical Insight**: Heatmap highlights metacarpal bases and carpel bones.

## 🛠️ Tech Stack
- **Deep Learning**: PyTorch, Torchvision
- **Computer Vision**: OpenCV, PIL
- **WebApp**: Streamlit
- **Analytics**: Matplotlib, Pandas, NumPy, Scikit-learn

## 📦 How to Run
1. Install dependencies:
   ```bash
   pip install torch torchvision streamlit opencv-python matplotlib pandas scikit-learn
   ```
2. Run the Streamlit App:
   ```bash
   streamlit run app.py
   ```

## 🏗️ Architecture
- **Backbone**: ResNet-18 (Pretrained)
- **Attention Layer**: Custom Spatial Attention Module
- **Regressor**: Multi-Layer Perceptron (MLP) with Gender Fusion
- **Inference**: Stochastic Forward Passes (MC Dropout)

---
*Developed for research in pediatric radiology and AI interpretability.*
