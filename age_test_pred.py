"""
Age Test Predictions with TTA using EVA-X
Generate age bucket predictions for test set using trained EVA-X models with TTA.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from tqdm import tqdm
import pickle
import warnings

warnings.filterwarnings('ignore')

# Import model class from training script
import sys
sys.path.append('.')
from age_predictor import AgePredictorModule, get_tta_transforms


class TestDataset(Dataset):
    """Dataset for test images."""
    
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(row['img_dir'], row['Image_Name'])
        
        # Load image with robust error handling
        image = cv2.imread(img_path)
        if image is None:
            # Create a fallback zero image if loading fails
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            print(f"Warning: Could not load image {img_path}, using zero image")
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transform
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return image, row['Image_Name']


def predict_with_tta(models, dataloader, device, tta_transforms, num_classes):
    """
    Predict with test-time augmentation across multiple folds.
    
    Args:
        models: List of trained models (one per fold)
        dataloader: Base dataloader
        device: torch device
        tta_transforms: List of TTA transforms
        num_classes: Number of output classes
        
    Returns:
        Dictionary mapping image names to prediction probabilities
    """
    predictions = {
        img_name: [] 
        for img_name in dataloader.dataset.df['Image_Name']
    }
    
    # For each fold model
    for fold_idx, model in enumerate(models):
        model.eval()
        print(f"\nPredicting with Fold {fold_idx + 1} model...")
        
        # For each TTA transform
        for tta_idx, tta_transform in enumerate(tta_transforms):
            fold_tta_probs = []
            fold_img_names = []
            
            # Create dataset with this TTA transform
            tta_dataset = TestDataset(
                dataloader.dataset.df,
                transform=tta_transform
            )
            
            tta_loader = DataLoader(
                tta_dataset,
                batch_size=dataloader.batch_size,
                shuffle=False,
                num_workers=dataloader.num_workers,
                pin_memory=True
            )
            
            # Predict
            with torch.no_grad():
                for images, img_names in tqdm(tta_loader, desc=f"TTA {tta_idx + 1}/{len(tta_transforms)}"):
                    images = images.to(device)
                    logits = model(images)
                    probs = torch.softmax(logits, dim=1)
                    
                    fold_tta_probs.append(probs.cpu().numpy())
                    fold_img_names.extend(img_names)
            
            fold_tta_probs = np.concatenate(fold_tta_probs)
            
            # Store predictions
            for img_name, prob in zip(fold_img_names, fold_tta_probs):
                predictions[img_name].append(prob)
    
    # Average all predictions (across folds and TTA)
    final_predictions = {
        img_name: np.mean(preds, axis=0)
        for img_name, preds in predictions.items()
    }
    
    return final_predictions


def main():
    """Main prediction function."""
    # Configuration
    config = {
        'img_size': 224,  # EVA-X expects 224x224
        'batch_size': 64,
        'num_workers': 4
    }
    
    # Load label encoder
    with open('age_label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    
    num_classes = len(le.classes_)
    print(f"Classes: {le.classes_}")
    print(f"Number of classes: {num_classes}")
    
    # Load test data for both divisions
    test_dfs = []
    
    # Division A test set
    sample_sub_a = pd.read_csv('data/sample_submission_1.csv')
    test_df_a = pd.DataFrame({'Image_Name': sample_sub_a['Image_Name'].unique()})
    test_df_a['img_dir'] = 'data/test1'
    test_df_a['division'] = 'A'
    test_dfs.append(test_df_a)
    print(f"Division A test images: {len(test_df_a)}")
    
    # Division B test set
    if os.path.exists('data/sample_submission_2.csv'):
        sample_sub_b = pd.read_csv('data/sample_submission_2.csv')
        test_df_b = pd.DataFrame({'Image_Name': sample_sub_b['Image_Name'].unique()})
        test_df_b['img_dir'] = 'data/test2'
        test_df_b['division'] = 'B'
        test_dfs.append(test_df_b)
        print(f"Division B test images: {len(test_df_b)}")
    
    # Combine test sets
    test_df = pd.concat(test_dfs, ignore_index=True)
    print(f"\nTotal test images: {len(test_df)}")
    
    # Load model info
    model_info = pd.read_csv('age_model_info.csv')
    print(f"\nLoading {len(model_info)} fold models...")
    
    # Load all fold models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = []
    
    for idx, row in model_info.iterrows():
        print(f"Loading Fold {row['fold'] + 1} model (Val Acc: {row['val_acc']:.4f})...")
        model = AgePredictorModule.load_from_checkpoint(
            row['model_path'],
            num_classes=num_classes,
            pretrained_path=None  # Don't reload pretrained weights
        )
        model = model.to(device)
        model.eval()
        models.append(model)
    
    # Create base dataloader
    test_dataset = TestDataset(
        test_df,
        transform=None  # Will be set per TTA
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    # Get TTA transforms
    tta_transforms = get_tta_transforms(config['img_size'])
    print(f"\nUsing {len(tta_transforms)} TTA transforms")
    print(f"Total predictions per image: {len(models)} folds × {len(tta_transforms)} TTA = {len(models) * len(tta_transforms)}")
    
    # Generate predictions with TTA
    print("\nGenerating predictions with TTA...")
    predictions = predict_with_tta(models, test_loader, device, tta_transforms, num_classes)
    
    # Create submission DataFrame
    test_predictions = pd.DataFrame({
        'Image_Name': list(predictions.keys())
    })
    
    # Add probability columns for each class
    for i, class_name in enumerate(le.classes_):
        test_predictions[f'age_pred_{i}'] = [
            predictions[img_name][i] 
            for img_name in test_predictions['Image_Name']
        ]
    
    # Add predicted class
    pred_probs = test_predictions[[f'age_pred_{i}' for i in range(num_classes)]].values
    test_predictions['age_pred_class'] = np.argmax(pred_probs, axis=1)
    test_predictions['age_pred_bucket'] = le.inverse_transform(
        test_predictions['age_pred_class']
    )
    
    # Merge with division info
    test_predictions = test_predictions.merge(test_df[['Image_Name', 'division']], on='Image_Name', how='left')
    
    # Save combined predictions
    test_predictions.to_csv('age_test_predictions.csv', index=False)
    print(f"\nTest predictions saved to 'age_test_predictions.csv'")
    
    # Save separate predictions for each division
    for division in test_predictions['division'].unique():
        div_preds = test_predictions[test_predictions['division'] == division]
        div_preds.to_csv(f'age_test_predictions_division_{division}.csv', index=False)
        print(f"Division {division} predictions saved to 'age_test_predictions_division_{division}.csv'")
    
    # Show statistics by division
    print(f"\nPrediction distribution by division:")
    for division in test_predictions['division'].unique():
        div_preds = test_predictions[test_predictions['division'] == division]
        print(f"\nDivision {division}:")
        print(div_preds['age_pred_bucket'].value_counts().sort_index())
        print(f"Percentages:")
        print(div_preds['age_pred_bucket'].value_counts(normalize=True).sort_index() * 100)
    
    # Show probability statistics
    print(f"\nProbability statistics:")
    for i, class_name in enumerate(le.classes_):
        col = f'age_pred_{i}'
        print(f"\n{class_name} ({col}):")
        print(test_predictions[col].describe())


if __name__ == '__main__':
    main()
