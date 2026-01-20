"""
Age Predictor from Chest X-Rays using PyTorch Lightning with EVA-X
Predicts patient age in 10-year buckets from chest X-ray images.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import warnings

warnings.filterwarnings('ignore')

# Import EVA-X model
from eva_x import eva_x_small_patch16


def safe_load_model(model, checkpoint_path, device='cpu'):
    """Safely load model weights from checkpoint with weights_only=False for pickle compatibility."""
    print(f"Loading weights from: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        print("Attempting to load with legacy mode...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if present
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace('module.', '')
        new_state_dict[name] = v
    
    # Load weights (allow missing keys for head)
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    
    if missing_keys:
        print(f"Missing keys (expected for new head): {missing_keys[:5]}...")
    if unexpected_keys:
        print(f"Unexpected keys: {unexpected_keys[:5]}...")
    
    print("Weights loaded successfully!")
    return model


def load_combined_training_data():
    """Load and combine training data from both Division A and B"""
    dfs = []
    
    # Load Division A data
    train1_csv_a = 'data/train1.csv'
    if os.path.exists(train1_csv_a):
        df_a = pd.read_csv(train1_csv_a)
        df_a["source"] = "train1_a"
        df_a["img_dir"] = "data/train1"
        dfs.append(df_a)
        print(f"Loaded {len(df_a)} samples from Division A train1")
    else:
        print("Warning: Division A train1.csv not found")
    
    # Load Division B data  
    train2_csv_b = 'data/train2.csv'
    if os.path.exists(train2_csv_b):
        df_b = pd.read_csv(train2_csv_b)
        df_b["source"] = "train2_b"
        df_b["img_dir"] = "data/train2"
        dfs.append(df_b)
        print(f"Loaded {len(df_b)} samples from Division B train2")
    else:
        print("Warning: Division B train2.csv not found")
    
    if not dfs:
        raise ValueError("No training data found - check file paths")
    
    # Combine datasets
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"Combined dataset: {len(combined_df)} total samples")
    return combined_df


def create_age_buckets(age):
    """Convert age to 10-year bucket."""
    if pd.isna(age):
        return None
    age = int(age)
    if age < 10:
        return '0-9'
    elif age < 20:
        return '10-19'
    elif age < 30:
        return '20-29'
    elif age < 40:
        return '30-39'
    elif age < 50:
        return '40-49'
    elif age < 60:
        return '50-59'
    elif age < 70:
        return '60-69'
    elif age < 80:
        return '70-79'
    elif age < 90:
        return '80-89'
    else:
        return '90+'


class XRayDataset(Dataset):
    """Dataset for chest X-ray images with age bucket labels."""
    
    def __init__(self, df, transform=None, is_train=True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_train = is_train
        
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
        
        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        label = torch.tensor(row['Age_bucket_encoded'], dtype=torch.long)
        
        return image, label


class AgePredictorModule(pl.LightningModule):
    """PyTorch Lightning module for age bucket prediction using EVA-X."""
    
    def __init__(self, num_classes=10, pretrained_path='eva_x_small_patch16_merged520k_mim.pt',
                 lr=3e-4, weight_decay=1e-5, freeze_backbone=False):
        super().__init__()
        self.save_hyperparameters()

        # Load EVA-X model (no num_classes argument)
        self.model = eva_x_small_patch16()
        # Replace classifier head to match num_classes
        in_features = self.model.head.in_features if hasattr(self.model, 'head') else None
        if in_features is not None:
            self.model.head = nn.Linear(in_features, num_classes)
        else:
            # fallback: try to find last linear layer
            last_linear = None
            for m in self.model.modules():
                if isinstance(m, nn.Linear):
                    last_linear = m
            if last_linear is not None:
                last_linear = nn.Linear(last_linear.in_features, num_classes)

        # Load pre-trained weights if provided
        if pretrained_path and os.path.exists(pretrained_path):
            self.model = safe_load_model(self.model, pretrained_path)

        # Optionally freeze backbone
        if freeze_backbone:
            for name, param in self.model.named_parameters():
                if 'head' not in name:
                    param.requires_grad = False

        self.criterion = nn.CrossEntropyLoss()
        self.softmax = nn.Softmax(dim=1)
        self.num_classes = num_classes

        # Store predictions for OOF
        self.validation_step_outputs = []
        
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Get probabilities
        probs = self.softmax(logits)
        preds = torch.argmax(logits, dim=1)
        
        # Store for OOF
        self.validation_step_outputs.append({
            'probs': probs.detach().cpu(),
            'preds': preds.detach().cpu(),
            'labels': labels.detach().cpu(),
            'loss': loss.detach().cpu()
        })
        
        return loss
    
    def on_validation_epoch_end(self):
        # Aggregate validation metrics
        all_probs = torch.cat([x['probs'] for x in self.validation_step_outputs])
        all_preds = torch.cat([x['preds'] for x in self.validation_step_outputs])
        all_labels = torch.cat([x['labels'] for x in self.validation_step_outputs])
        avg_loss = torch.stack([x['loss'] for x in self.validation_step_outputs]).mean()
        
        # Calculate metrics
        acc = accuracy_score(all_labels.numpy(), all_preds.numpy())
        f1 = f1_score(all_labels.numpy(), all_preds.numpy(), average='weighted')
        
        # Calculate multi-class AUC (one-vs-rest)
        try:
            auc = roc_auc_score(
                all_labels.numpy(),
                all_probs.numpy(),
                multi_class='ovr',
                average='weighted'
            )
        except:
            auc = 0.0
        
        self.log('val_loss', avg_loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        self.log('val_f1', f1, prog_bar=True)
        self.log('val_auc', auc, prog_bar=True)
        
        self.validation_step_outputs.clear()
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs,
            eta_min=1e-6
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch'
            }
        }


def get_train_transforms(img_size=224):
    """Medical imaging augmentations for training."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=10,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5
        ),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),
        A.CLAHE(clip_limit=2.0, p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def get_val_transforms(img_size=224):
    """Validation transforms without augmentation."""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


def get_tta_transforms(img_size=224):
    """Test-time augmentation transforms."""
    transforms_list = []
    
    # Original
    transforms_list.append(A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    # Horizontal flip
    transforms_list.append(A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    # Brightness variation
    transforms_list.append(A.Compose([
        A.Resize(img_size, img_size),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    return transforms_list


def predict_with_tta(model, dataloader, device, tta_transforms, num_classes):
    """Predict with test-time augmentation."""
    model.eval()
    all_tta_probs = []
    
    with torch.no_grad():
        for tta_transform in tta_transforms:
            tta_probs = []
            tta_dataset = XRayDataset(
                dataloader.dataset.df,
                transform=tta_transform,
                is_train=False
            )
            tta_loader = DataLoader(
                tta_dataset,
                batch_size=dataloader.batch_size,
                shuffle=False,
                num_workers=dataloader.num_workers,
                pin_memory=True
            )
            
            for images, _ in tta_loader:
                images = images.to(device)
                logits = model(images)
                probs = torch.softmax(logits, dim=1)
                tta_probs.append(probs.cpu().numpy())
            
            all_tta_probs.append(np.concatenate(tta_probs))
    
    # Average TTA predictions
    final_probs = np.mean(all_tta_probs, axis=0)
    return final_probs


def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint in a directory."""
    if not os.path.exists(checkpoint_dir):
        return None
    
    # Look for checkpoint files
    checkpoint_files = []
    for file in os.listdir(checkpoint_dir):
        if file.endswith('.ckpt'):
            checkpoint_files.append(os.path.join(checkpoint_dir, file))
    
    if not checkpoint_files:
        return None
    
    # Return the most recent checkpoint
    latest_checkpoint = max(checkpoint_files, key=os.path.getctime)
    return latest_checkpoint


def train_fold(fold, train_df, val_df, config, num_classes):
    """Train a single fold."""
    print(f"\n{'='*50}")
    print(f"Training Fold {fold + 1}")
    print(f"{'='*50}")
    
    checkpoint_dir = f"checkpoints/age_predictor/fold_{fold}"
    
    # Check for existing checkpoint to resume from
    resume_checkpoint = find_latest_checkpoint(checkpoint_dir)
    if resume_checkpoint:
        print(f"Found existing checkpoint: {resume_checkpoint}")
        print("Resuming training from checkpoint...")
    else:
        print("No existing checkpoint found. Starting training from scratch.")
    
    # Create datasets
    train_dataset = XRayDataset(
        train_df,
        transform=get_train_transforms(config['img_size']),
        is_train=True
    )
    
    val_dataset = XRayDataset(
        val_df,
        transform=get_val_transforms(config['img_size']),
        is_train=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    # Initialize model
    if resume_checkpoint:
        # Load from checkpoint
        model = AgePredictorModule.load_from_checkpoint(
            resume_checkpoint,
            num_classes=num_classes,
            pretrained_path=config['pretrained_path'],
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            freeze_backbone=config['freeze_backbone']
        )
        print("Model loaded from checkpoint.")
    else:
        # Initialize new model
        model = AgePredictorModule(
            num_classes=num_classes,
            pretrained_path=config['pretrained_path'],
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            freeze_backbone=config['freeze_backbone']
        )
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='best-{epoch:02d}-{val_acc:.4f}',
        monitor='val_acc',
        mode='max',
        save_top_k=1,
        verbose=True
    )
    
    # Also save every epoch for resuming
    epoch_checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='epoch-{epoch:02d}',
        save_top_k=-1,  # Save all epochs
        every_n_epochs=1,
        verbose=False
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_acc',
        patience=5,
        mode='max',
        verbose=True
    )
    
    # Logger
    logger = CSVLogger("logs", name=f"age_predictor_fold_{fold}")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=config['epochs'],
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        callbacks=[checkpoint_callback, epoch_checkpoint_callback, early_stop_callback],
        logger=logger,
        precision='16-mixed' if torch.cuda.is_available() else 32,
        gradient_clip_val=1.0,
        accumulate_grad_batches=config.get('accumulate_grad_batches', 1),
        log_every_n_steps=50
    )
    
    # Train
    if resume_checkpoint:
        trainer.fit(model, train_loader, val_loader, ckpt_path=resume_checkpoint)
    else:
        trainer.fit(model, train_loader, val_loader)
    
    # Load best model and predict with TTA
    best_model = AgePredictorModule.load_from_checkpoint(
        checkpoint_callback.best_model_path,
        num_classes=num_classes,
        pretrained_path=None  # Don't reload pretrained weights
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_model = best_model.to(device)
    
    # Get TTA predictions
    tta_transforms = get_tta_transforms(config['img_size'])
    oof_probs = predict_with_tta(best_model, val_loader, device, tta_transforms, num_classes)
    
    # Calculate final metrics
    val_labels = val_df['Age_bucket_encoded'].values
    oof_preds = np.argmax(oof_probs, axis=1)
    val_acc = accuracy_score(val_labels, oof_preds)
    val_f1 = f1_score(val_labels, oof_preds, average='weighted')
    
    print(f"\nFold {fold + 1} Results:")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Validation F1: {val_f1:.4f}")
    
    return oof_probs, val_acc, checkpoint_callback.best_model_path


def main():
    """Main training function."""
    # Configuration
    config = {
        'pretrained_path': 'eva_x_small_patch16_merged520k_mim.pt',
        'img_size': 224,  # EVA-X expects 224x224
        'batch_size': 512,
        'epochs': 20,
        'learning_rate': 3e-4,
        'weight_decay': 1e-5,
        'num_workers': 4,
        'n_folds': 5,
        'seed': 42,
        'accumulate_grad_batches': 1,
        'freeze_backbone': False  # Set to True to only train head
    }
    
    # Set seed
    pl.seed_everything(config['seed'])
    
    # Load combined data from both divisions
    train_df = load_combined_training_data()

    # Ensure 'Image_Name' column exists (handle case/casing variants)
    if 'Image_Name' not in train_df.columns:
        for alt_col in ['Image_name', 'filename', 'image_id', 'image', 'File_Name', 'file_name']:
            if alt_col in train_df.columns:
                train_df = train_df.rename(columns={alt_col: 'Image_Name'})
                break
        else:
            raise KeyError("'Image_Name' column not found in train_df and no known alternatives present.")
    
    # Filter out rows with missing Age
    train_df = train_df[train_df['Age'].notna()].reset_index(drop=True)
    
    # Create age buckets
    train_df['Age_bucket'] = train_df['Age'].apply(create_age_buckets)
    train_df = train_df[train_df['Age_bucket'].notna()].reset_index(drop=True)
    
    print(f"Total samples: {len(train_df)}")
    print(f"Age bucket distribution:\n{train_df['Age_bucket'].value_counts().sort_index()}")
    
    # Encode Age buckets
    le = LabelEncoder()
    train_df['Age_bucket_encoded'] = le.fit_transform(train_df['Age_bucket'])
    num_classes = len(le.classes_)
    
    print(f"\nEncoded classes: {dict(enumerate(le.classes_))}")
    
    # Save label encoder
    import pickle
    with open('age_label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    
    # Create folds
    skf = StratifiedKFold(n_splits=config['n_folds'], shuffle=True, random_state=config['seed'])
    train_df['fold'] = -1
    
    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df['Age_bucket_encoded'])):
        train_df.loc[val_idx, 'fold'] = fold
    
    # Check for existing results to resume from
    existing_oof_df = None
    existing_model_info = None
    completed_folds = set()
    
    if os.path.exists('age_oof_predictions.csv'):
        print("Found existing OOF predictions file. Loading...")
        existing_oof_df = pd.read_csv('age_oof_predictions.csv')
        print(f"Existing OOF predictions shape: {existing_oof_df.shape}")
    
    if os.path.exists('age_model_info.csv'):
        print("Found existing model info file. Loading...")
        existing_model_info = pd.read_csv('age_model_info.csv')
        completed_folds = set(existing_model_info['fold'].values)
        print(f"Previously completed folds: {sorted(completed_folds)}")
    
    # Store OOF predictions
    oof_df = train_df[['Image_Name', 'Age', 'Age_bucket', 'Age_bucket_encoded', 'fold']].copy()
    for i in range(num_classes):
        oof_df[f'age_pred_{i}'] = 0.0
    
    # If we have existing OOF predictions, use them
    if existing_oof_df is not None:
        # Merge existing predictions
        pred_cols = [col for col in existing_oof_df.columns if col.startswith('age_pred_')]
        if pred_cols:
            merge_cols = ['Image_Name'] + pred_cols
            oof_df = oof_df.merge(
                existing_oof_df[merge_cols],
                on='Image_Name',
                how='left',
                suffixes=('', '_existing')
            )
            # Use existing predictions where available
            for col in pred_cols:
                existing_col = f'{col}_existing'
                if existing_col in oof_df.columns:
                    oof_df[col] = oof_df[existing_col].fillna(0.0)
                    oof_df = oof_df.drop(existing_col, axis=1)
    
    fold_accs = []
    best_model_paths = []
    
    # Initialize from existing results if available
    if existing_model_info is not None:
        fold_accs = [0.0] * config['n_folds']
        best_model_paths = [''] * config['n_folds']
        
        for _, row in existing_model_info.iterrows():
            fold_idx = int(row['fold'])
            fold_accs[fold_idx] = row['val_acc']
            best_model_paths[fold_idx] = row['model_path']
    
    # Train each fold
    for fold in range(config['n_folds']):
        if fold in completed_folds:
            print(f"\n{'='*50}")
            print(f"Fold {fold + 1} already completed (Accuracy: {fold_accs[fold]:.4f})")
            print(f"Skipping...")
            print(f"{'='*50}")
            continue
            
        train_fold_df = train_df[train_df['fold'] != fold].reset_index(drop=True)
        val_fold_df = train_df[train_df['fold'] == fold].reset_index(drop=True)
        
        oof_probs, fold_acc, best_path = train_fold(
            fold, train_fold_df, val_fold_df, config, num_classes
        )
        
        # Store probabilities
        for i in range(num_classes):
            oof_df.loc[oof_df['fold'] == fold, f'age_pred_{i}'] = oof_probs[:, i]
        
        # Update results lists
        if len(fold_accs) <= fold:
            fold_accs.extend([0.0] * (fold + 1 - len(fold_accs)))
        if len(best_model_paths) <= fold:
            best_model_paths.extend([''] * (fold + 1 - len(best_model_paths)))
            
        fold_accs[fold] = fold_acc
        best_model_paths[fold] = best_path
        
        # Save intermediate results after each fold
        print(f"\nSaving intermediate results after fold {fold + 1}...")
        oof_df.to_csv('age_oof_predictions.csv', index=False)
        
        model_info = pd.DataFrame({
            'fold': range(len(fold_accs)),
            'model_path': best_model_paths,
            'val_acc': fold_accs
        })
        # Only save rows with valid data
        model_info = model_info[model_info['model_path'] != '']
        model_info.to_csv('age_model_info.csv', index=False)
        print("Intermediate results saved successfully.")
    
    # Calculate overall OOF metrics
    oof_preds = np.argmax(oof_df[[f'age_pred_{i}' for i in range(num_classes)]].values, axis=1)
    overall_acc = accuracy_score(oof_df['Age_bucket_encoded'], oof_preds)
    overall_f1 = f1_score(oof_df['Age_bucket_encoded'], oof_preds, average='weighted')
    
    print(f"\n{'='*50}")
    print("Overall OOF Results")
    print(f"{'='*50}")
    print(f"Mean Fold Accuracy: {np.mean([acc for acc in fold_accs if acc > 0]):.4f} (+/- {np.std([acc for acc in fold_accs if acc > 0]):.4f})")
    print(f"Overall OOF Accuracy: {overall_acc:.4f}")
    print(f"Overall OOF F1: {overall_f1:.4f}")
    
    # Save final OOF predictions
    oof_df.to_csv('age_oof_predictions.csv', index=False)
    print("\nOOF predictions saved to 'age_oof_predictions.csv'")
    
    # Save final model paths
    model_info = pd.DataFrame({
        'fold': range(config['n_folds']),
        'model_path': best_model_paths,
        'val_acc': fold_accs
    })
    model_info.to_csv('age_model_info.csv', index=False)
    print("Model info saved to 'age_model_info.csv'")


if __name__ == '__main__':
    main()
