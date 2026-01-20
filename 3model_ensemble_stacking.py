"""
Grand X-Ray Slam Division A+B - 3-Model Stacking Ensemble

This script implements ensemble stacking on pre-trained models:
- Ensemble Stacking - Train meta-models on Out-of-Fold (OOF) predictions

Features:
- Uses pre-trained models from ensemble_3model_optimized_kfold_eva.py
- Generates OOF predictions using exact same folds/seed as training
- Supports multiple meta-model types (Logistic Regression, LightGBM, Neural Network)
- Configurable model combinations
- Division-specific modes: A (train1/test1), B (train2/test2), or both
- Test-Time Augmentation (TTA) support for consistency
- Outputs probability predictions suitable for competition submission
"""

from __future__ import annotations

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
import argparse
import math
import json
import gc
from typing import List, Dict, Tuple, Optional, Union

import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast
import timm
from tqdm.auto import tqdm
from eva_x import eva_x_base_patch16, checkpoint_filter_fn

# Optional LightGBM for meta-models
try:
    import lightgbm as lgb
    _HAS_LIGHTGBM = True
except ImportError:
    _HAS_LIGHTGBM = False
    print("LightGBM not available. Using sklearn models only.")

# Optional Optuna for hyperparameter tuning
try:
    import optuna
    _HAS_OPTUNA = True
except ImportError:
    _HAS_OPTUNA = False
    print("Optuna not available. Using default hyperparameters.")

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True


class Config:
    """Configuration class for stacking ensemble."""
    # Data paths (same as original script)
    base_path = "/cs/student/projects1/aibh/2024/dmcalind/data"
    eva_x_base_path = "/cs/student/projects1/aibh/2024/dmcalind/eva_x_base_patch16_merged520k_mim.pt"
    train1_csv_a = f"{base_path}/train1.csv"
    train1_dir_a = f"{base_path}/train1"
    train2_csv_b = f"{base_path}/train2.csv"
    train2_dir_b = f"{base_path}/train2"
    test1_dir_a = f"{base_path}/test1"
    test2_dir_b = f"{base_path}/test2"
    submission1_csv_a = f"{base_path}/sample_submission_1.csv"
    submission2_csv_b = f"{base_path}/sample_submission_2.csv"

    # Model configurations (same as original)
    swin_model_name = "swinv2_large_window12to24_192to384"
    convnext_model_name = "convnextv2_large"
    eva_model_name = "eva_x_base_patch16"

    # Model configurations - per-model settings
    model_configs = {
        "swin": {
            "model_name": "swinv2_large_window12to24_192to384",
            "batch_size": 6,
            "grad_accum_steps": 20,
            "epochs": 6,
            "learning_rate": 3e-5,
            "image_size": 384
        },
        "convnext": {
            "model_name": "convnextv2_large",
            "batch_size": 12,
            "grad_accum_steps": 10,
            "epochs": 6,
            "learning_rate": 4e-5,
            "image_size": 384
        },
        "eva": {
            "model_name": "eva_x_base_patch16",
            "batch_size": 128,
            "grad_accum_steps": 1,
            "epochs": 6,
            "learning_rate": 5e-5,
            "image_size": 224
        }
    }

    label_columns = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum",
        "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion",
        "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices"
    ]
    
    # Stacking configuration
    use_stacking = True
    
    # Meta-model configuration
    meta_model_type = "lightgbm"  # Options: "logistic", "lightgbm", "mlp"
    
    # Model combinations to use
    model_combinations = [
        ["swin", "convnext", "eva"],  # All three models
        ["swin", "convnext"],         # Best two models
    ]
    
    # Cross-validation settings (must match original training)
    seed = 42
    n_folds = 5


config = Config()


def get_model_image_size(model_key: str, config: Config) -> int:
    """Get the appropriate image size for each model type from config."""
    return config.model_configs[model_key]["image_size"]


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="3-Model Stacking Ensemble")
    parser.add_argument("--division", type=str, default="both", choices=["A", "B", "both"],
                        help="Which division dataset to use: A (train1/test1), B (train2/test2), or both")
    parser.add_argument("--checkpoint_dir", type=str, 
                        default="/cs/student/projects1/aibh/2024/dmcalind/results_3model_kfold",
                        help="Directory containing pre-trained model checkpoints")
    parser.add_argument("--output_dir", type=str,
                        default="/cs/student/projects1/aibh/2024/dmcalind/stacking_results",
                        help="Directory to save stacking results")
    parser.add_argument("--submission_dir", type=str,
                        default="/cs/student/projects1/aibh/2024/dmcalind/submissions_stacking",
                        help="Directory for saving submissions")
    
    # Technique selection
    parser.add_argument("--use_stacking", action="store_true", default=True,
                        help="Use ensemble stacking technique")
    parser.add_argument("--no_stacking", dest="use_stacking", action="store_false",
                        help="Disable ensemble stacking")
    
    # Meta-model configuration
    parser.add_argument("--meta_model_type", type=str, default="logistic",
                        choices=["logistic", "lightgbm", "mlp"],
                        help="Type of meta-model for stacking")
    
    # Optuna hyperparameter tuning
    parser.add_argument("--use_optuna", action="store_true", default=True,
                        help="Use Optuna for hyperparameter tuning (LightGBM only)")
    parser.add_argument("--optuna_trials", type=int, default=100,
                        help="Number of Optuna trials for hyperparameter optimization")
    parser.add_argument("--optuna_timeout", type=int, default=900,
                        help="Timeout in seconds for Optuna optimization (15 minutes default)")
    
    # Model selection
    parser.add_argument("--model_combination", type=str, default="all",
                        choices=["all", "swin_convnext", "custom"],
                        help="Which model combination to use")
    parser.add_argument("--custom_models", type=str, nargs="+",
                        choices=["swin", "convnext", "eva"],
                        help="Custom model selection (use with --model_combination=custom)")
    
    # Inference settings
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--pin_memory", action="store_true", default=True)
    parser.add_argument("--tta_rounds", type=int, default=2)
    parser.add_argument("--no_tta", action="store_true", help="Disable TTA")
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--preprocessed", action="store_true", default=True,
                        help="Use optimized transforms for preprocessed images")
    
    # Test set selection
    parser.add_argument("--test_set", type=str, default="both", 
                        choices=["test1", "test2", "both"],
                        help="Which test set to predict")
    
    try:
        args, unknown = parser.parse_known_args()
    except SystemExit:
        args = parser.parse_args([])
        unknown = []
    
    if unknown:
        print(f"Warning: Ignoring unknown arguments: {unknown}")
    
    return args


class ChestXRayDataset(Dataset):
    """Dataset class for chest X-ray images (same as original with minimal transforms)."""
    
    def __init__(self, df: pd.DataFrame, img_dir: Optional[str], img_size: int = 384,
                 is_train: bool = False, is_test: bool = False, preprocessed: bool = False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.img_size = img_size
        self.is_train = is_train
        self.is_test = is_test
        self.preprocessed = preprocessed
        self.label_columns = config.label_columns
        self.mean = [0.5, 0.5, 0.5]
        self.std = [0.5, 0.5, 0.5]
        
        from torchvision import transforms as T
        
        if preprocessed:
            # Images are already 384x384, but may need resizing for specific models
            if img_size != 384:
                # Need to resize for models that use different input sizes (e.g., EVA uses 224x224)
                self.tf = T.Compose([
                    T.ToPILImage(),
                    T.Resize((img_size, img_size)),
                    T.ToTensor(),
                    T.Normalize(mean=self.mean, std=self.std),
                ])
            else:
                # Images are already the correct size, minimal processing needed
                self.tf = T.Compose([
                    T.ToPILImage(),
                    T.ToTensor(),
                    T.Normalize(mean=self.mean, std=self.std),
                ])
        else:
            # Standard transforms for original images
            self.tf = T.Compose([
                T.ToPILImage(),
                T.Resize((img_size + 32, img_size + 32)),
                T.CenterCrop(img_size),
                T.ToTensor(),
                T.Normalize(mean=self.mean, std=self.std),
            ])

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_img_dir(self, row) -> str:
        """Resolve image directory based on source."""
        # For test inference, img_dir is explicitly provided and should take priority
        if self.img_dir is not None:
            return self.img_dir
        
        # For training data, use source column to determine directory
        source = row.get("source", "train1_a")
        if source == "train1_a":
            return config.train1_dir_a
        elif source == "train2_b":
            return config.train2_dir_b
        
        # This should never happen in proper usage - no fallback for test data
        raise ValueError(f"Cannot resolve image directory: img_dir={self.img_dir}, source={source}")

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_name = row.get("Image_name") or row.get("Image_Name")
        img_dir = self._resolve_img_dir(row)
        img_path = os.path.join(img_dir, img_name)
        
        # Load and preprocess image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        
        # Convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        img = self.tf(img)
        
        if self.is_test:
            return img
        
        labels = row[config.label_columns].values.astype(np.float32)
        return img, torch.tensor(labels)


def safe_create_model(model_name: str, num_classes: int, config: Config, for_inference: bool = False, dropout_rate: float = 0.3, **kwargs):
    """Create model with consistent initialization across all ranks."""
    
    # Set deterministic behavior for model creation
    torch.manual_seed(42)  # Ensure consistent model creation across ranks
    
    try:
        if model_name == "eva_x_base_patch16":
            model = eva_x_base_patch16(pretrained=False)
            # Skip custom weights loading for stacking - we only need the architecture
            print("[EVA-X] Creating model for stacking - using random initialization")
            # Always wrap the classifier head in nn.Sequential for consistency
            if hasattr(model, 'head'):
                in_features = model.head.in_features
                model.head = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(in_features, num_classes))
            elif hasattr(model, 'classifier'):
                in_features = model.classifier.in_features
                model.classifier = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(in_features, num_classes))
            else:
                # Find the last linear layer and replace it
                last_linear_name = None
                for name, module in model.named_modules():
                    if isinstance(module, nn.Linear):
                        last_linear_name = name
                if last_linear_name:
                    parent_name = '.'.join(last_linear_name.split('.')[:-1])
                    layer_name = last_linear_name.split('.')[-1]
                    parent_module = model
                    for part in parent_name.split('.'):
                        if part:
                            parent_module = getattr(parent_module, part)
                    old_layer = getattr(parent_module, layer_name)
                    new_layer = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(old_layer.in_features, num_classes))
                    setattr(parent_module, layer_name, new_layer)
            return model
        # For timm models, use the library's built-in classifier head (keeps global pooling & pre_logits semantics)
        try:
            model = timm.create_model(model_name, pretrained=True, num_classes=num_classes, drop_rate=dropout_rate)
            return model
        except Exception as pretrained_error:
            if "No pretrained weights exist" in str(pretrained_error):
                print(f"[safe_create_model] No pretrained weights for {model_name}, using random initialization")
                model = timm.create_model(model_name, pretrained=False, num_classes=num_classes, drop_rate=dropout_rate)
                return model
            else:
                raise pretrained_error
    except Exception as e:
        print(f"[safe_create_model] Warning: {e}")
        available = timm.list_models()
        fallback = None
        if model_name.startswith("swinv2"):
            for cand in ["swinv2_base_window12_192", "swinv2_small_window8_256", "swinv2_tiny_window8_256"]:
                if cand in available:
                    try:
                        model = timm.create_model(cand, pretrained=True, num_classes=num_classes, drop_rate=dropout_rate)
                        return model
                    except Exception:
                        try:
                            print(f"[safe_create_model] Using {cand} without pretrained weights")
                            model = timm.create_model(cand, pretrained=False, num_classes=num_classes, drop_rate=dropout_rate)
                            return model
                        except Exception:
                            continue
                    break
        elif model_name.startswith("convnextv2"):
            for cand in ["convnextv2_base", "convnext_small", "convnextv2_tiny"]:
                if cand in available:
                    try:
                        model = timm.create_model(cand, pretrained=True, num_classes=num_classes, drop_rate=dropout_rate)
                        return model
                    except Exception:
                        try:
                            print(f"[safe_create_model] Using {cand} without pretrained weights")
                            model = timm.create_model(cand, pretrained=False, num_classes=num_classes, drop_rate=dropout_rate)
                            return model
                        except Exception:
                            continue
                    break
        elif model_name.startswith("eva"):
            for cand in ["eva02_base_patch14_224", "eva02_small_patch14_224", "eva_large_patch14_196"]:
                if cand in available:
                    try:
                        model = timm.create_model(cand, pretrained=True, num_classes=0)
                        num_features = model.num_features
                        classifier_head = nn.Sequential(
                            nn.Dropout(dropout_rate),
                            nn.Linear(num_features, num_classes)
                        )
                        
                        # Handle different classifier attribute names
                        if hasattr(model, 'head'):
                            model.head = classifier_head
                        elif hasattr(model, 'classifier'):
                            model.classifier = classifier_head
                        elif hasattr(model, 'fc'):
                            model.fc = classifier_head
                        else:
                            model.classifier = classifier_head
                            
                        return model
                    except Exception:
                        try:
                            print(f"[safe_create_model] Using {cand} without pretrained weights")
                            model = timm.create_model(cand, pretrained=False, num_classes=0)
                            num_features = model.num_features
                            classifier_head = nn.Sequential(
                                nn.Dropout(dropout_rate),
                                nn.Linear(num_features, num_classes)
                            )
                            
                            # Handle different classifier attribute names
                            if hasattr(model, 'head'):
                                model.head = classifier_head
                            elif hasattr(model, 'classifier'):
                                model.classifier = classifier_head
                            elif hasattr(model, 'fc'):
                                model.fc = classifier_head
                            else:
                                model.classifier = classifier_head
                                
                            return model
                        except Exception:
                            continue
                    break
        fallback = "resnet50"
        print(f"[safe_create_model] Using final fallback: {fallback}")
        model = timm.create_model(fallback, pretrained=True, num_classes=num_classes, drop_rate=dropout_rate)
        return model


def _get_linear_from_head(head: nn.Module) -> Optional[nn.Linear]:
    """Try to extract the final nn.Linear layer from a classifier head module."""
    if isinstance(head, nn.Linear):
        return head
    if isinstance(head, nn.Sequential):
        # find last Linear in the sequential
        for m in reversed(head):
            if isinstance(m, nn.Linear):
                return m
    # some models wrap head differently, try generic search
    linear_layer = None
    for m in head.modules():
        if isinstance(m, nn.Linear):
            linear_layer = m
    return linear_layer


def _ensure_classifier_head(model: nn.Module, num_classes: int, dropout_rate: float) -> None:
    """Ensure the model's classifier head expects the correct feature dimension.

    If a mismatch is detected (e.g., Linear in_features not equal to model.num_features), rebuild the head.
    """
    num_features = getattr(model, "num_features", None)
    head_attr = None
    for attr in ("head", "classifier", "fc"):
        if hasattr(model, attr):
            head_attr = attr
            break
    if head_attr is None or num_features is None:
        return
    head = getattr(model, head_attr)
    lin = _get_linear_from_head(head)
    if lin is None or lin.in_features == num_features:
        return
    # Rebuild with correct shape
    new_head = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(num_features, num_classes)
    )
    setattr(model, head_attr, new_head)


def _load_state_dict_safely(model: nn.Module, state_dict: Dict[str, torch.Tensor], ignore_classifier: bool = True) -> Tuple[int, int, int]:
    """Load a state_dict into model while skipping keys with mismatched shapes.
    
    Returns:
        (loaded_count, skipped_mismatched_count, skipped_classifier_count)
    """
    new_sd = {}
    loaded = 0
    skipped_mismatch = 0 
    skipped_cls = 0
    
    for key, value in state_dict.items():
        if key in model.state_dict():
            if model.state_dict()[key].shape == value.shape:
                new_sd[key] = value
                loaded += 1
            else:
                if ignore_classifier and any(x in key for x in ("head", "classifier", "fc")):
                    skipped_cls += 1
                else:
                    skipped_mismatch += 1
    
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    return loaded, skipped_mismatch, skipped_cls


def load_combined_training_data():
    """Load and combine training data from Division A and B."""
    combined_dfs = []
    
    # Division A - train1
    if os.path.exists(config.train1_csv_a):
        df1_a = pd.read_csv(config.train1_csv_a)
        df1_a["source"] = "train1_a"
        combined_dfs.append(df1_a)
        print(f"Loaded {len(df1_a)} samples from Division A train1")
    else:
        print("Division A train1.csv not found")
    
    # Division B - train2
    if os.path.exists(config.train2_csv_b):
        df2_b = pd.read_csv(config.train2_csv_b)
        df2_b["source"] = "train2_b"
        combined_dfs.append(df2_b)
        print(f"Loaded {len(df2_b)} samples from Division B train2")
    else:
        print("Division B train2.csv not found")
    
    if not combined_dfs:
        raise ValueError("No training data found! Check your data paths.")
    
    combined_df = pd.concat(combined_dfs, ignore_index=True)
    print(f"Total combined dataset: {len(combined_df)} samples")
    
    return combined_df


def load_single_training_data(division: str):
    """Load training data from a single division (A or B)."""
    if division.upper() == "A":
        if os.path.exists(config.train1_csv_a):
            df = pd.read_csv(config.train1_csv_a)
            df["source"] = "train1_a"
            print(f"Loaded {len(df)} samples from Division A train1")
            return df
        else:
            raise ValueError("Division A train1.csv not found")
    elif division.upper() == "B":
        if os.path.exists(config.train2_csv_b):
            df = pd.read_csv(config.train2_csv_b)
            df["source"] = "train2_b"
            print(f"Loaded {len(df)} samples from Division B train2")
            return df
        else:
            raise ValueError("Division B train2.csv not found")
    else:
        raise ValueError("Unknown division: choose 'A' or 'B'")


def get_model_paths(model_key: str, fold: int, checkpoint_dir: str) -> Tuple[str, str]:
    """Get paths for model weights and metadata."""
    best_path = os.path.join(checkpoint_dir, f"best_model_{model_key}_fold{fold}.pth")
    meta_path = os.path.join(checkpoint_dir, f"meta_{model_key}_fold{fold}.json")
    return best_path, meta_path


@torch.no_grad()
def tta_predict_single_model(model: nn.Module, dataloader: DataLoader, 
                           device: torch.device, rounds: int = 5) -> np.ndarray:
    """TTA prediction for a single model."""
    model.eval()
    transforms_list = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: F.pad(x, (4, 4, 4, 4), mode="reflect")[:, :, 4:-4, 4:-4],
        lambda x: F.pad(x, (0, 8, 0, 8), mode="reflect")[:, :, :-8, :-8],
        lambda x: F.pad(x, (8, 0, 8, 0), mode="reflect")[:, :, 8:, 8:],
    ]
    transforms_use = transforms_list[:min(rounds, len(transforms_list))]
    
    all_rounds = []
    for i, tfm in enumerate(transforms_use):
        round_preds = []
        pbar = tqdm(dataloader, desc=f"TTA {i+1}/{len(transforms_use)}")
        for batch in pbar:
            if isinstance(batch, (list, tuple)):
                images = batch[0]  # Handle both test and validation data
            else:
                images = batch
            images = images.to(device, non_blocking=True)
            aug = tfm(images)
            with autocast():
                out = model(aug)
            round_preds.append(torch.sigmoid(out).cpu().numpy())
        all_rounds.append(np.vstack(round_preds))
    
    return np.mean(all_rounds, axis=0)


def generate_oof_predictions(combined_df: pd.DataFrame, model_keys: List[str], 
                           checkpoint_dir: str, args) -> Dict[str, np.ndarray]:
    """Generate Out-of-Fold predictions for all models."""
    print("\n" + "="*60)
    print("GENERATING OUT-OF-FOLD PREDICTIONS")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_samples = len(combined_df)
    n_classes = len(config.label_columns)
    
    # Initialize OOF prediction arrays for each model
    oof_predictions = {}
    for model_key in model_keys:
        oof_predictions[model_key] = np.zeros((n_samples, n_classes), dtype=np.float32)
    
    # Model name mapping
    model_name_map = {
        "swin": config.swin_model_name,
        "convnext": config.convnext_model_name,
        "eva": config.eva_model_name
    }
    
    # Recreate the exact same folds used in training
    skf = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.seed)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(combined_df, combined_df["No Finding"])):
        print(f"\nProcessing Fold {fold}...")
        print(f"Validation indices: {len(val_idx)} samples")
        
        val_df = combined_df.iloc[val_idx].reset_index(drop=True)
        
        # Process each model for this fold
        for model_key in model_keys:
            model_name = model_name_map[model_key]
            best_path, meta_path = get_model_paths(model_key, fold, checkpoint_dir)
            
            if not os.path.exists(best_path):
                print(f"Warning: Model weights not found for {model_key}_fold{fold}")
                continue
            
            print(f"Loading {model_key}_fold{fold}: {best_path}")
            
            # Get model-specific image size
            model_img_size = get_model_image_size(model_key, config)
            
            # Create model-specific validation dataset with correct image size
            val_dataset_model = ChestXRayDataset(
                val_df, None, img_size=model_img_size,
                is_train=False, preprocessed=args.preprocessed
            )
            val_loader_model = DataLoader(
                val_dataset_model,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=args.pin_memory,
            )
            
            # Load model for OOF prediction (skip custom weights, use strict loading)
            model = safe_create_model(model_name, num_classes=n_classes, config=config, for_inference=True).to(device)
            state_dict = torch.load(best_path, map_location="cpu")
            # Try strict load first; if fails (e.g., head mismatch), fall back to safe load
            try:
                missing, unexpected = model.load_state_dict(state_dict, strict=True)
                print(f"[{model_key}_fold{fold}] Strict load OK. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
            except Exception as e:
                print(f"[{model_key}_fold{fold}] Strict load failed: {e}. Falling back to safe load.")
                loaded, skipped_mismatch, skipped_cls = _load_state_dict_safely(model, state_dict, ignore_classifier=False)
                print(f"[{model_key}_fold{fold}] Loaded {loaded} keys, skipped mismatched: {skipped_mismatch}, skipped classifier: {skipped_cls}")
            _ensure_classifier_head(model, num_classes=n_classes, dropout_rate=0.0)
            model.eval()
            
            # Generate predictions with TTA using model-specific data loader
            tta_rounds = 1 if args.no_tta else args.tta_rounds
            fold_preds = tta_predict_single_model(model, val_loader_model, device, tta_rounds)
            
            # Store predictions in the correct positions
            oof_predictions[model_key][val_idx] = fold_preds
            
            # Clean up
            del model, val_dataset_model, val_loader_model
            torch.cuda.empty_cache()
            gc.collect()
    
    print("\nOOF prediction generation completed!")
    
    # Save OOF predictions
    oof_dir = os.path.join(args.output_dir, "oof_predictions")
    os.makedirs(oof_dir, exist_ok=True)
    
    for model_key in model_keys:
        oof_path = os.path.join(oof_dir, f"oof_predictions_{model_key}.npy")
        np.save(oof_path, oof_predictions[model_key])
        print(f"Saved OOF predictions for {model_key}: {oof_path}")
    
    return oof_predictions

def create_lightgbm_objective(X_train: np.ndarray, y_train: np.ndarray, 
                             X_val: np.ndarray, y_val: np.ndarray, 
                             class_name: str, trial_timeout: int = 300):
    """Create Optuna objective function for LightGBM hyperparameter tuning."""
    
    def objective(trial):
        try:
            # Suggest hyperparameters
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 10, 300),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'verbose': -1,
                'random_state': config.seed,
                'force_row_wise': True,
            }
            
            # Create datasets
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            # Train with early stopping
            model = lgb.train(
                params,
                train_data,
                num_boost_round=1000,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(50),
                    lgb.log_evaluation(0)
                ]
            )
            
            # Predict and calculate AUC
            y_pred = model.predict(X_val, num_iteration=model.best_iteration)
            auc_score = roc_auc_score(y_val, y_pred)
            
            return auc_score
            
        except Exception as e:
            print(f"Trial failed for {class_name}: {e}")
            return 0.5  # Return baseline AUC for failed trials
    
    return objective


def optimize_lightgbm_params(X_meta: np.ndarray, y_labels: np.ndarray, 
                            label_names: List[str], n_trials: int = 100, 
                            timeout: int = 1800) -> Dict[str, Dict]:
    """Optimize LightGBM hyperparameters using Optuna for each class."""
    print(f"Starting Optuna hyperparameter optimization with {n_trials} trials (timeout: {timeout}s)...")
    
    # Split data for validation
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train_all, y_val_all = train_test_split(
        X_meta, y_labels, test_size=0.2, random_state=config.seed, stratify=y_labels[:, 0]
    )
    
    optimized_params = {}
    
    for i, label in enumerate(label_names):
        print(f"\nOptimizing hyperparameters for {label}...")
        
        y_train = y_train_all[:, i]
        y_val = y_val_all[:, i]
        
        # Skip if class is too imbalanced (less than 2 samples of minority class)
        if min(np.sum(y_train), np.sum(y_val)) < 2:
            print(f"Skipping {label} due to insufficient positive samples")
            optimized_params[label] = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'random_state': config.seed
            }
            continue
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            study_name=f"lightgbm_{label}",
            sampler=optuna.samplers.TPESampler(seed=config.seed)
        )
        
        # Create objective function
        objective_func = create_lightgbm_objective(X_train, y_train, X_val, y_val, label)
        
        # Optimize
        try:
            study.optimize(
                objective_func, 
                n_trials=n_trials, 
                timeout=timeout // len(label_names),  # Distribute timeout across labels
                show_progress_bar=True
            )
            
            # Get best parameters
            best_params = study.best_params.copy()
            best_params.update({
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbose': -1,
                'random_state': config.seed,
                'force_row_wise': True,
            })
            
            optimized_params[label] = best_params
            print(f"Best AUC for {label}: {study.best_value:.4f}")
            print(f"Best params for {label}: {study.best_params}")
            
        except Exception as e:
            print(f"Optimization failed for {label}: {e}")
            # Use default parameters as fallback
            optimized_params[label] = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'random_state': config.seed
            }
    
    print("\nHyperparameter optimization completed!")
    return optimized_params


def create_meta_model(meta_model_type: str, n_classes: int, **kwargs):
    """Create meta-model for stacking."""
    if meta_model_type == "logistic":
        # Multi-output logistic regression
        return LogisticRegression(
            max_iter=1000,
            random_state=config.seed,
            class_weight='balanced'
        )
    elif meta_model_type == "lightgbm" and _HAS_LIGHTGBM:
        # LightGBM for each label (will be handled separately)
        return "lightgbm"
    elif meta_model_type == "mlp":
        # Multi-layer perceptron
        return MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=500,
            random_state=config.seed,
            early_stopping=True,
            validation_fraction=0.1
        )
    else:
        print(f"Unknown meta-model type: {meta_model_type}, falling back to logistic regression")
        return LogisticRegression(max_iter=1000, random_state=config.seed)


def train_stacking_models(oof_predictions: Dict[str, np.ndarray], 
                         true_labels: np.ndarray, 
                         meta_model_type: str, 
                         use_optuna: bool = False,
                         optuna_trials: int = 100,
                         optuna_timeout: int = 1800) -> Dict[str, Union[object, Dict]]:
    """Train stacking meta-models."""
    print("\n" + "="*60)
    print("TRAINING STACKING META-MODELS")
    print("="*60)
    
    # Combine OOF predictions from all models as features
    model_keys = list(oof_predictions.keys())
    n_classes = len(config.label_columns)
    
    # Stack predictions horizontally: [model1_preds, model2_preds, model3_preds]
    X_meta = np.hstack([oof_predictions[key] for key in model_keys])
    print(f"Meta-features shape: {X_meta.shape}")
    print(f"Model order: {model_keys}")
    
    meta_models = {}
    
    if meta_model_type == "lightgbm" and _HAS_LIGHTGBM:
        print("Training LightGBM meta-models (one per class)...")
        
        # Optimize hyperparameters if requested
        if use_optuna and _HAS_OPTUNA:
            print("Using Optuna for hyperparameter optimization...")
            optimized_params_dict = optimize_lightgbm_params(
                X_meta, true_labels, config.label_columns, 
                optuna_trials, optuna_timeout
            )
        else:
            if use_optuna and not _HAS_OPTUNA:
                print("Warning: Optuna requested but not available. Using default parameters.")
            
            # Default parameters for all labels
            default_params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'random_state': config.seed
            }
            optimized_params_dict = {label: default_params.copy() for label in config.label_columns}
        
        # Train models with optimized/default parameters
        for i, label in enumerate(config.label_columns):
            print(f"Training meta-model for {label}...")
            
            params = optimized_params_dict[label]
            
            # Create dataset
            train_data = lgb.Dataset(X_meta, label=true_labels[:, i])
            
            # Train model with early stopping
            model = lgb.train(
                params,
                train_data,
                num_boost_round=1000,
                valid_sets=[train_data],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            
            meta_models[label] = model
    
    else:
        # Sklearn-based meta-models
        print(f"Training {meta_model_type} meta-model...")
        
        if meta_model_type == "logistic":
            # Train separate model for each class
            for i, label in enumerate(config.label_columns):
                print(f"Training meta-model for {label}...")
                model = LogisticRegression(
                    max_iter=1000,
                    random_state=config.seed,
                    class_weight='balanced'
                )
                model.fit(X_meta, true_labels[:, i])
                meta_models[label] = model
        
        elif meta_model_type == "mlp":
            # Train separate model for each class
            for i, label in enumerate(config.label_columns):
                print(f"Training meta-model for {label}...")
                model = MLPClassifier(
                    hidden_layer_sizes=(100, 50),
                    max_iter=500,
                    random_state=config.seed,
                    early_stopping=True,
                    validation_fraction=0.1
                )
                model.fit(X_meta, true_labels[:, i])
                meta_models[label] = model
    
    print("Meta-model training completed!")
    return meta_models, model_keys


def load_test_models(model_keys: List[str], checkpoint_dir: str, device: torch.device) -> Dict[str, nn.Module]:
    """Load all fold models for test inference."""
    models = {}
    model_name_map = {
        "swin": config.swin_model_name,
        "convnext": config.convnext_model_name,
        "eva": config.eva_model_name
    }
    
    for fold in range(config.n_folds):
        for model_key in model_keys:
            model_name = model_name_map[model_key]
            fold_model_key = f"{model_key}_fold{fold}"
            
            best_path, _ = get_model_paths(model_key, fold, checkpoint_dir)
            
            if os.path.exists(best_path):
                print(f"Loading {fold_model_key}: {best_path}")
                
                # Create model with SAME initialization as training
                model = safe_create_model(model_name, num_classes=len(config.label_columns), config=config, for_inference=True).to(device)
                state_dict = torch.load(best_path, map_location="cpu")
                # Try strict load first; if fails (e.g., head mismatch), fall back to safe load
                try:
                    missing, unexpected = model.load_state_dict(state_dict, strict=True)
                    print(f"[{fold_model_key}] Strict load OK. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
                except Exception as e:
                    print(f"[{fold_model_key}] Strict load failed: {e}. Falling back to safe load.")
                    loaded, skipped_mismatch, skipped_cls = _load_state_dict_safely(model, state_dict, ignore_classifier=False)
                    print(f"[{fold_model_key}] Loaded {loaded} keys, skipped mismatched: {skipped_mismatch}, skipped classifier: {skipped_cls}")
                _ensure_classifier_head(model, num_classes=len(config.label_columns), dropout_rate=0.0)
                model.eval()
                
                models[fold_model_key] = model
            else:
                print(f"Warning: Missing weights for {fold_model_key}")
    
    return models


@torch.no_grad()
def generate_test_predictions(models: Dict[str, nn.Module], submission_df: pd.DataFrame, 
                            test_dir: str, device: torch.device, model_keys: List[str], 
                            args, config: Config) -> Dict[str, np.ndarray]:
    """Generate test predictions for each model type, handling different image sizes."""
    print("Generating test predictions...")
    
    # Initialize prediction storage
    test_predictions = {key: [] for key in model_keys}
    
    # TTA transforms
    transforms_list = [
        lambda x: x,
        lambda x: torch.flip(x, dims=[3]),
        lambda x: F.pad(x, (4, 4, 4, 4), mode="reflect")[:, :, 4:-4, 4:-4],
        lambda x: F.pad(x, (0, 8, 0, 8), mode="reflect")[:, :, :-8, :-8],
        lambda x: F.pad(x, (8, 0, 8, 0), mode="reflect")[:, :, 8:, 8:],
    ]
    tta_rounds = 1 if args.no_tta else args.tta_rounds
    transforms_use = transforms_list[:min(tta_rounds, len(transforms_list))]
    
    # Group models by image size (like in original script)
    models_by_size = {}
    for fold_model_key, model in models.items():
        # Extract base model key (remove fold suffix)
        base_model_key = fold_model_key.split('_fold')[0]
        img_size = get_model_image_size(base_model_key, config)
        if img_size not in models_by_size:
            models_by_size[img_size] = {}
        models_by_size[img_size][fold_model_key] = model
    
    # Run inference for each image size group
    all_size_predictions = {}
    for img_size, size_models in models_by_size.items():
        print(f"Running inference at {img_size}x{img_size} for models: {list(size_models.keys())}")
        
        # Create dataset for this image size
        test_dataset = ChestXRayDataset(
            submission_df, test_dir, img_size=img_size,
            is_train=False, is_test=True, preprocessed=args.preprocessed
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )
        
        # Collect models by type for this size
        size_models_by_type = {key: [] for key in model_keys}
        for fold_model_key, model in size_models.items():
            base_model_key = fold_model_key.split('_fold')[0]
            if base_model_key in model_keys:
                size_models_by_type[base_model_key].append(model)
        
        # Generate predictions for each model type at this size
        for model_key in model_keys:
            model_list = size_models_by_type[model_key]
            
            if not model_list:
                continue  # This model type doesn't use this image size
                
            print(f"Processing {model_key} models at {img_size}x{img_size}...")
            
            # Average across TTA rounds and folds
            all_tta_preds = []
            
            for tta_idx, tfm in enumerate(transforms_use):
                fold_preds = []
                
                for batch in tqdm(test_loader, desc=f"{model_key} TTA {tta_idx+1}/{len(transforms_use)}"):
                    images = batch.to(device, non_blocking=True)
                    aug = tfm(images)
                    
                    # Average predictions across folds for this model type
                    batch_pred_sum = None
                    for model in model_list:
                        with autocast():
                            out = model(aug)
                        pred = torch.sigmoid(out)
                        if batch_pred_sum is None:
                            batch_pred_sum = pred
                        else:
                            batch_pred_sum += pred
                    
                    batch_pred_avg = batch_pred_sum / len(model_list)
                    fold_preds.append(batch_pred_avg.cpu().numpy())
                
                all_tta_preds.append(np.vstack(fold_preds))
            
            # Average across TTA rounds
            final_preds = np.mean(all_tta_preds, axis=0)
            test_predictions[model_key] = final_preds
        
        # Clean up this size's data loader
        del test_dataset, test_loader
        torch.cuda.empty_cache()
    
    return test_predictions


def apply_stacking(test_predictions: Dict[str, np.ndarray], 
                  meta_models: Dict[str, Union[object, Dict]], 
                  model_keys: List[str],
                  meta_model_type: str) -> np.ndarray:
    """Apply stacking meta-models to test predictions."""
    print("Applying stacking meta-models...")
    
    # Combine test predictions as features (same order as training)
    X_meta = np.hstack([test_predictions[key] for key in model_keys])
    
    n_samples = X_meta.shape[0]
    n_classes = len(config.label_columns)
    stacked_predictions = np.zeros((n_samples, n_classes))
    
    for i, label in enumerate(config.label_columns):
        meta_model = meta_models[label]
        
        if meta_model_type == "lightgbm" and _HAS_LIGHTGBM:
            # LightGBM prediction
            stacked_predictions[:, i] = meta_model.predict(X_meta, num_iteration=meta_model.best_iteration)
        else:
            # Sklearn prediction
            stacked_predictions[:, i] = meta_model.predict_proba(X_meta)[:, 1]
    
    return stacked_predictions


def run_inference(test_dir: str, submission_path: str, model_keys: List[str],
                 meta_models: Optional[Dict], checkpoint_dir: str, args, division_name: str):
    """Run complete inference pipeline."""
    print(f"\n{'='*60}")
    print(f"INFERENCE FOR {division_name.upper()}")
    print(f"{'='*60}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load test data
    submission_df = pd.read_csv(submission_path)
    
    # Load all models
    models = load_test_models(model_keys, checkpoint_dir, device)
    
    if not models:
        raise ValueError("No trained models found!")
    
    # Generate test predictions (handles different image sizes internally)
    test_predictions = generate_test_predictions(
        models, submission_df, test_dir, device, model_keys, args, config
    )
    
    # Apply stacking if enabled
    if args.use_stacking and meta_models:
        final_predictions = apply_stacking(
            test_predictions, meta_models, model_keys, args.meta_model_type
        )
        method_suffix = f"stacked_{args.meta_model_type}"
    else:
        # Simple averaging
        final_predictions = np.mean([test_predictions[key] for key in model_keys], axis=0)
        method_suffix = "averaged"
    
    # Save probability predictions (main submission for competition)
    submission_df[config.label_columns] = final_predictions[:len(submission_df)]
    
    output_path = os.path.join(
        args.submission_dir, 
        f"submission_{division_name.lower()}_{method_suffix}.csv"
    )
    submission_df.to_csv(output_path, index=False)
    print(f"Saved probability submission: {output_path}")
    
    # Print prediction statistics
    print(f"\nPrediction statistics for {division_name}:")
    for col in config.label_columns:
        mean_pred = submission_df[col].mean()
        std_pred = submission_df[col].std()
        print(f"  {col}: mean={mean_pred:.4f}, std={std_pred:.4f}")
    
    # Clean up models
    for model in models.values():
        del model
    torch.cuda.empty_cache()
    gc.collect()


def main():
    """Main execution function."""
    set_seed(config.seed)
    args = parse_args()
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.submission_dir, exist_ok=True)
    
    print("="*80)
    print("3-MODEL STACKING ENSEMBLE")
    print("="*80)
    print(f"Division: {args.division}")
    print(f"Techniques enabled:")
    print(f"  - Stacking: {args.use_stacking}")
    if args.use_stacking:
        print(f"  - Meta-model type: {args.meta_model_type}")
        if args.meta_model_type == "lightgbm" and args.use_optuna:
            print(f"  - Optuna optimization: {args.use_optuna}")
            print(f"  - Optuna trials: {args.optuna_trials}")
            print(f"  - Optuna timeout: {args.optuna_timeout}s")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Determine model combination
    if args.model_combination == "all":
        model_keys = ["swin", "convnext", "eva"]
    elif args.model_combination == "swin_convnext":
        model_keys = ["swin", "convnext"]
    elif args.model_combination == "custom" and args.custom_models:
        model_keys = args.custom_models
    else:
        model_keys = ["swin", "convnext", "eva"]  # Default
    
    print(f"Using models: {model_keys}")
    
    # Load training data based on division selection
    if args.division.lower() == "both":
        print("\nLoading combined training data from both divisions...")
        combined_df = load_combined_training_data()
    else:
        print(f"\nLoading training data from Division {args.division}...")
        combined_df = load_single_training_data(args.division)
    
    true_labels = combined_df[config.label_columns].values.astype(np.float32)
    
    # Generate or load OOF predictions
    oof_dir = os.path.join(args.output_dir, "oof_predictions")
    oof_predictions = {}
    
    # Check if OOF predictions already exist
    oof_files_exist = all(
        os.path.exists(os.path.join(oof_dir, f"oof_predictions_{key}.npy"))
        for key in model_keys
    )
    
    if oof_files_exist:
        print("Loading existing OOF predictions...")
        for key in model_keys:
            oof_path = os.path.join(oof_dir, f"oof_predictions_{key}.npy")
            oof_predictions[key] = np.load(oof_path)
            print(f"Loaded OOF predictions for {key}: {oof_path}")
    else:
        print("Generating new OOF predictions...")
        oof_predictions = generate_oof_predictions(
            combined_df, model_keys, args.checkpoint_dir, args
        )
    
    # Initialize results
    meta_models = None
    
    # Train stacking meta-models
    if args.use_stacking:
        meta_models, model_order = train_stacking_models(
            oof_predictions, true_labels, args.meta_model_type,
            use_optuna=args.use_optuna,
            optuna_trials=args.optuna_trials,
            optuna_timeout=args.optuna_timeout
        )
        
        # Save meta-models
        meta_model_dir = os.path.join(args.output_dir, "meta_models")
        os.makedirs(meta_model_dir, exist_ok=True)
        
        if args.meta_model_type == "lightgbm" and _HAS_LIGHTGBM:
            for label, model in meta_models.items():
                model_path = os.path.join(meta_model_dir, f"meta_model_{label}.txt")
                model.save_model(model_path)
            
            # Save hyperparameters if Optuna was used
            if args.use_optuna and _HAS_OPTUNA:
                params_path = os.path.join(meta_model_dir, "optuna_optimized_params.json")
                # Extract parameters from models for saving
                params_dict = {}
                for label, model in meta_models.items():
                    # Get model parameters (this is a simplified extraction)
                    model_params = {
                        'num_leaves': model.params.get('num_leaves', 31),
                        'learning_rate': model.params.get('learning_rate', 0.05),
                        'feature_fraction': model.params.get('feature_fraction', 0.9),
                        'bagging_fraction': model.params.get('bagging_fraction', 0.8),
                        'bagging_freq': model.params.get('bagging_freq', 5),
                        'min_child_samples': model.params.get('min_child_samples', 20),
                        'reg_alpha': model.params.get('reg_alpha', 0.0),
                        'reg_lambda': model.params.get('reg_lambda', 0.0),
                    }
                    params_dict[label] = model_params
                
                with open(params_path, 'w') as f:
                    json.dump(params_dict, f, indent=2)
                print(f"Saved optimized hyperparameters: {params_path}")
        else:
            import pickle
            meta_model_path = os.path.join(meta_model_dir, f"meta_models_{args.meta_model_type}.pkl")
            with open(meta_model_path, "wb") as f:
                pickle.dump({"models": meta_models, "model_order": model_order}, f)
            print(f"Saved meta-models: {meta_model_path}")
    
    # Run inference on test sets based on division selection
    division = args.division.lower()
    test_set = args.test_set.lower()
    
    # Handle division-specific inference
    if division == "a":
        # Division A mode: only use test1
        if test_set in ["test1", "both"] and os.path.exists(config.test1_dir_a):
            run_inference(
                config.test1_dir_a, config.submission1_csv_a, model_keys,
                meta_models, args.checkpoint_dir,
                args, "division_a"
            )
        else:
            print(f"[WARN] Division A test1 directory not found or test_set={test_set} doesn't include test1.")
    elif division == "b":
        # Division B mode: only use test2
        if test_set in ["test2", "both"] and os.path.exists(config.test2_dir_b):
            run_inference(
                config.test2_dir_b, config.submission2_csv_b, model_keys,
                meta_models, args.checkpoint_dir,
                args, "division_b"
            )
        else:
            print(f"[WARN] Division B test2 directory not found or test_set={test_set} doesn't include test2.")
    else:
        # Both divisions mode: use both test sets as before
        if test_set in ["test1", "both"] and os.path.exists(config.test1_dir_a):
            run_inference(
                config.test1_dir_a, config.submission1_csv_a, model_keys,
                meta_models, args.checkpoint_dir,
                args, "division_a"
            )
        
        if test_set in ["test2", "both"] and os.path.exists(config.test2_dir_b):
            run_inference(
                config.test2_dir_b, config.submission2_csv_b, model_keys,
                meta_models, args.checkpoint_dir,
                args, "division_b"
            )
    
    print("\n" + "="*80)
    print("STACKING ENSEMBLE COMPLETE!")
    print("="*80)
    print("Generated submissions with advanced ensemble techniques:")
    if args.use_stacking:
        print(f"  ✓ Stacking with {args.meta_model_type} meta-models")
    print(f"Results saved in: {args.submission_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()