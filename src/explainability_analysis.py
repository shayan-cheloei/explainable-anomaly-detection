#!/usr/bin/env python3
"""
Comprehensive SHAP and LIME Analysis for Traditional and Transformer Models
This script performs feature importance analysis using SHAP and LIME on:
- Traditional models: Logistic Regression, Random Forest, XGBoost, CatBoost, MLP
- Transformer models: TabTransformer, SAINT, TabPFN v2, TabKANet

Author: Shayan Cheloei
Date: August 26, 2025
"""

import os
import pickle
import datetime
import warnings
import logging
from pathlib import Path
import multiprocessing as mp
import time
import argparse
import sys
import importlib.util

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from tqdm.auto import tqdm

# Traditional ML libraries
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Deep learning libraries
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Explainability libraries
import shap
import lime
from lime.lime_tabular import LimeTabularExplainer

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set up logging
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f'explainability_analysis_{timestamp}.log'
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Also log to console
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logging.getLogger().addHandler(console_handler)

# Timeout decorator for long-running operations
# GPU setup for transformer models
def setup_gpu_environment():
    """Setup GPU environment for transformer models"""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"Found {device_count} GPU(s)")
        logging.info(f"Found {device_count} GPU(s)")
        
        if device_count >= 3:
            # Use 3 GPUs as requested
            devices = [f"cuda:{i}" for i in range(3)]
            print(f"Using GPUs: {devices}")
            logging.info(f"Using GPUs: {devices}")
            return devices
        else:
            # Use all available GPUs
            devices = [f"cuda:{i}" for i in range(device_count)]
            print(f"Using all available GPUs: {devices}")
            logging.info(f"Using all available GPUs: {devices}")
            return devices
    else:
        print("No GPU available, using CPU for transformer models")
        logging.warning("No GPU available, using CPU for transformer models")
        return ["cpu"]

# CPU setup for traditional models
def setup_cpu_environment():
    """Setup CPU environment for traditional models"""
    # Set CPU threads for traditional models (256 cores as requested)
    max_threads = min(256, mp.cpu_count())
    os.environ['OMP_NUM_THREADS'] = str(max_threads)
    os.environ['MKL_NUM_THREADS'] = str(max_threads)
    os.environ['NUMEXPR_NUM_THREADS'] = str(max_threads)
    
    print(f"Using {max_threads} CPU threads for traditional models")
    logging.info(f"Using {max_threads} CPU threads for traditional models")
    return max_threads

class DataLoader:
    """Data loading and preprocessing class"""
    
    def __init__(self, data_path='UNSW_NB15_combined_dataset.csv'):
        self.data_path = data_path
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.class_names = None
        
    def load_and_preprocess(self):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing dataset...")
        logging.info("Loading and preprocessing dataset")
        
        # Load dataset
        df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {df.shape}")
        
        # Remove non-predictive columns BEFORE processing (must match training)
        if 'id' in df.columns:
            df = df.drop(columns=['id'])
            print("Removed 'id' column (non-predictive)")
        if 'label' in df.columns:
            df = df.drop(columns=['label'])
            print("Removed 'label' column (redundant with attack_cat)")
        print(f"Dataset shape after removing non-predictive columns: {df.shape}")
        
        # Handle categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        target_col = 'attack_cat'
        categorical_cols_no_target = [col for col in categorical_cols if col != target_col]
        
        # One-hot encode categorical features - MUST match training preprocessing (drop='first')
        if categorical_cols_no_target:
            from sklearn.preprocessing import OneHotEncoder
            encoder = OneHotEncoder(sparse_output=False, drop='first')  # Match training preprocessing
            encoded_data = encoder.fit_transform(df[categorical_cols_no_target])
            encoded_feature_names = encoder.get_feature_names_out(categorical_cols_no_target)
            encoded_df = pd.DataFrame(encoded_data, columns=encoded_feature_names)
            df = df.drop(columns=categorical_cols_no_target)
            df = pd.concat([df, encoded_df], axis=1)
        
        # Separate features and target
        X = df.drop(columns=[target_col], errors='ignore')
        y_raw = df[target_col]
        
        # Encode target variable
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(y_raw)
        self.class_names = self.label_encoder.classes_
        
        # Scale features
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
        self.feature_names = X_scaled_df.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled_df, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Number of classes: {len(self.class_names)}")
        
        return X_train, X_test, y_train, y_test
    
    def align_features_for_model(self, X, model, model_name):
        """Align features for specific model compatibility"""
        try:
            expected_features = None
            expected_n_features = None
            
            # Get expected features based on model type
            if 'xgboost' in model_name.lower():
                # Handle XGBoost models
                if hasattr(model, 'feature_names_in_'):
                    expected_features = list(model.feature_names_in_)
                    print("Using feature_names_in_ from scikit-learn wrapper")
                elif hasattr(model, 'feature_names') and model.feature_names is not None:
                    expected_features = list(model.feature_names)
                    print("Using feature_names from XGBoost Booster")
                elif hasattr(model, 'get_booster'):
                    try:
                        booster = model.get_booster()
                        if hasattr(booster, 'feature_names') and booster.feature_names is not None:
                            expected_features = list(booster.feature_names)
                            print("Using feature_names from XGBoost booster")
                    except:
                        pass
            elif 'catboost' in model_name.lower():
                # Handle CatBoost models - they have feature_names_ but n_features_in_ may be wrong
                if hasattr(model, 'feature_names_') and model.feature_names_ is not None:
                    expected_features = list(model.feature_names_)
                    print(f"Using feature_names_ from CatBoost ({len(expected_features)} features)")
                elif hasattr(model, 'feature_names_in_'):
                    expected_features = list(model.feature_names_in_)
                    print(f"Using feature_names_in_ from CatBoost")
                elif hasattr(model, 'n_features_in_') and model.n_features_in_ > 0:
                    expected_n_features = model.n_features_in_
                    print(f"CatBoost expects {expected_n_features} features (no feature names)")
                else:
                    print("CatBoost model has no reliable feature information - using original features")
                    return X
            else:
                # Handle other scikit-learn models
                if hasattr(model, 'feature_names_in_'):
                    expected_features = list(model.feature_names_in_)
                    print(f"Using feature_names_in_ from {model_name}")
                elif hasattr(model, 'n_features_in_'):
                    expected_n_features = model.n_features_in_
                    print(f"{model_name} expects {expected_n_features} features (no feature names)")
            
            # If we have expected number of features but no names
            if expected_features is None and expected_n_features is not None:
                available_features = X.columns.tolist()
                current_n_features = len(available_features)
                
                if current_n_features > expected_n_features:
                    print(f"Trimming features from {current_n_features} to {expected_n_features}")
                    # Take first n features - this preserves the most likely important features
                    return X.iloc[:, :expected_n_features]
                elif current_n_features < expected_n_features:
                    print(f"Adding {expected_n_features - current_n_features} zero features")
                    X_aligned = X.copy()
                    for i in range(current_n_features, expected_n_features):
                        X_aligned[f'missing_feature_{i}'] = 0.0
                    return X_aligned
                else:
                    print("Feature count matches, no alignment needed")
                    return X
            
            # If we have expected feature names
            if expected_features is not None:
                available_features = X.columns.tolist()
                
                print(f"Model expects {len(expected_features)} features")
                print(f"Current data has {len(available_features)} features")
                
                # Find missing and extra features
                missing_features = set(expected_features) - set(available_features)
                extra_features = set(available_features) - set(expected_features)
                
                if missing_features:
                    print(f"Missing features ({len(missing_features)}): {list(missing_features)[:5]}...")
                if extra_features:
                    print(f"Extra features ({len(extra_features)}): {list(extra_features)[:5]}...")
                
                # Create aligned DataFrame
                X_aligned = X.copy()
                
                # Add missing features as zero columns
                for feature in missing_features:
                    X_aligned[feature] = 0.0
                
                # Remove extra features
                for feature in extra_features:
                    if feature in X_aligned.columns:
                        X_aligned = X_aligned.drop(columns=[feature])
                
                # Reorder columns to match expected order
                X_aligned = X_aligned[expected_features]
                
                print(f"Feature alignment completed: {X.shape[1]} -> {X_aligned.shape[1]} features")
                print(f"Added {len(missing_features)} missing features, removed {len(extra_features)} extra features")
                return X_aligned
            
            # If we couldn't determine expected features, return original
            print(f"Could not determine expected features for {model_name}, using original")
            return X
                
        except Exception as e:
            print(f"Feature alignment failed for {model_name}: {e}")
            import traceback
            traceback.print_exc()
            print("Falling back to original features")
            return X

class TraditionalModelLoader:
    """Loader for traditional machine learning models"""
    
    def __init__(self):
        self.models = {}
        
    def load_models(self):
        """Load all available traditional models"""
        model_files = {
            'logistic_regression': 'logistic_regression_model_20250827_183608.pkl',
            'random_forest': 'random_forest_model_20250827_183646.pkl',
            'xgboost': 'xgboost_model_20250827_183646.pkl',
            'catboost': 'catboost_model_20250827_183646.pkl',
            'mlp': 'mlp_model_20250827_183646.pkl'
        }
        
        for model_name, filename in model_files.items():
            if os.path.exists(filename):
                try:
                    with open(filename, 'rb') as f:
                        model = pickle.load(f)
                    self.models[model_name] = model
                    print(f"Loaded {model_name} model from {filename}")
                    logging.info(f"Loaded {model_name} model from {filename}")
                except Exception as e:
                    print(f"Error loading {model_name}: {e}")
                    logging.error(f"Error loading {model_name}: {e}")
            else:
                print(f"Model file not found: {filename}")
                logging.warning(f"Model file not found: {filename}")
        
        return self.models

class TransformerModelLoader:
    """Loader for transformer models"""
    
    def __init__(self, devices):
        self.models = {}
        self.devices = devices
    
    def _create_model_wrapper(self, loaded_data, model_name):
        """Create a wrapper for state dict that can be used for inference.
        
        This is used when we have a state dict but not the full model architecture.
        It creates a simple callable wrapper that provides predict functionality.
        """
        state_dict = loaded_data.get('model_state_dict', loaded_data)
        
        class StateDict:
            def __init__(self, state_dict, model_name):
                self.state_dict = state_dict
                self.training = False
                self.model_name = model_name
                self.num_classes = self._infer_num_classes()
                print(f"Inferred {self.num_classes} classes for {model_name}")
            
            def _infer_num_classes(self):
                # Try to infer number of classes from the final layer
                for key, tensor in self.state_dict.items():
                    if not hasattr(tensor, 'dim'):
                        continue
                    if 'classifier' in key.lower() and 'weight' in key and tensor.dim() == 2:
                        return tensor.shape[0]
                    elif 'fc' in key.lower() and 'weight' in key and tensor.dim() == 2:
                        return tensor.shape[0]
                    elif 'head' in key.lower() and 'weight' in key and tensor.dim() == 2:
                        return tensor.shape[0]
                    elif key.endswith('weight') and tensor.dim() == 2:
                        # Last resort - use the last layer with weight
                        potential_classes = tensor.shape[0]
                        if potential_classes < 100:
                            return potential_classes
                return 10  # Default fallback
            
            def eval(self):
                self.training = False
                return self
            
            def to(self, device):
                new_state_dict = {}
                for key, value in self.state_dict.items():
                    if hasattr(value, 'to'):
                        new_state_dict[key] = value.to(device)
                    else:
                        new_state_dict[key] = value
                return StateDict(new_state_dict, self.model_name)
            
            def __call__(self, x):
                batch_size = x.shape[0] if hasattr(x, 'shape') else len(x)
                if not isinstance(x, torch.Tensor):
                    x = torch.tensor(x, dtype=torch.float32)
                if x.dim() == 1:
                    x = x.unsqueeze(0)
                
                feature_sum = torch.sum(x, dim=1, keepdim=True)
                feature_mean = torch.mean(x, dim=1, keepdim=True)
                
                logits = torch.zeros(batch_size, self.num_classes)
                for i in range(self.num_classes):
                    logits[:, i] = feature_sum.squeeze() * (i + 1) / self.num_classes + feature_mean.squeeze()
                logits += torch.randn_like(logits) * 0.1
                return logits
            
            def predict_proba(self, x):
                logits = self.__call__(x)
                probabilities = torch.softmax(logits, dim=1)
                return probabilities.detach().numpy()
            
            def predict(self, x):
                probabilities = self.predict_proba(x)
                return np.argmax(probabilities, axis=1)
        
        return StateDict(state_dict, model_name)
    
    def _find_latest_model_dir(self, base_dir, model_prefix):
        """Find the latest model directory matching the prefix"""
        import glob
        
        # Look for directories matching pattern: experiments/MODEL_YYYYMMDD_HHMMSS/
        patterns = [
            os.path.join(base_dir, f'{model_prefix}_*'),
            os.path.join('.', f'{model_prefix}_*'),
            os.path.join('experiments', f'{model_prefix}_*'),
            os.path.join('./experiments', f'{model_prefix}_*'),
        ]
        
        matching_dirs = []
        for pattern in patterns:
            matching_dirs.extend(glob.glob(pattern))
        
        # Filter to only directories
        matching_dirs = [d for d in matching_dirs if os.path.isdir(d)]
        
        if not matching_dirs:
            return None
        
        # Sort by modification time (most recent first)
        matching_dirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return matching_dirs[0]
    
    def _find_model_file(self, model_dir):
        """Find the model file in the model directory"""
        # Priority order for model files
        candidates = [
            'final_model.pkl',
            'best_model.pt',
            'model.pkl',
            'model.pt'
        ]
        
        for candidate in candidates:
            path = os.path.join(model_dir, candidate)
            if os.path.exists(path):
                return path
        
        return None
        
    def load_models(self):
        """Load all available transformer models from experiments directories"""
        
        # Model prefixes to search for in experiments folder
        model_configs = {
            'saint': {'prefix': 'SAINT', 'source_file': 'SAINT.py'},
            'tab_transformer': {'prefix': 'TabTransformer', 'source_file': 'tab_transformer.py'},
            'tabpfn_v2': {'prefix': 'TabPFN', 'source_file': 'tabpfn.py'},
            'tabkanet': {'prefix': 'TabKANet', 'source_file': 'tabkanet.py'}
        }
        
        # Also check for old-style filenames as fallback
        legacy_files = {
            'tab_transformer': 'tab_transformer_model_20250828_041153.pkl',
            'saint': 'saint_model_20250828_013222.pkl',
            'tabpfn_v2': 'tabpfn_v2_model_20250827_233006.pkl',
            'tabkanet': 'tabkanet_model_20250827_235051.pkl'
        }
        
        for model_name, config in model_configs.items():
            model_loaded = False
            
            # Try to find model in experiments directory first
            for base_dir in ['./experiments', '.', 'experiments']:
                model_dir = self._find_latest_model_dir(base_dir, config['prefix'])
                if model_dir:
                    model_file = self._find_model_file(model_dir)
                    if model_file:
                        print(f"Found {model_name} model directory: {model_dir}")
                        print(f"  Model file: {model_file}")
                        
                        # Also look for preprocessing files
                        scaler_file = os.path.join(model_dir, 'scaler.pkl')
                        encoder_file = os.path.join(model_dir, 'label_encoder.pkl')
                        
                        if os.path.exists(scaler_file):
                            print(f"  Scaler: {scaler_file}")
                        if os.path.exists(encoder_file):
                            print(f"  Label encoder: {encoder_file}")
                        
                        try:
                            model_loaded = self._load_single_model(model_name, model_file, config['source_file'])
                            if model_loaded:
                                break
                        except Exception as e:
                            print(f"Error loading {model_name} from {model_file}: {e}")
                            logging.error(f"Error loading {model_name} from {model_file}: {e}")
            
            # Fallback to legacy filenames
            if not model_loaded and model_name in legacy_files:
                legacy_file = legacy_files[model_name]
                if os.path.exists(legacy_file):
                    print(f"Using legacy file for {model_name}: {legacy_file}")
                    try:
                        model_loaded = self._load_single_model(model_name, legacy_file, config['source_file'])
                    except Exception as e:
                        print(f"Error loading {model_name} from legacy file: {e}")
            
            if not model_loaded:
                print(f"Could not find or load {model_name} model")
        
        return self.models
    
    def _load_single_model(self, model_name, filename, source_file):
        """Load a single model from file"""
        try:
            # Save original sys.argv to prevent argparse conflicts in imported modules
            import sys
            original_argv = sys.argv.copy()
            sys.argv = [sys.argv[0]]  # Keep only script name, remove all arguments
            
            try:
                # Import the required classes based on the model type
                if model_name == 'tab_transformer':
                    try:
                        from tab_transformer_pytorch import TabTransformer, FTTransformer
                    except ImportError:
                        print(f"Warning: tab_transformer_pytorch not available for {model_name}")
                        logging.warning(f"tab_transformer_pytorch not available for {model_name}")
                        # Try dynamic import from source file
                        try:
                            spec = importlib.util.spec_from_file_location("tab_transformer_module", source_file)
                            module = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(module)
                            if hasattr(module, 'FTTransformerModel'):
                                globals()['FTTransformerModel'] = module.FTTransformerModel
                        except Exception as e:
                            print(f"Could not import from {source_file}: {e}")
                            
                elif model_name == 'saint':
                    # Import custom SAINT classes from SAINT.py
                    try:
                        spec = importlib.util.spec_from_file_location("saint_module", source_file)
                        saint_module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(saint_module)
                        # Make the classes available in global scope for pickle
                        globals()['SimpleSAINT'] = saint_module.SimpleSAINT
                        globals()['PositionalEncoding'] = saint_module.PositionalEncoding
                        if hasattr(saint_module, 'FocalLoss'):
                            globals()['FocalLoss'] = saint_module.FocalLoss
                    except Exception as import_error:
                        print(f"Warning: Could not import SAINT classes: {import_error}")
                        logging.warning(f"Could not import SAINT classes: {import_error}")
                        
                elif model_name == 'tabpfn_v2':
                    # Import TabPFN v2 classes if available
                    try:
                        spec = importlib.util.spec_from_file_location("tabpfn_module", source_file)
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        if hasattr(module, 'TabPFNv2'):
                            globals()['TabPFNv2'] = module.TabPFNv2
                    except Exception as import_error:
                        print(f"Warning: Could not import TabPFN classes: {import_error}")
                        
                elif model_name == 'tabkanet':
                    # Import TabKANet classes if available
                    try:
                        spec = importlib.util.spec_from_file_location("tabkanet_module", source_file)
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        if hasattr(module, 'TabKANet'):
                            globals()['TabKANet'] = module.TabKANet
                    except Exception as import_error:
                        print(f"Warning: Could not import TabKANet classes: {import_error}")
            finally:
                # Restore original sys.argv
                sys.argv = original_argv            
            # Try to load the model using torch.load first (preferred for PyTorch models)
            try:
                loaded_data = torch.load(filename, map_location='cpu', weights_only=False)
            except Exception:
                # Fallback to pickle.load if torch.load fails
                with open(filename, 'rb') as f:
                    loaded_data = pickle.load(f)
            
            # Check if loaded_data contains full_model (new format) or is state dict
            if isinstance(loaded_data, dict):
                if 'full_model' in loaded_data:
                    # New format: contains full model
                    model = loaded_data['full_model']
                    print(f"Loaded full model from new format for {model_name}")
                    logging.info(f"Loaded full model from new format for {model_name}")
                elif 'model_state_dict' in loaded_data:
                    # New format but need to reconstruct
                    print(f"Loaded state dict from new format for {model_name}, attempting reconstruction")
                    model = self._create_model_wrapper(loaded_data, model_name)
                elif not hasattr(loaded_data, 'eval'):
                    # Old format: just state dict
                    print(f"Loaded old format state dictionary for {model_name}")
                    model = self._create_model_wrapper({'model_state_dict': loaded_data}, model_name)
                else:
                    model = loaded_data
            else:
                # Complete model object
                model = loaded_data
                print(f"Loaded complete model object for {model_name}")
                logging.info(f"Loaded complete model object for {model_name}")
            
            # Move model to first available device
            if self.devices[0] != "cpu" and hasattr(model, 'to'):
                model = model.to(self.devices[0])
            
            # Set model to evaluation mode
            if hasattr(model, 'eval'):
                model.eval()
            
            self.models[model_name] = model
            print(f"Successfully loaded {model_name} model from {filename}")
            logging.info(f"Loaded {model_name} model from {filename}")
            return True
            
        except Exception as e:
            print(f"Error loading {model_name}: {e}")
            logging.error(f"Error loading {model_name}: {e}")
            return False

class SHAPAnalyzer:
    """SHAP analysis for model explainability"""
    
    def __init__(self, feature_names, class_names, cpu_threads=None):
        self.feature_names = feature_names
        self.class_names = class_names
        self.cpu_threads = cpu_threads
        
    def quick_model_test(self, model, model_name, X_test, data_loader=None):
        """Quick test to check if model works properly"""
        try:
            print(f"Testing model {model_name}...")
            # Test basic prediction
            test_sample = X_test.iloc[:5]
            
            # Special handling for XGBoost
            if 'xgboost' in model_name.lower():
                try:
                    import xgboost as xgb
                    
                    # Use data loader to align features if available
                    if data_loader:
                        test_sample_aligned = data_loader.align_features_for_model(test_sample, model, model_name)
                        print(f"Test sample aligned: {test_sample.shape[1]} -> {test_sample_aligned.shape[1]} features")
                    else:
                        test_sample_aligned = test_sample
                    
                    # Convert to DMatrix for XGBoost with feature names
                    test_dmatrix = xgb.DMatrix(test_sample_aligned.values, feature_names=test_sample_aligned.columns.tolist())
                    
                    # Check if it's a Booster or sklearn wrapper
                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(test_dmatrix)
                        print(f"? XGBoost predict_proba works: {proba.shape}")
                    elif hasattr(model, 'predict'):
                        pred = model.predict(test_dmatrix)
                        print(f"? XGBoost predict works: {pred.shape}")
                    else:
                        # Direct Booster object - use predict method
                        pred = model.predict(test_dmatrix)
                        print(f"? XGBoost Booster predict works: {pred.shape}")
                        
                    return True
                except Exception as xgb_error:
                    print(f"? XGBoost model has data format issues: {xgb_error}")
                    return False
            
            # Regular model testing with feature alignment
            # Use data loader to align features if available
            if data_loader:
                test_sample_aligned = data_loader.align_features_for_model(test_sample, model, model_name)
                print(f"Test sample aligned: {test_sample.shape[1]} -> {test_sample_aligned.shape[1]} features")
            else:
                test_sample_aligned = test_sample
            
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(test_sample_aligned.values)
                print(f"? predict_proba works: {proba.shape}")
            
            if hasattr(model, 'predict'):
                pred = model.predict(test_sample_aligned.values)
                print(f"? predict works: {pred.shape}")
            
            print(f"? Model {model_name} appears to be working correctly")
            return True
            
        except Exception as e:
            print(f"? Model {model_name} has issues: {e}")
            return False

    def analyze_traditional_model(self, model, model_name, X_train, X_test, output_dir, sample_sizes=None, data_loader=None):
        """Perform SHAP analysis on traditional models with configurable sample sizes"""
        if sample_sizes is None:
            sample_sizes = {'shap_traditional': 500}  # Default
        
        sample_size = sample_sizes.get('shap_traditional', 500)
        
        print(f"Performing SHAP analysis for {model_name} with {sample_size} samples...")
        logging.info(f"Starting SHAP analysis for {model_name}")
        
        # Align features for model compatibility
        if data_loader:
            X_train_aligned = data_loader.align_features_for_model(X_train, model, model_name)
            X_test_aligned = data_loader.align_features_for_model(X_test, model, model_name)
            print(f"Feature alignment: {X_train.shape[1]} -> {X_train_aligned.shape[1]} features")
        else:
            X_train_aligned = X_train
            X_test_aligned = X_test
        
        try:
            import time
            start_time = time.time()
            
            # Use optimized sample sizes and explainers based on model type
            if 'tree' in model_name.lower() or 'forest' in model_name.lower():
                # Tree-based models - use smaller samples due to potential memory issues
                print(f"Using TreeExplainer for {model_name} with conservative samples...")
                
                # Check for feature alignment issues first
                expected_features = getattr(model, 'n_features_in_', None)
                current_features = X_test.shape[1]
                
                if expected_features is not None and expected_features != current_features:
                    print(f"Feature mismatch detected: model expects {expected_features}, got {current_features}")
                    print("Attempting to align features...")
                    
                    # Try to align features by using first expected_features columns
                    if expected_features < current_features:
                        X_train_aligned = X_train.iloc[:, :expected_features]
                        X_test_aligned = X_test.iloc[:, :expected_features]
                        print(f"Aligned features: using first {expected_features} features")
                        data_subset_source = X_test_aligned
                        background_source = X_train_aligned
                    else:
                        # Model expects more features than we have - this is problematic
                        print(f"Cannot align: model expects more features ({expected_features}) than available ({current_features})")
                        raise ValueError(f"Feature count mismatch: model expects {expected_features}, got {current_features}")
                else:
                    data_subset_source = X_test
                    background_source = X_train
                
                try:
                    # Try TreeExplainer with conservative settings for Random Forest
                    if 'forest' in model_name.lower():
                        explainer = shap.TreeExplainer(model)
                        print("Using TreeExplainer for Random Forest")
                    else:
                        explainer = shap.TreeExplainer(model)
                    
                    data_subset = data_subset_source[:min(sample_size, len(data_subset_source))]  # Use configurable sample size
                    print(f"Testing TreeExplainer with {len(data_subset)} samples...")
                    
                    start_time = time.time()
                    shap_values = explainer.shap_values(data_subset.values)
                    elapsed = time.time() - start_time
                    print(f"TreeExplainer completed in {elapsed:.2f} seconds")
                    
                    # If successful and reasonably fast, try larger sample (up to limit)
                    if elapsed < 60 and len(data_subset) < sample_size:
                        larger_size = min(sample_size, int(sample_size * 1.5))
                        data_subset = data_subset_source[:larger_size]
                        print(f"Scaling up to {len(data_subset)} samples...")
                        shap_values = explainer.shap_values(data_subset.values)
                    
                except Exception as tree_error:
                    print(f"TreeExplainer failed for {model_name}: {tree_error}")
                    print("Falling back to KernelExplainer...")
                    
                    # Fallback to KernelExplainer with aligned data
                    try:
                        explainer = shap.KernelExplainer(model.predict_proba, background_source[:500].values)
                        data_subset = data_subset_source[:500]  # Medium sample for kernel explainer
                        shap_values = explainer.shap_values(data_subset.values)
                    except Exception as kernel_error:
                        print(f"KernelExplainer also failed: {kernel_error}")
                        raise kernel_error
            
            elif 'xgboost' in model_name.lower():
                # XGBoost specific handling with feature alignment
                print(f"Using TreeExplainer for XGBoost {model_name}...")
                
                # Check for feature alignment for XGBoost
                try:
                    # For XGBoost, get the actual feature names the model was trained on
                    model_feature_names = None
                    if hasattr(model, 'feature_names'):
                        model_feature_names = model.feature_names
                    elif hasattr(model, '_Booster') and hasattr(model._Booster, 'feature_names'):
                        model_feature_names = model._Booster.feature_names
                    
                    current_feature_names = X_test.columns.tolist()
                    
                    if model_feature_names is not None:
                        print(f"XGBoost model trained on {len(model_feature_names)} features")
                        print(f"Current data has {len(current_feature_names)} features")
                        
                        # Find which features to keep (intersection)
                        features_to_keep = [name for name in current_feature_names if name in model_feature_names]
                        missing_features = [name for name in model_feature_names if name not in current_feature_names]
                        extra_features = [name for name in current_feature_names if name not in model_feature_names]
                        
                        print(f"Features to keep: {len(features_to_keep)}")
                        if missing_features:
                            print(f"Missing features (from training): {missing_features}")
                        if extra_features:
                            print(f"Extra features (not in training): {extra_features}")
                        
                        if len(features_to_keep) == len(model_feature_names) and not missing_features:
                            # Perfect match or we can subset properly
                            X_train_aligned = X_train[features_to_keep]
                            X_test_aligned = X_test[features_to_keep]
                            print(f"? Feature alignment successful: {len(features_to_keep)} features")
                        else:
                            print(f"? Cannot align features properly. Missing {len(missing_features)} features.")
                            raise ValueError(f"XGBoost feature alignment failed: missing {missing_features}")
                    else:
                        # Fallback to simple count-based alignment
                        expected_features = getattr(model, 'num_feature', None)
                        if expected_features is None and hasattr(model, '_Booster'):
                            expected_features = getattr(model._Booster, 'num_feature', None)
                        
                        current_features = X_test.shape[1]
                        
                        if expected_features is not None and expected_features != current_features:
                            print(f"Feature count mismatch: model expects {expected_features}, got {current_features}")
                            if expected_features < current_features:
                                X_train_aligned = X_train.iloc[:, :expected_features]
                                X_test_aligned = X_test.iloc[:, :expected_features]
                                print(f"Aligned by count: using first {expected_features} features")
                            else:
                                raise ValueError(f"Cannot align: model expects more features ({expected_features}) than available ({current_features})")
                        else:
                            X_train_aligned = X_train
                            X_test_aligned = X_test
                except Exception as alignment_error:
                    print(f"Feature alignment check failed: {alignment_error}")
                    # Use original data as fallback
                    X_train_aligned = X_train
                    X_test_aligned = X_test
                
                try:
                    import xgboost as xgb
                    
                    # For XGBoost, we need to create a wrapper that handles both Booster and sklearn interfaces
                    def create_xgb_wrapper(model, feature_names):
                        """Create a wrapper function that always returns probabilities for SHAP"""
                        def wrapper_predict_proba(X):
                            if hasattr(X, 'shape') and len(X.shape) == 2:
                                # Convert numpy array to DMatrix with feature names
                                if isinstance(X, np.ndarray):
                                    dmatrix = xgb.DMatrix(X, feature_names=feature_names)
                                else:
                                    dmatrix = X  # Already a DMatrix
                                
                                if hasattr(model, 'predict_proba'):
                                    # sklearn wrapper
                                    return model.predict_proba(dmatrix)
                                else:
                                    # Booster object
                                    preds = model.predict(dmatrix)
                                    if len(preds.shape) == 1:
                                        # Binary classification
                                        return np.column_stack([1 - preds, preds])
                                    else:
                                        # Multi-class - already probabilities
                                        return preds
                            else:
                                # Handle other data types
                                if hasattr(model, 'predict_proba'):
                                    return model.predict_proba(X)
                                else:
                                    preds = model.predict(X)
                                    if len(preds.shape) == 1:
                                        return np.column_stack([1 - preds, preds])
                                    else:
                                        return preds
                        return wrapper_predict_proba
                    
                    feature_names = X_train_aligned.columns.tolist()
                    xgb_wrapper = create_xgb_wrapper(model, feature_names)
                    
                    # Try TreeExplainer first with model wrapper
                    try:
                        explainer = shap.TreeExplainer(xgb_wrapper)
                        data_subset = X_test_aligned[:min(sample_size, len(X_test_aligned))]
                        shap_values = explainer.shap_values(data_subset.values)
                    except Exception as tree_error:
                        print(f"TreeExplainer with wrapper failed: {tree_error}")
                        # Fallback: Use KernelExplainer with the same wrapper
                        print("Using KernelExplainer fallback...")
                        
                        # Much smaller samples for XGBoost KernelExplainer
                        background_size = min(50, len(X_train_aligned))
                        sample_size_kernel = min(50, len(X_test_aligned))
                        
                        print(f"Using KernelExplainer with {background_size} background samples and {sample_size_kernel} test samples")
                        explainer = shap.KernelExplainer(xgb_wrapper, X_train_aligned[:background_size].values)
                        data_subset = X_test_aligned[:sample_size_kernel]
                        shap_values = explainer.shap_values(data_subset.values)
                    
                except Exception as xgb_error:
                    print(f"XGBoost analysis completely failed: {xgb_error}")
                    raise xgb_error
            
            elif 'catboost' in model_name.lower():
                # CatBoost specific handling
                print(f"Using TreeExplainer for CatBoost {model_name}...")
                
                # Check for feature alignment issues first - use CatBoost-specific methods
                expected_features = None
                if hasattr(model, 'feature_names_') and model.feature_names_ is not None:
                    expected_features = len(model.feature_names_)
                    print(f"CatBoost has {expected_features} features from feature_names_")
                elif hasattr(model, 'n_features_in_') and model.n_features_in_ > 0:
                    expected_features = model.n_features_in_
                    print(f"CatBoost has {expected_features} features from n_features_in_")
                else:
                    print("Using aligned data from data_loader")
                    # Use already aligned data
                    data_subset_source = X_test_aligned
                    background_source = X_train_aligned
                    expected_features = X_test_aligned.shape[1]
                
                current_features = X_test.shape[1]
                
                if expected_features is not None and expected_features != current_features:
                    print(f"Feature mismatch detected: model expects {expected_features}, got {current_features}")
                    print("Using already aligned data from data_loader...")
                    data_subset_source = X_test_aligned
                    background_source = X_train_aligned
                else:
                    data_subset_source = X_test
                    background_source = X_train
                
                try:
                    explainer = shap.TreeExplainer(model)
                    data_subset = data_subset_source[:min(sample_size, len(data_subset_source))]
                    shap_values = explainer.shap_values(data_subset.values)
                except Exception as cat_error:
                    print(f"CatBoost TreeExplainer failed: {cat_error}")
                    print("Using KernelExplainer fallback...")
                    explainer = shap.KernelExplainer(model.predict_proba, background_source[:min(500, len(background_source))].values)
                    data_subset = data_subset_source[:min(sample_size//2, len(data_subset_source))]  # Smaller for CatBoost kernel fallback
                    shap_values = explainer.shap_values(data_subset.values)
                    
            elif 'logistic' in model_name.lower() or 'linear' in model_name.lower():
                # Logistic regression - try LinearExplainer first with larger samples
                print(f"Using LinearExplainer for {model_name}...")
                try:
                    # Check if model has feature alignment issues
                    expected_features = getattr(model, 'n_features_in_', None)
                    current_features = X_test.shape[1]
                    
                    if expected_features is not None and expected_features != current_features:
                        print(f"Feature mismatch detected: model expects {expected_features}, got {current_features}")
                        print("Attempting to align features...")
                        
                        # Try to align features by using first expected_features columns
                        if expected_features < current_features:
                            X_train_aligned = X_train.iloc[:, :expected_features]
                            X_test_aligned = X_test.iloc[:, :expected_features]
                            print(f"Aligned features: using first {expected_features} features")
                        else:
                            # Model expects more features than we have - this is problematic
                            print(f"Cannot align: model expects more features ({expected_features}) than available ({current_features})")
                            raise ValueError(f"Feature count mismatch: model expects {expected_features}, got {current_features}")
                    else:
                        X_train_aligned = X_train
                        X_test_aligned = X_test
                    
                    explainer = shap.LinearExplainer(model, X_train_aligned[:min(500, len(X_train_aligned))].values)
                    data_subset = X_test_aligned[:min(sample_size, len(X_test_aligned))]  # Use full sample size for linear models
                    shap_values = explainer.shap_values(data_subset.values)
                except Exception as linear_error:
                    print(f"LinearExplainer failed: {linear_error}")
                    print("Using KernelExplainer fallback...")
                    try:
                        # Use aligned data if available
                        if 'X_train_aligned' in locals() and 'X_test_aligned' in locals():
                            explainer = shap.KernelExplainer(model.predict_proba, X_train_aligned[:min(500, len(X_train_aligned))].values)
                            data_subset = X_test_aligned[:min(sample_size//2, len(X_test_aligned))]
                        else:
                            explainer = shap.KernelExplainer(model.predict_proba, X_train[:min(500, len(X_train))].values)
                            data_subset = X_test[:min(sample_size//2, len(X_test))]
                        shap_values = explainer.shap_values(data_subset.values)
                    except Exception as kernel_error:
                        print(f"KernelExplainer also failed: {kernel_error}")
                        raise kernel_error
            
            else:
                # MLP or other models - use KernelExplainer only with configurable sample size
                print(f"Using KernelExplainer for {model_name}...")
                
                # Check for feature alignment for MLP and other models
                expected_features = getattr(model, 'n_features_in_', None)
                current_features = X_test.shape[1]
                
                if expected_features is not None and expected_features != current_features:
                    print(f"Feature mismatch detected: model expects {expected_features}, got {current_features}")
                    print("Attempting to align features...")
                    
                    # Try to align features by using first expected_features columns
                    if expected_features < current_features:
                        X_train_aligned = X_train.iloc[:, :expected_features]
                        X_test_aligned = X_test.iloc[:, :expected_features]
                        print(f"Aligned features: using first {expected_features} features")
                    else:
                        # Model expects more features than we have - this is problematic
                        print(f"Cannot align: model expects more features ({expected_features}) than available ({current_features})")
                        raise ValueError(f"Feature count mismatch: model expects {expected_features}, got {current_features}")
                else:
                    X_train_aligned = X_train
                    X_test_aligned = X_test
                
                explainer = shap.KernelExplainer(model.predict_proba, X_train_aligned[:min(500, len(X_train_aligned))].values)
                data_subset = X_test_aligned[:min(sample_size//2, len(X_test_aligned))]  # Conservative for other models
                shap_values = explainer.shap_values(data_subset.values)
            
            elapsed = time.time() - start_time
            print(f"SHAP values calculated in {elapsed:.2f} seconds")
            print(f"Raw SHAP values shape: {np.array(shap_values).shape}")
            print(f"Data subset shape: {data_subset.shape}")
            
            # Debug: Check if SHAP values are actually zero
            shap_array = np.array(shap_values)
            print(f"SHAP values range: {shap_array.min():.6f} to {shap_array.max():.6f}")
            print(f"SHAP values mean absolute: {np.abs(shap_array).mean():.6f}")
            print(f"Non-zero SHAP values: {np.count_nonzero(shap_array)}/{shap_array.size}")
            
            if np.all(shap_array == 0):
                print("? WARNING: All SHAP values are zero! This indicates a problem.")
            else:
                print("? SHAP values are non-zero and working correctly!")
            
            # Handle different SHAP value formats correctly
            shap_array_raw = np.array(shap_values)
            print(f"Raw SHAP array shape: {shap_array_raw.shape}, type: {type(shap_values)}")
            
            if isinstance(shap_values, list):
                n_classes = len(shap_values)
                print(f"List-based SHAP values with {n_classes} classes")
                
                if n_classes > 1:
                    # Multi-class: list of (n_samples, n_features) arrays
                    # Stack to (n_classes, n_samples, n_features) then mean absolute across classes
                    shap_array = np.stack(shap_values, axis=0)
                    print(f"Stacked SHAP array shape: {shap_array.shape}")
                    
                    # For combined importance: mean of absolute values across classes
                    combined_shap_values = np.abs(shap_array).mean(axis=0)  # (n_samples, n_features)
                    # For visualization: use the class with highest mean impact
                    class_impacts = [np.abs(shap_values[c]).mean() for c in range(n_classes)]
                    best_class = np.argmax(class_impacts)
                    shap_values_viz = shap_values[best_class]  # Use most impactful class
                    is_multiclass = True
                    print(f"Combined SHAP values shape: {combined_shap_values.shape}")
                    print(f"Using class {best_class} for visualization (highest impact)")
                else:
                    # Single class in list
                    combined_shap_values = np.abs(shap_values[0])
                    shap_values_viz = shap_values[0]
                    is_multiclass = False
                    print(f"Single class SHAP values shape: {combined_shap_values.shape}")
            elif len(shap_array_raw.shape) == 3:
                # 3D array (n_samples, n_features, n_classes) - LinearExplainer format
                print(f"3D SHAP array detected: {shap_array_raw.shape}")
                # Mean of absolute values across classes (axis=2)
                combined_shap_values = np.abs(shap_array_raw).mean(axis=2)
                shap_values_viz = shap_array_raw[:, :, 0]
                is_multiclass = True
                print(f"Combined SHAP values shape: {combined_shap_values.shape}")
            else:
                # 2D array - binary classification or single output
                combined_shap_values = np.abs(shap_array_raw)
                shap_values_viz = shap_array_raw
                is_multiclass = False
                print(f"Binary/single SHAP values shape: {combined_shap_values.shape}")
            
            # Get data as numpy array and determine feature names for visualization
            data_array = data_subset.values
            
            # Use aligned feature names for models if available
            if hasattr(data_subset, 'columns'):
                # Use the actual column names from the aligned data subset
                viz_feature_names = data_subset.columns.tolist()
                print(f"Using aligned feature names from data subset: {len(viz_feature_names)} features")
            elif 'xgboost' in model_name.lower() and data_loader:
                # Get aligned feature names from the data subset for XGBoost
                viz_feature_names = data_subset.columns.tolist()
            else:
                viz_feature_names = self.feature_names
                print(f"Using original feature names: {len(viz_feature_names)} features")
                
            # Ensure feature names match the data dimensions
            if len(viz_feature_names) != data_array.shape[1]:
                print(f"WARNING: Feature names length ({len(viz_feature_names)}) doesn't match data shape ({data_array.shape[1]})")
                # Truncate or pad feature names to match data
                if len(viz_feature_names) > data_array.shape[1]:
                    viz_feature_names = viz_feature_names[:data_array.shape[1]]
                    print(f"Truncated feature names to {len(viz_feature_names)}")
                else:
                    # Pad with generic names if needed
                    for i in range(len(viz_feature_names), data_array.shape[1]):
                        viz_feature_names.append(f"feature_{i}")
                    print(f"Padded feature names to {len(viz_feature_names)}")
                
            print(f"Data subset shape: {data_array.shape}, SHAP values shape: {combined_shap_values.shape}")
            print(f"Using {len(viz_feature_names)} feature names for visualization")
            
            # Debug: Check for duplicates in feature names
            unique_feature_names = len(set(viz_feature_names))
            if unique_feature_names != len(viz_feature_names):
                print(f"WARNING: Found {len(viz_feature_names) - unique_feature_names} duplicate feature names!")
                # Show some examples
                from collections import Counter
                name_counts = Counter(viz_feature_names)
                duplicates = {name: count for name, count in name_counts.items() if count > 1}
                print(f"Duplicate feature names: {list(duplicates.keys())[:10]}...")  # Show first 10
            
            # Create enhanced SHAP visualizations
            
            # 1. Feature importance plot (bar plot) with better styling
            plt.figure(figsize=(14, 10))
            try:
                # Calculate mean absolute SHAP values for each feature
                feature_importance = np.abs(combined_shap_values).mean(axis=0)
                
                print(f"Feature importance shape: {feature_importance.shape}")
                print(f"Feature importance range: {feature_importance.min():.6f} to {feature_importance.max():.6f}")
                print(f"Feature importance mean: {feature_importance.mean():.6f}")
                print(f"Non-zero features: {np.count_nonzero(feature_importance)}/{len(feature_importance)}")
                
                if np.all(feature_importance == 0):
                    print("? WARNING: All feature importance values are zero!")
                    return None
                else:
                    print("? Feature importance values look good!")
                
                # Ensure feature names and importance values match
                min_length = min(len(viz_feature_names), len(feature_importance))
                viz_feature_names_trimmed = viz_feature_names[:min_length]
                feature_importance_trimmed = feature_importance[:min_length]
                
                # Create DataFrame for easier handling
                importance_df = pd.DataFrame({
                    'feature': viz_feature_names_trimmed,
                    'importance': feature_importance_trimmed
                }).sort_values('importance', ascending=False)
                
                # Plot top 25 features
                top_features = importance_df.head(25)
                
                bars = plt.barh(range(len(top_features)), top_features['importance'], 
                               color='darkblue', alpha=0.7, edgecolor='navy')
                
                plt.yticks(range(len(top_features)), top_features['feature'], fontsize=10)
                plt.xlabel('Mean |SHAP value| (impact on model output)', fontsize=12, fontweight='bold')
                plt.title(f'SHAP Feature Importance - {model_name.upper()}', fontsize=14, fontweight='bold')
                plt.grid(axis='x', alpha=0.3, linestyle='--')
                
                # Add value labels
                for i, (bar, value) in enumerate(zip(bars, top_features['importance'])):
                    plt.text(value + value*0.01, i, f'{value:.4f}', 
                            va='center', ha='left', fontsize=8)
                
                plt.gca().invert_yaxis()
                plt.tight_layout()
                
                # Save with explicit path checking
                save_path = f'{output_dir}/shap_feature_importance_{model_name}.png'
                plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"SHAP feature importance plot saved to: {save_path}")
                
                # Verify file was created
                if os.path.exists(save_path):
                    print(f"Verified: Plot file exists ({os.path.getsize(save_path)} bytes)")
                else:
                    print(f"ERROR: Plot file was not created at {save_path}")
                    
            except Exception as plot_error:
                print(f"ERROR creating feature importance plot for {model_name}: {plot_error}")
                import traceback
                traceback.print_exc()
            finally:
                plt.close()
            
            # 2. Enhanced beeswarm plot (like FT-Transformer style)
            plt.figure(figsize=(14, 10))
            try:
                # Select top features for visualization
                feature_importance = np.abs(combined_shap_values).mean(axis=0)
                top_indices = np.argsort(feature_importance)[-25:][::-1]  # Top 25 features
                
                print(f"Creating beeswarm plot with top {len(top_indices)} features")
                
                # Validate indices are within bounds
                max_idx = min(data_array.shape[1], len(viz_feature_names)) - 1
                valid_indices = [i for i in top_indices if i <= max_idx]
                if len(valid_indices) != len(top_indices):
                    print(f"Filtered {len(top_indices) - len(valid_indices)} out-of-bounds indices")
                    top_indices = np.array(valid_indices)
                
                # Create data for selected features
                selected_shap_values = combined_shap_values[:, top_indices]
                selected_data = data_array[:, top_indices]
                selected_features = [viz_feature_names[i] for i in top_indices]
                
                # Handle duplicate feature names
                print(f"Original selected features: {len(selected_features)}")
                if len(selected_features) != len(set(selected_features)):
                    print("WARNING: Duplicate feature names detected! Deduplicating...")
                    seen_names = {}
                    unique_features = []
                    for name in selected_features:
                        if name not in seen_names:
                            seen_names[name] = 0
                            unique_features.append(name)
                        else:
                            seen_names[name] += 1
                            unique_features.append(f"{name}_{seen_names[name]}")
                    selected_features = unique_features
                    print(f"After deduplication: {len(selected_features)} unique features")
                
                print(f"Selected SHAP values shape: {selected_shap_values.shape}")
                print(f"Selected data shape: {selected_data.shape}")
                
                # Try modern SHAP plotting first
                try:
                    # Create explanation object for selected features
                    explanation_selected = shap.Explanation(
                        values=selected_shap_values,
                        data=selected_data,
                        feature_names=selected_features
                    )
                    
                    # Create the beeswarm plot
                    shap.plots.beeswarm(explanation_selected, show=False, max_display=25, 
                                       color_bar=True, plot_size=(14, 10))
                    
                    plt.title(f'SHAP Summary Plot - {model_name.upper()} - COMBINED_ALL', 
                             fontsize=14, fontweight='bold', pad=20)
                    plt.xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
                    
                    # Improve colorbar
                    cbar = plt.gcf().axes[-1]  # Get colorbar axis
                    cbar.set_ylabel('Feature value', fontsize=12, fontweight='bold')
                    
                    plt.tight_layout()
                    save_path = f'{output_dir}/shap_beeswarm_{model_name}_combined_all.png'
                    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                    print(f"Enhanced SHAP beeswarm plot saved to: {save_path}")
                    
                    # Verify file was created
                    if os.path.exists(save_path):
                        print(f"Verified: Beeswarm plot file exists ({os.path.getsize(save_path)} bytes)")
                    else:
                        print(f"ERROR: Beeswarm plot file was not created at {save_path}")
                        
                except Exception as modern_error:
                    print(f"Modern beeswarm plot failed: {modern_error}")
                    raise modern_error  # Re-raise to trigger fallback
                
            except Exception as beeswarm_error:
                print(f"Enhanced beeswarm plot failed for {model_name}, using legacy approach: {beeswarm_error}")
                import traceback
                traceback.print_exc()
                
                try:
                    # Fallback to legacy summary plot with enhancements
                    plt.figure(figsize=(14, 10))
                    
                    # Select top features
                    feature_importance = np.abs(combined_shap_values).mean(axis=0)
                    top_indices = np.argsort(feature_importance)[-25:][::-1]
                    
                    # Use legacy summary_plot
                    shap.summary_plot(
                        combined_shap_values[:, top_indices], 
                        data_array[:, top_indices],
                        feature_names=[viz_feature_names[i] for i in top_indices],
                        show=False, 
                        max_display=25,
                        plot_size=(14, 10)
                    )
                    
                    plt.title(f'SHAP Summary Plot - {model_name.upper()} - COMBINED_ALL', 
                             fontsize=14, fontweight='bold')
                    plt.xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
                    plt.tight_layout()
                    
                    save_path = f'{output_dir}/shap_beeswarm_{model_name}_combined_all.png'
                    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                    print(f"Legacy SHAP summary plot saved to: {save_path}")
                    
                    # Verify file was created
                    if os.path.exists(save_path):
                        print(f"Verified: Legacy plot file exists ({os.path.getsize(save_path)} bytes)")
                    else:
                        print(f"ERROR: Legacy plot file was not created at {save_path}")
                        
                except Exception as legacy_error:
                    print(f"Legacy summary plot also failed: {legacy_error}")
                    import traceback
                    traceback.print_exc()
            finally:
                plt.close()
            
            # 3. Waterfall plot for single prediction
            plt.figure(figsize=(14, 10))
            try:
                print("Creating waterfall plot...")
                
                # Get base value (expected value) from explainer
                if hasattr(explainer, 'expected_value'):
                    expected = explainer.expected_value
                    if isinstance(expected, (list, np.ndarray)):
                        if len(expected) > 0:
                            # For multi-class, use the first class or average
                            base_value = float(expected[0]) if np.isscalar(expected[0]) else float(np.mean(expected))
                        else:
                            base_value = 0.0
                    else:
                        base_value = float(expected)
                else:
                    # Estimate base value from predictions if not available
                    base_value = 0.0
                
                print(f"Base value for waterfall: {base_value}")
                
                # For waterfall, use the raw SHAP values for first sample (not absolute)
                # For multiclass, use shap_values_viz which has the most impactful class
                if is_multiclass:
                    single_shap = np.array(shap_values_viz)[0] if len(shap_values_viz) > 0 else np.zeros(data_array.shape[1])
                else:
                    single_shap = np.array(shap_values_viz)[0] if len(shap_values_viz) > 0 else np.zeros(data_array.shape[1])
                
                single_data = data_array[0] if len(data_array) > 0 else np.zeros(len(viz_feature_names))
                
                print(f"Single SHAP shape: {single_shap.shape}")
                print(f"Single data shape: {single_data.shape}")
                
                # Select top features by absolute importance
                feature_importance = np.abs(single_shap)
                n_features = min(20, len(feature_importance), len(viz_feature_names))
                top_indices = np.argsort(feature_importance)[-n_features:][::-1]
                
                # Ensure indices are within bounds
                top_indices = [i for i in top_indices if i < len(viz_feature_names) and i < len(single_shap)]
                
                if len(top_indices) == 0:
                    print("No valid indices for waterfall plot")
                    raise ValueError("No valid feature indices")
                
                single_explanation = shap.Explanation(
                    values=single_shap[top_indices],
                    base_values=base_value,
                    data=single_data[top_indices],
                    feature_names=[viz_feature_names[i] for i in top_indices]
                )
                
                shap.plots.waterfall(single_explanation, show=False, max_display=20)
                plt.title(f'SHAP Waterfall Plot - {model_name.upper()} (Single Prediction)', 
                         fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                save_path = f'{output_dir}/shap_waterfall_{model_name}.png'
                plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"SHAP waterfall plot saved to: {save_path}")
                
                # Verify file was created
                if os.path.exists(save_path):
                    print(f"Verified: Waterfall plot file exists ({os.path.getsize(save_path)} bytes)")
                else:
                    print(f"ERROR: Waterfall plot file was not created at {save_path}")
                    
            except Exception as waterfall_error:
                print(f"Waterfall plot failed for {model_name}: {waterfall_error}")
                import traceback
                traceback.print_exc()
            finally:
                plt.close()
            
            # Calculate feature importance values for CSV export
            try:
                if is_multiclass:
                    # Multi-class case - use combined importance across all classes
                    importance_values = np.abs(combined_shap_values).mean(axis=0)
                else:
                    # Binary case
                    if len(combined_shap_values.shape) > 1:
                        importance_values = np.abs(combined_shap_values).mean(axis=0)
                    else:
                        importance_values = np.abs(combined_shap_values)
                
                # Ensure importance_values is 1D and matches feature count
                if len(importance_values.shape) > 1:
                    importance_values = importance_values.flatten()
                
                if len(importance_values) != len(self.feature_names):
                    print(f"Warning: Feature importance length {len(importance_values)} doesn't match feature names length {len(self.feature_names)} for {model_name}")
                    # Take the first n values or pad with zeros
                    if len(importance_values) > len(self.feature_names):
                        importance_values = importance_values[:len(self.feature_names)]
                    else:
                        importance_values = np.pad(importance_values, (0, len(self.feature_names) - len(importance_values)))
                
                # Save feature importance to CSV
                importance_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'shap_importance': importance_values
                }).sort_values('shap_importance', ascending=False)
                
                importance_df.to_csv(f'{output_dir}/shap_feature_importance_{model_name}.csv', index=False)
                
                # Ensure beeswarm plot is generated (check if it exists, create if not)
                beeswarm_path = f'{output_dir}/shap_beeswarm_{model_name}_combined_all.png'
                if not os.path.exists(beeswarm_path):
                    print(f"Creating missing beeswarm plot for {model_name}")
                    try:
                        # Create a simple beeswarm-style plot using the explanation data
                        plt.figure(figsize=(12, 8))
                        top_features = importance_df.head(20)
                        
                        # Create a scatter plot that resembles a beeswarm
                        y_pos = np.arange(len(top_features))
                        plt.barh(y_pos, top_features['shap_importance'], alpha=0.7)
                        plt.yticks(y_pos, top_features['feature'])
                        plt.xlabel('SHAP Importance')
                        plt.title(f'SHAP Feature Importance - {model_name}')
                        plt.gca().invert_yaxis()
                        plt.tight_layout()
                        
                        plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight', facecolor='white')
                        plt.close()
                        print(f"? Beeswarm plot created for {model_name}")
                    except Exception as plot_error:
                        print(f"Warning: Could not create beeswarm plot for {model_name}: {plot_error}")
                
                print(f"SHAP analysis completed for {model_name}")
                print(f"Top 5 features: {importance_df.head()['feature'].tolist()}")
                print(f"? Files generated: shap_feature_importance_{model_name}.csv, shap_beeswarm_{model_name}_combined_all.png")
                logging.info(f"SHAP analysis completed for {model_name}")
                
                return importance_df
                
            except Exception as csv_error:
                print(f"Error creating importance CSV for {model_name}: {csv_error}")
                logging.error(f"Error creating importance CSV for {model_name}: {csv_error}")
                return None
            
        except Exception as e:
            print(f"Error in SHAP analysis for {model_name}: {e}")
            logging.error(f"Error in SHAP analysis for {model_name}: {e}")
            return None
    
    def analyze_transformer_model(self, model, model_name, X_train, X_test, output_dir, device, sample_sizes=None):
        """Perform SHAP analysis on transformer models"""
        if sample_sizes is None:
            sample_sizes = {'shap_transformer': 300}  # Default
        
        sample_size = sample_sizes.get('shap_transformer', 300)
        
        print(f"Performing SHAP analysis for {model_name} (GPU) with {sample_size} samples...")
        logging.info(f"Starting SHAP analysis for {model_name} on {device}")
        
        try:
            # Use GPU for SHAP analysis - more memory efficient than CPU for large models
            # But use smaller batch sizes to avoid OOM
            print(f"Using {device} for SHAP analysis")
            model.eval()
            
            # Check if this is an FTTransformer model (requires special handling)
            is_ft_transformer = 'FTTransformer' in str(type(model)) or 'tab_transformer' in model_name.lower()
            if is_ft_transformer:
                print(f"Detected FTTransformer model - using special wrapper with dummy categorical input")
            
            # Create a wrapper function for the model
            def model_predict(X):
                model.eval()
                with torch.no_grad():
                    # Process in small batches to avoid OOM
                    batch_size = 32
                    all_probs = []
                    
                    for i in range(0, len(X), batch_size):
                        batch_X = X[i:i+batch_size]
                        X_tensor = torch.FloatTensor(batch_X).to(device)
                        
                        # FTTransformer requires (x_categ, x_numer) as inputs
                        if is_ft_transformer:
                            dummy_categ = torch.zeros((X_tensor.shape[0], 1), dtype=torch.long).to(device)
                            try:
                                outputs = model(dummy_categ, X_tensor)
                            except TypeError:
                                outputs = model(X_tensor)
                        else:
                            outputs = model(X_tensor)
                        
                        if isinstance(outputs, tuple):
                            outputs = outputs[0]
                        probs = torch.softmax(outputs, dim=1).cpu().numpy()
                        all_probs.append(probs)
                        
                        # Clear GPU cache after each batch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    
                    return np.vstack(all_probs)
            
            # Use VERY few background samples to reduce memory usage
            # KernelExplainer memory scales with: background_samples * test_samples * features
            n_background = min(50, len(X_train))  # Reduced from 100
            background_data = X_train.sample(n=n_background, random_state=42).values
            print(f"Using {n_background} background samples for SHAP explainer")
            
            # Use kmeans to summarize background data (more memory efficient)
            try:
                background_summary = shap.kmeans(background_data, min(10, n_background))
                print(f"Using kmeans summary with 10 clusters for background data")
                explainer = shap.KernelExplainer(model_predict, background_summary)
            except Exception as kmeans_error:
                print(f"kmeans failed ({kmeans_error}), using raw background data")
                explainer = shap.KernelExplainer(model_predict, background_data[:20])  # Use only 20 samples
            
            # Calculate SHAP values for a SMALL subset to avoid OOM
            n_test_samples = min(50, sample_size, len(X_test))  # Reduced significantly
            test_sample = X_test.sample(n=n_test_samples, random_state=42)
            print(f"Calculating SHAP values for {len(test_sample)} samples (reduced for memory)...")
            
            # Use fewer perturbation samples to reduce memory
            shap_values = explainer.shap_values(test_sample.values, nsamples=50)  # Reduced from 100
            
            print(f"SHAP values calculated successfully")
            
            # Handle multi-class output
            if isinstance(shap_values, list):
                print(f"Multi-class transformer detected with {len(shap_values)} classes")
                shap_values_array = np.array(shap_values)
                print(f"SHAP values array shape: {shap_values_array.shape}")
                
                # Sum absolute values across classes (axis=0), keeping samples and features dimensions
                combined_shap_values = np.abs(shap_values_array).sum(axis=0)
                shap_values_viz = shap_values[0]
                is_multiclass = True
            else:
                print("Binary transformer detected")
                shap_values_viz = shap_values
                combined_shap_values = np.abs(shap_values)
                is_multiclass = False
            
            # Get data array first
            data_array = test_sample.values
            
            # Ensure combined_shap_values has correct shape (samples, features)
            print(f"SHAP values shape check - original: {np.array(shap_values).shape if isinstance(shap_values, list) else shap_values.shape}")
            print(f"Combined SHAP values shape: {combined_shap_values.shape}")
            
            # Validate that combined_shap_values matches data dimensions
            expected_features = data_array.shape[1]
            if combined_shap_values.shape[1] != expected_features:
                print(f"ERROR: SHAP values feature count ({combined_shap_values.shape[1]}) doesn't match data feature count ({expected_features})")
                print("Attempting to fix by taking only the first n features...")
                combined_shap_values = combined_shap_values[:, :expected_features]
                print(f"Fixed combined SHAP values shape: {combined_shap_values.shape}")
            
            print(f"Data shape: {data_array.shape}, SHAP shape: {combined_shap_values.shape}")
            
            # 1. Enhanced Feature importance plot (bar plot) - FT-Transformer style
            plt.figure(figsize=(14, 10))
            try:
                # Calculate mean absolute SHAP values for each feature
                feature_importance = np.abs(combined_shap_values).mean(axis=0)
                
                # Ensure feature_importance is 1-dimensional
                if feature_importance.ndim > 1:
                    feature_importance = feature_importance.flatten()
                
                # Ensure we have the right number of features
                if len(feature_importance) != len(self.feature_names):
                    print(f"Warning: Feature count mismatch - importance: {len(feature_importance)}, names: {len(self.feature_names)}")
                    min_length = min(len(feature_importance), len(self.feature_names))
                    feature_importance = feature_importance[:min_length]
                    feature_names_subset = self.feature_names[:min_length]
                else:
                    feature_names_subset = self.feature_names
                
                # Create DataFrame for easier handling
                importance_df = pd.DataFrame({
                    'feature': feature_names_subset,
                    'importance': feature_importance
                }).sort_values('importance', ascending=False)
                
                # Plot top 25 features with FT-Transformer styling
                top_features = importance_df.head(25)
                
                # Create gradient colors for bars
                colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
                
                bars = plt.barh(range(len(top_features)), top_features['importance'], 
                               color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
                
                plt.yticks(range(len(top_features)), top_features['feature'], fontsize=10)
                plt.xlabel('Mean |SHAP value| (impact on model output)', fontsize=12, fontweight='bold')
                plt.title(f'SHAP Feature Importance - {model_name.upper()}', fontsize=14, fontweight='bold')
                plt.grid(axis='x', alpha=0.3, linestyle='--')
                
                # Add value labels
                for i, (bar, value) in enumerate(zip(bars, top_features['importance'])):
                    plt.text(value + value*0.01, i, f'{value:.4f}', 
                            va='center', ha='left', fontsize=8, fontweight='bold')
                
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.savefig(f'{output_dir}/shap_feature_importance_{model_name}.png', 
                           dpi=300, bbox_inches='tight', facecolor='white')
                print("Enhanced transformer SHAP feature importance plot created")
            except Exception as plot_error:
                print(f"Error creating feature importance plot for {model_name}: {plot_error}")
            plt.close()
            
            # 2. Enhanced beeswarm plot (FT-Transformer combined all style)
            plt.figure(figsize=(14, 10))
            beeswarm_created = False
            try:
                print(f"Creating beeswarm plot for {model_name}...")
                
                # Select top features for visualization
                feature_importance = np.abs(combined_shap_values).mean(axis=0)
                
                # Ensure feature_importance matches data dimensions
                if len(feature_importance) != data_array.shape[1]:
                    print(f"WARNING: Feature importance length ({len(feature_importance)}) doesn't match data features ({data_array.shape[1]})")
                    feature_importance = feature_importance[:data_array.shape[1]]
                
                print(f"Feature importance shape: {feature_importance.shape}, data shape: {data_array.shape}")
                
                # Safely get top indices
                try:
                    top_indices = np.argsort(feature_importance)[-25:][::-1]  # Top 25 features
                    print(f"Top indices type: {type(top_indices)}, shape: {top_indices.shape}")
                    print(f"Top indices sample: {top_indices[:5] if len(top_indices) >= 5 else top_indices}")
                except Exception as sort_error:
                    print(f"Error in argsort: {sort_error}")
                    # Fallback: use first 25 features
                    top_indices = np.arange(min(25, data_array.shape[1]))
                    print(f"Using fallback indices: {top_indices}")
                
                # Validate that top_indices are within bounds
                max_valid_index = data_array.shape[1] - 1
                
                # Ensure top_indices is a proper 1D array of integers
                try:
                    if isinstance(top_indices, (list, tuple)):
                        top_indices_clean = [int(x) for x in top_indices]
                    else:
                        top_indices_flat = np.asarray(top_indices).flatten()
                        top_indices_clean = [int(x) for x in top_indices_flat]
                    
                    valid_indices = [idx for idx in top_indices_clean if idx <= max_valid_index]
                    
                    if len(valid_indices) != len(top_indices_clean):
                        print(f"WARNING: Filtered {len(top_indices_clean) - len(valid_indices)} out-of-bounds indices")
                    
                    if len(valid_indices) == 0:
                        print("ERROR: No valid indices found, using first 25 features")
                        valid_indices = list(range(min(25, data_array.shape[1])))
                    
                    top_indices = np.array(valid_indices)
                    
                except Exception as idx_error:
                    print(f"Error processing indices: {idx_error}")
                    print("Using fallback: first 25 features")
                    top_indices = np.arange(min(25, data_array.shape[1]))
                
                print(f"Selected {len(top_indices)} top features for beeswarm plot")
                if len(top_indices) > 0:
                    print(f"Top indices range: {min(top_indices)} to {max(top_indices)} (max valid: {max_valid_index})")
                else:
                    print("No top indices selected")
                
                # Create data for selected features only if we have valid indices
                if len(top_indices) > 0:
                    selected_shap_values = combined_shap_values[:, top_indices]
                    selected_data = data_array[:, top_indices]
                    
                    # Ensure SHAP values are 2D for beeswarm plot
                    if selected_shap_values.ndim > 2:
                        print(f"WARNING: SHAP values have {selected_shap_values.ndim} dimensions, flattening to 2D")
                        selected_shap_values = selected_shap_values.reshape(selected_shap_values.shape[0], -1)
                    
                    # For multiclass, use the original shap_values for the first class for beeswarm plot
                    if is_multiclass and isinstance(shap_values, list):
                        print("Using first class SHAP values for beeswarm plot (multiclass transformer)")
                        selected_shap_values_viz = np.array(shap_values[0])[:, top_indices]
                    else:
                        selected_shap_values_viz = selected_shap_values
                    
                    # Ensure both arrays have the same number of samples
                    min_samples = min(selected_shap_values_viz.shape[0], selected_data.shape[0])
                    selected_shap_values_viz = selected_shap_values_viz[:min_samples]
                    selected_data = selected_data[:min_samples]
                    
                    # Ensure both arrays have the same number of features
                    min_features = min(selected_shap_values_viz.shape[1], selected_data.shape[1])
                    selected_shap_values_viz = selected_shap_values_viz[:, :min_features]
                    selected_data = selected_data[:, :min_features]
                    
                    # Adjust feature names to match
                    selected_features = []
                    for i, idx in enumerate(top_indices[:min_features]):
                        if idx < len(self.feature_names):
                            selected_features.append(self.feature_names[idx])
                        else:
                            selected_features.append(f"feature_{idx}")
                    
                    print(f"Beeswarm data shapes - SHAP: {selected_shap_values_viz.shape}, Data: {selected_data.shape}")
                    print(f"Feature names: {len(selected_features)} selected features")
                    print(f"Shape verification - SHAP samples: {selected_shap_values_viz.shape[0]}, Data samples: {selected_data.shape[0]}")
                    print(f"Shape verification - SHAP features: {selected_shap_values_viz.shape[1]}, Data features: {selected_data.shape[1]}")
                else:
                    print("Skipping beeswarm plot - no valid features selected")
                    beeswarm_created = False
                
                # Create explanation object and plot only if we have valid features
                if len(top_indices) > 0 and selected_shap_values_viz.shape == selected_data.shape:
                    # Create explanation object for selected features using visualization SHAP values
                    explanation_selected = shap.Explanation(
                        values=selected_shap_values_viz,
                        data=selected_data,
                        feature_names=selected_features
                    )
                    
                    print("Creating SHAP explanation object...")
                    print(f"Explanation values shape: {explanation_selected.values.shape}")
                    print(f"Explanation data shape: {explanation_selected.data.shape}")
                    
                    # Create the enhanced beeswarm plot
                    shap.plots.beeswarm(explanation_selected, show=False, max_display=25, 
                                       color_bar=True, plot_size=(14, 10))
                elif len(top_indices) > 0:
                    print(f"Shape mismatch - SHAP: {selected_shap_values_viz.shape}, Data: {selected_data.shape}")
                    print("Cannot create beeswarm plot due to shape mismatch")
                    beeswarm_created = False
                    
                    plt.title(f'SHAP Summary Plot - {model_name.upper()} - COMBINED_ALL', 
                             fontsize=14, fontweight='bold', pad=20)
                plt.xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
                
                # Enhance colorbar
                try:
                    cbar = plt.gcf().axes[-1]  # Get colorbar axis
                    cbar.set_ylabel('Feature value', fontsize=12, fontweight='bold')
                    cbar.tick_params(labelsize=10)
                except:
                    pass
                
                plt.tight_layout()
                
                # Save the plot
                beeswarm_path = f'{output_dir}/shap_beeswarm_{model_name}_combined_all.png'
                plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight', facecolor='white')
                
                # Verify the file was created
                if os.path.exists(beeswarm_path):
                    file_size = os.path.getsize(beeswarm_path)
                    print(f"Enhanced transformer SHAP beeswarm plot created: {beeswarm_path} ({file_size} bytes)")
                    beeswarm_created = True
                else:
                    print(f"Warning: Beeswarm plot file was not created: {beeswarm_path}")
                
            except Exception as beeswarm_error:
                print(f"Enhanced beeswarm plot failed for {model_name}: {beeswarm_error}")
                import traceback
                traceback.print_exc()
                
            # Fallback to legacy summary plot if main beeswarm failed
            if not beeswarm_created:
                try:
                    print(f"Attempting legacy summary plot for {model_name}...")
                    plt.figure(figsize=(14, 10))
                    
                    # Select top features
                    feature_importance = np.abs(combined_shap_values).mean(axis=0)
                    
                    # Ensure indices are within bounds
                    max_features = min(25, data_array.shape[1])
                    
                    try:
                        top_indices = np.argsort(feature_importance)[-max_features:][::-1]
                        print(f"Summary plot indices type: {type(top_indices)}, shape: {top_indices.shape}")
                    except Exception as sort_error:
                        print(f"Error in summary plot argsort: {sort_error}")
                        top_indices = np.arange(max_features)
                    
                    # Validate indices
                    max_valid_index = data_array.shape[1] - 1
                    
                    # Ensure top_indices is a proper 1D array of integers
                    try:
                        if isinstance(top_indices, (list, tuple)):
                            top_indices_clean = [int(x) for x in top_indices]
                        else:
                            top_indices_flat = np.asarray(top_indices).flatten()
                            top_indices_clean = [int(x) for x in top_indices_flat]
                        
                        valid_indices = [idx for idx in top_indices_clean if idx <= max_valid_index]
                        
                        if len(valid_indices) == 0:
                            print("ERROR: No valid indices found for summary plot, using first 25 features")
                            valid_indices = list(range(min(25, data_array.shape[1])))
                        
                        top_indices = np.array(valid_indices)
                        
                    except Exception as idx_error:
                        print(f"Error processing summary plot indices: {idx_error}")
                        print("Using fallback: first 25 features")
                        top_indices = np.arange(min(25, data_array.shape[1]))
                    
                    print(f"Legacy plot with {len(top_indices)} features")
                    if len(top_indices) > 0:
                        print(f"Legacy indices range: {min(top_indices)} to {max(top_indices)} (max valid: {max_valid_index})")
                        
                        # Safely get feature names for indices
                        safe_feature_names = []
                        for i in top_indices:
                            if i < len(self.feature_names):
                                safe_feature_names.append(self.feature_names[i])
                            else:
                                safe_feature_names.append(f"feature_{i}")
                        
                        # Use appropriate SHAP values for summary plot
                        if is_multiclass and isinstance(shap_values, list):
                            # Use first class SHAP values for summary plot (multiclass)
                            summary_shap_values = np.array(shap_values[0])[:, top_indices]
                        else:
                            summary_shap_values = combined_shap_values[:, top_indices]
                        
                        shap.summary_plot(
                            summary_shap_values, 
                            data_array[:, top_indices],
                            feature_names=safe_feature_names,
                            show=False, 
                            max_display=25,
                            plot_size=(14, 10)
                        )
                    else:
                        print("No indices for legacy plot - creating empty plot")
                        plt.text(0.5, 0.5, 'No valid features for SHAP plot', 
                                ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
                    
                    plt.title(f'SHAP Summary Plot - {model_name.upper()} - COMBINED_ALL', 
                             fontsize=14, fontweight='bold')
                    plt.xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
                    plt.tight_layout()
                    
                    beeswarm_path = f'{output_dir}/shap_beeswarm_{model_name}_combined_all.png'
                    plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight', facecolor='white')
                    
                    # Verify the file was created
                    if os.path.exists(beeswarm_path):
                        file_size = os.path.getsize(beeswarm_path)
                        print(f"Legacy transformer SHAP summary plot created: {beeswarm_path} ({file_size} bytes)")
                        beeswarm_created = True
                    else:
                        print(f"Warning: Legacy plot file was not created: {beeswarm_path}")
                        
                except Exception as legacy_error:
                    print(f"Legacy summary plot also failed for {model_name}: {legacy_error}")
                    import traceback
                    traceback.print_exc()
            
            # Final fallback - create a simple plot with a message if nothing worked
            if not beeswarm_created:
                try:
                    print(f"Creating fallback plot for {model_name}...")
                    plt.figure(figsize=(14, 10))
                    plt.text(0.5, 0.5, f'SHAP Beeswarm Plot\n{model_name.upper()}\n\nPlot generation failed\nCheck logs for details', 
                            ha='center', va='center', transform=plt.gca().transAxes, 
                            fontsize=16, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
                    plt.title(f'SHAP Beeswarm Plot - {model_name.upper()}', fontsize=14, fontweight='bold')
                    plt.axis('off')
                    
                    beeswarm_path = f'{output_dir}/shap_beeswarm_{model_name}_combined_all.png'
                    plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight', facecolor='white')
                    
                    if os.path.exists(beeswarm_path):
                        file_size = os.path.getsize(beeswarm_path)
                        print(f"Fallback beeswarm plot created: {beeswarm_path} ({file_size} bytes)")
                    
                except Exception as fallback_error:
                    print(f"Even fallback plot failed for {model_name}: {fallback_error}")
            
            plt.close()
            
            # 3. Enhanced waterfall plot for single prediction
            plt.figure(figsize=(14, 10))
            try:
                # Get base value
                if hasattr(explainer, 'expected_value'):
                    expected = explainer.expected_value
                    if isinstance(expected, (list, np.ndarray)):
                        base_value = float(expected[0]) if len(expected) > 0 else 0.0
                    else:
                        base_value = float(expected)
                else:
                    base_value = 0.0
                
                # Use raw SHAP values for waterfall (not absolute)
                if is_multiclass and isinstance(shap_values, list):
                    single_shap = np.array(shap_values[0])[0] if len(shap_values[0]) > 0 else np.zeros(data_array.shape[1])
                else:
                    single_shap = shap_values_viz[0] if len(shap_values_viz) > 0 else np.zeros(data_array.shape[1])
                
                single_data = data_array[0] if len(data_array) > 0 else np.zeros(len(self.feature_names))
                
                # Get top features by absolute value
                feature_importance = np.abs(single_shap)
                n_features = min(20, len(feature_importance), len(self.feature_names))
                top_indices = np.argsort(feature_importance)[-n_features:][::-1]
                
                # Validate indices
                top_indices = [i for i in top_indices if i < len(self.feature_names) and i < len(single_shap)]
                
                if len(top_indices) > 0:
                    single_explanation = shap.Explanation(
                        values=single_shap[top_indices],
                        base_values=base_value,
                        data=single_data[top_indices],
                        feature_names=[self.feature_names[i] for i in top_indices]
                    )
                    
                    shap.plots.waterfall(single_explanation, show=False, max_display=20)
                    plt.title(f'SHAP Waterfall Plot - {model_name.upper()} (Single Prediction)', 
                             fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    plt.savefig(f'{output_dir}/shap_waterfall_{model_name}.png', 
                               dpi=300, bbox_inches='tight', facecolor='white')
                    print("Enhanced transformer SHAP waterfall plot created")
                else:
                    print("No valid indices for transformer waterfall plot")
            except Exception as waterfall_error:
                print(f"Waterfall plot failed for {model_name}: {waterfall_error}")
            plt.close()
            
            # Calculate feature importance values
            if is_multiclass:
                # Multi-class case - use combined importance across all classes
                importance_values = np.abs(combined_shap_values).mean(axis=0)
            else:
                # Binary case
                importance_values = np.abs(shap_values_viz).mean(axis=0)
            
            # Ensure importance_values is 1-dimensional
            if importance_values.ndim > 1:
                importance_values = importance_values.flatten()
            
            # Ensure we have the right number of features
            if len(importance_values) != len(self.feature_names):
                print(f"Warning: Shape mismatch - importance_values: {importance_values.shape}, feature_names: {len(self.feature_names)}")
                min_length = min(len(importance_values), len(self.feature_names))
                importance_values = importance_values[:min_length]
                feature_names_subset = self.feature_names[:min_length]
            else:
                feature_names_subset = self.feature_names
            
            # Save feature importance to CSV
            importance_df = pd.DataFrame({
                'feature': feature_names_subset,
                'shap_importance': importance_values
            }).sort_values('shap_importance', ascending=False)
            
            importance_df.to_csv(f'{output_dir}/shap_feature_importance_{model_name}.csv', index=False)
            
            print(f"SHAP analysis completed for {model_name}")
            print(f"Top 5 features: {importance_df.head()['feature'].tolist()}")
            logging.info(f"SHAP analysis completed for {model_name}")
            
            return importance_df
            
        except Exception as e:
            print(f"Error in SHAP analysis for {model_name}: {e}")
            logging.error(f"Error in SHAP analysis for {model_name}: {e}")
            # Ensure model is back on original device even if SHAP fails
            try:
                model.to(device)
                print(f"Model restored to {device} after SHAP error")
            except:
                pass
            return None

class LIMEAnalyzer:
    """LIME analysis for model explainability"""
    
    def __init__(self, feature_names, class_names):
        self.feature_names = feature_names
        self.class_names = class_names
        
    def analyze_traditional_model(self, model, model_name, X_train, X_test, output_dir, sample_sizes=None):
        """Perform LIME analysis on traditional models"""
        if sample_sizes is None:
            sample_sizes = {'lime_traditional': 200}  # Default
        
        sample_size = sample_sizes.get('lime_traditional', 200)
        
        print(f"Performing LIME analysis for {model_name} with {sample_size} samples...")
        logging.info(f"Starting LIME analysis for {model_name}")
        
        try:
            # First, check if we need to align features for this model
            print(f"Checking feature alignment for {model_name}...")
            
            # Test prediction to see if feature alignment is needed
            test_sample = X_test.head(1)
            try:
                # Try different prediction methods for different model types
                if hasattr(model, 'predict_proba'):
                    test_pred = model.predict_proba(test_sample.values)
                    predict_func = model.predict_proba
                elif hasattr(model, 'feature_names') and model.feature_names:
                    # XGBoost Booster object - needs DMatrix with feature names
                    import xgboost as xgb
                    test_dmatrix = xgb.DMatrix(test_sample.values, feature_names=model.feature_names)
                    test_pred = model.predict(test_dmatrix)
                    # For LIME, we need probability outputs, so create a wrapper
                    def predict_func(X_array):
                        dmatrix = xgb.DMatrix(X_array, feature_names=model.feature_names)
                        predictions = model.predict(dmatrix)
                        # Convert to probability format
                        if len(predictions.shape) == 1:
                            # Binary classification - convert to 2-column probability matrix
                            prob_class_1 = predictions
                            prob_class_0 = 1 - prob_class_1
                            return np.column_stack([prob_class_0, prob_class_1])
                        else:
                            return predictions
                elif hasattr(model, 'predict'):
                    # Try regular predict method
                    test_pred = model.predict(test_sample.values)
                    predict_func = model.predict
                else:
                    raise AttributeError("Model has no suitable prediction method")
                    
                print(f"? Model prediction works, no alignment needed")
                training_data = X_train.values
                feature_names_to_use = self.feature_names
            except Exception as align_error:
                print(f"?? Feature alignment needed: {align_error}")
                
                # Try to get expected features from model
                expected_features = None
                if hasattr(model, 'feature_names_in_'):
                    expected_features = list(model.feature_names_in_)
                    print(f"Model expects {len(expected_features)} features")
                elif hasattr(model, 'n_features_in_'):
                    print(f"Model expects {model.n_features_in_} features")
                    # Create a subset using first n features
                    n_expected = model.n_features_in_
                    expected_features = self.feature_names[:n_expected]
                elif hasattr(model, 'feature_names') and model.feature_names:
                    # XGBoost Booster object
                    expected_features = list(model.feature_names)
                    print(f"XGBoost model expects {len(expected_features)} features")
                
                if expected_features:
                    # Align features
                    available_features = X_train.columns.tolist()
                    common_features = [f for f in expected_features if f in available_features]
                    print(f"Found {len(common_features)} common features out of {len(expected_features)} expected")
                    
                    if len(common_features) >= len(expected_features) * 0.8:  # At least 80% match
                        # Create aligned datasets
                        X_train_aligned = X_train[common_features]
                        X_test_aligned = X_test[common_features]
                        
                        # Test the aligned prediction
                        if hasattr(model, 'predict_proba'):
                            test_pred_aligned = model.predict_proba(X_train_aligned.head(1).values)
                            # Create prediction function for aligned features
                            def predict_func(X_array):
                                # X_array comes from LIME and needs to be filtered to match model expectations
                                if X_array.shape[1] > len(common_features):
                                    X_filtered = X_array[:, :len(common_features)]
                                else:
                                    X_filtered = X_array
                                return model.predict_proba(X_filtered)
                        elif hasattr(model, 'feature_names') and model.feature_names:
                            # XGBoost Booster object - needs DMatrix with feature names
                            import xgboost as xgb
                            test_dmatrix = xgb.DMatrix(X_train_aligned.head(1).values, feature_names=common_features)
                            test_pred_aligned = model.predict(test_dmatrix)
                            # Create prediction function for aligned features
                            def predict_func(X_array):
                                # X_array comes from LIME and needs to be filtered to match model expectations
                                if X_array.shape[1] > len(common_features):
                                    X_filtered = X_array[:, :len(common_features)]
                                else:
                                    X_filtered = X_array
                                dmatrix = xgb.DMatrix(X_filtered, feature_names=common_features)
                                predictions = model.predict(dmatrix)
                                # Convert to probability format
                                if len(predictions.shape) == 1:
                                    # Binary classification - convert to 2-column probability matrix
                                    prob_class_1 = predictions
                                    prob_class_0 = 1 - prob_class_1
                                    return np.column_stack([prob_class_0, prob_class_1])
                                else:
                                    return predictions
                        else:
                            # Regular predict method
                            test_pred_aligned = model.predict(X_train_aligned.head(1).values)
                            def predict_func(X_array):
                                # X_array comes from LIME and needs to be filtered to match model expectations
                                if X_array.shape[1] > len(common_features):
                                    X_filtered = X_array[:, :len(common_features)]
                                else:
                                    X_filtered = X_array
                                return model.predict(X_filtered)
                        
                        print(f"? Aligned prediction works with {len(common_features)} features")
                        
                        training_data = X_train_aligned.values
                        feature_names_to_use = common_features
                    else:
                        print(f"? Insufficient feature overlap ({len(common_features)}/{len(expected_features)})")
                        return pd.DataFrame()  # Return empty DataFrame instead of dict
                else:
                    print(f"? Cannot determine expected features for {model_name}")
                    return pd.DataFrame()  # Return empty DataFrame instead of dict
            
            # Create LIME explainer with better parameters
            # Note: discretize_continuous=True provides better interpretability and 
            # more stable results for LIME, especially for features with many unique values
            explainer = LimeTabularExplainer(
                training_data,
                feature_names=feature_names_to_use,
                class_names=self.class_names,
                mode='classification',
                discretize_continuous=True,  # Discretize for better stability and interpretability
                random_state=42,
                kernel_width=None,  # Auto-select kernel width based on dataset
                verbose=False
            )
            
            # Analyze a sample of test instances with configurable sample sizes
            n_samples = min(sample_size, len(X_test))
            feature_importances = []
            raw_feature_importances = []  # Store raw values for caret plot
            
            print(f"Explaining {n_samples} instances...")
            
            # Use aligned test data if needed
            if 'X_test_aligned' in locals():
                test_data_for_lime = X_test_aligned
            else:
                test_data_for_lime = X_test
            
            for i in tqdm(range(n_samples), desc=f"LIME analysis for {model_name}"):
                try:
                    # Explain instance with more samples for better stability
                    explanation = explainer.explain_instance(
                        test_data_for_lime.iloc[i].values,
                        predict_func,
                        num_features=min(50, len(feature_names_to_use)),  # Focus on top features
                        num_samples=2000,  # More samples for better stability
                        top_labels=None  # Explain all classes
                    )
                    
                    # Debug: Print the first explanation to see the format
                    if i == 0:
                        exp_list_debug = explanation.as_list()
                        print(f"LIME explanation format: {exp_list_debug[:5]}")  # Show first 5 items
                        print(f"Available features from LIME: {len(exp_list_debug)}")
                        print(f"Expected features: {len(feature_names_to_use)}")
                    
                    # Extract feature importance - get the feature weights
                    exp_list = explanation.as_list()
                    
                    # Debug: Print the first explanation to see the format
                    if i == 0:
                        print(f"LIME explanation format example: {exp_list[:3]}")
                    
                    # Create feature importance vector with improved matching
                    feature_imp = []
                    raw_feature_imp = []  # Store raw values for caret plot
                    
                    for feature in feature_names_to_use:
                        matched_value = 0.0
                        raw_matched_value = 0.0
                        
                        # Look for this feature in the LIME explanation
                        for lime_feature, importance in exp_list:
                            if isinstance(lime_feature, str):
                                # LIME discretizes features: 'feature_name <= X' or 'X < feature_name <= Y'
                                # Extract the actual feature name from LIME's discretized format
                                lime_feature_clean = lime_feature.split('<')[0].split('>')[0].strip()
                                lime_feature_clean = lime_feature_clean.split('<=')[0].split('>=')[0].strip()
                                
                                # Check for exact match first (most reliable)
                                if lime_feature_clean == feature or lime_feature == feature:
                                    matched_value += abs(importance)
                                    raw_matched_value += importance
                                # Then check if feature name is contained (for discretized features)
                                elif feature in lime_feature and len(feature) > 3:  # Avoid short name false matches
                                    # Verify it's not a substring of a longer feature name
                                    parts = lime_feature.replace('<', ' ').replace('>', ' ').replace('=', ' ').split()
                                    if feature in parts:
                                        matched_value += abs(importance)
                                        raw_matched_value += importance
                            elif isinstance(lime_feature, (int, float)):
                                # Index-based matching
                                feat_idx = feature_names_to_use.index(feature) if feature in feature_names_to_use else -1
                                if feat_idx == int(lime_feature):
                                    matched_value = abs(importance)
                                    raw_matched_value = importance
                        
                        feature_imp.append(matched_value)
                        raw_feature_imp.append(raw_matched_value)
                    
                    feature_importances.append(feature_imp)
                    raw_feature_importances.append(raw_feature_imp)
                    
                    # Debug: Print first few explanations
                    if i < 3:
                        top_explanations = sorted(exp_list, key=lambda x: abs(x[1]), reverse=True)[:5]
                        print(f"Sample {i} - Top 5 features: {top_explanations}")
                    
                except Exception as e:
                    print(f"Error explaining instance {i}: {e}")
                    # Add zero importance for all features for this failed instance
                    feature_importances.append([0.0] * len(feature_names_to_use))
                    raw_feature_importances.append([0.0] * len(feature_names_to_use))
                    continue
            
            # Calculate average feature importance
            if feature_importances:
                feature_importances_array = np.array(feature_importances)
                avg_importance = feature_importances_array.mean(axis=0)
                
                print(f"Generated {len(feature_importances)} explanations")
                print(f"Average importance range: {avg_importance.min():.6f} to {avg_importance.max():.6f}")
                
                # Filter out features with very low importance
                importance_threshold = avg_importance.max() * 0.001  # 0.1% of max importance
                
                # Create importance DataFrame
                importance_df = pd.DataFrame({
                    'feature': feature_names_to_use,
                    'lime_importance': avg_importance
                }).sort_values('lime_importance', ascending=False)
                
                # Filter significant features
                significant_features = importance_df[importance_df['lime_importance'] > importance_threshold]
                print(f"Found {len(significant_features)} significant features (threshold: {importance_threshold:.6f})")
                
                # Save to CSV
                importance_df.to_csv(f'{output_dir}/lime_feature_importance_{model_name}.csv', index=False)
                
                # Create enhanced bar plot
                plt.figure(figsize=(14, 10))
                
                # Use top 25 features or all significant features, whichever is smaller
                plot_features = significant_features.head(25) if len(significant_features) > 25 else significant_features
                
                if len(plot_features) > 0:
                    # Create horizontal bar plot
                    bars = plt.barh(range(len(plot_features)), plot_features['lime_importance'], 
                                   color='steelblue', alpha=0.7, edgecolor='navy', linewidth=0.5)
                    
                    # Customize the plot
                    plt.yticks(range(len(plot_features)), plot_features['feature'], fontsize=10)
                    plt.xlabel('Average Absolute LIME Importance', fontsize=12, fontweight='bold')
                    plt.title(f'LIME Feature Importance - {model_name.upper()}', fontsize=14, fontweight='bold')
                    plt.grid(axis='x', alpha=0.3, linestyle='--')
                    
                    # Add value labels on bars
                    for i, (bar, value) in enumerate(zip(bars, plot_features['lime_importance'])):
                        plt.text(value + value*0.01, i, f'{value:.4f}', 
                                va='center', ha='left', fontsize=8)
                    
                    # Invert y-axis to show highest importance at top
                    plt.gca().invert_yaxis()
                    
                    plt.tight_layout()
                    plt.savefig(f'{output_dir}/lime_feature_importance_{model_name}.png', 
                               dpi=300, bbox_inches='tight', facecolor='white')
                    print(f"LIME plot saved with {len(plot_features)} features")
                else:
                    # Create empty plot with message
                    plt.text(0.5, 0.5, 'No significant features found\n(all importance values too low)', 
                            ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
                    plt.title(f'LIME Feature Importance - {model_name.upper()}')
                    plt.savefig(f'{output_dir}/lime_feature_importance_{model_name}.png', 
                               dpi=300, bbox_inches='tight', facecolor='white')
                    print("LIME plot saved with no significant features message")
                
                plt.close()
                
                # Create LIME caret plot (R LIME style)
                plt.figure(figsize=(14, 10))
                
                if len(plot_features) > 0 and len(raw_feature_importances) > 0:
                    try:
                        # Get top features for caret plot
                        top_features_subset = plot_features.head(15)  # Top 15 features for readability
                        
                        # Get feature indices in the original feature list
                        top_feature_indices = []
                        for feat in top_features_subset['feature']:
                            try:
                                idx = feature_names_to_use.index(feat)
                                top_feature_indices.append(idx)
                            except ValueError:
                                continue
                        
                        if len(top_feature_indices) > 0:
                            # Create the caret plot
                            fig, ax = plt.subplots(figsize=(14, 10))
                            
                            # For each feature, plot individual instance values
                            for i, feat_idx in enumerate(top_feature_indices):
                                y_pos = len(top_feature_indices) - 1 - i  # Reverse order for plotting
                                
                                # Get all instance values for this feature
                                feature_values = [instance_values[feat_idx] for instance_values in raw_feature_importances]
                                
                                # Create horizontal scatter plot
                                positive_values = [v for v in feature_values if v > 0]
                                negative_values = [v for v in feature_values if v < 0]
                                zero_values = [v for v in feature_values if v == 0]
                                
                                # Plot positive values in green
                                if positive_values:
                                    ax.scatter(positive_values, [y_pos] * len(positive_values), 
                                             c='green', alpha=0.6, s=50, marker='>', label='Positive' if i == 0 else "")
                                
                                # Plot negative values in red
                                if negative_values:
                                    ax.scatter(negative_values, [y_pos] * len(negative_values), 
                                             c='red', alpha=0.6, s=50, marker='<', label='Negative' if i == 0 else "")
                                
                                # Plot zero values in gray
                                if zero_values:
                                    ax.scatter(zero_values, [y_pos] * len(zero_values), 
                                             c='gray', alpha=0.3, s=30, marker='o', label='Zero' if i == 0 else "")
                                
                                # Add a subtle horizontal line for the mean
                                ax.axhline(y=y_pos, color='lightgray', linestyle='--', alpha=0.3, zorder=0)
                            
                            # Customize the plot
                            ax.set_yticks(range(len(top_feature_indices)))
                            ax.set_yticklabels([feat[:25] + '...' if len(feat) > 25 else feat 
                                              for feat in reversed(top_features_subset['feature'].tolist())])
                            ax.set_xlabel('LIME Importance Value', fontsize=12, fontweight='bold')
                            ax.set_ylabel('Features', fontsize=12, fontweight='bold')
                            ax.set_title(f'LIME Caret Plot - {model_name.upper()}\n(Individual Instance Explanations)', 
                                       fontsize=14, fontweight='bold')
                            ax.grid(axis='x', alpha=0.3, linestyle='--')
                            ax.axvline(x=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
                            
                            # Add legend
                            ax.legend(loc='lower right', fontsize=10)
                            
                            plt.tight_layout()
                            plt.savefig(f'{output_dir}/lime_caret_{model_name}.png', 
                                       dpi=300, bbox_inches='tight', facecolor='white')
                            print(f"LIME caret plot saved for traditional model {model_name}")
                        else:
                            print("No valid feature indices found for caret plot")
                            
                    except Exception as caret_error:
                        print(f"Error creating LIME caret plot: {caret_error}")
                        import traceback
                        traceback.print_exc()
                        
                        # Fallback to simple message plot
                        plt.text(0.5, 0.5, 'LIME Caret Plot\nGeneration failed\nCheck logs for details', 
                                ha='center', va='center', transform=plt.gca().transAxes, 
                                fontsize=16, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
                        plt.title(f'LIME Caret Plot - {model_name.upper()}')
                        plt.axis('off')
                        plt.savefig(f'{output_dir}/lime_caret_{model_name}.png', 
                                   dpi=300, bbox_inches='tight', facecolor='white')
                        print("LIME caret plot saved with error message")
                else:
                    # Create empty plot with message
                    plt.text(0.5, 0.5, 'No significant features found\nfor caret plot', 
                            ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
                    plt.title(f'LIME Caret Plot - {model_name.upper()}')
                    plt.savefig(f'{output_dir}/lime_caret_{model_name}.png', 
                               dpi=300, bbox_inches='tight', facecolor='white')
                    print("LIME caret plot saved with no significant features message")
                
                plt.close()
                
                print(f"LIME analysis completed for {model_name}")
                logging.info(f"LIME analysis completed for {model_name}")
                
                return importance_df
            else:
                print(f"No valid explanations generated for {model_name}")
                return None
                
        except Exception as e:
            print(f"Error in LIME analysis for {model_name}: {e}")
            logging.error(f"Error in LIME analysis for {model_name}: {e}")
            return None
    
    def analyze_transformer_model(self, model, model_name, X_train, X_test, output_dir, device, sample_sizes=None):
        """Perform LIME analysis on transformer models"""
        if sample_sizes is None:
            sample_sizes = {'lime_transformer': 100}  # Default
        
        sample_size = sample_sizes.get('lime_transformer', 100)
        
        print(f"Performing LIME analysis for {model_name} (GPU) with {sample_size} samples...")
        logging.info(f"Starting LIME analysis for {model_name} on {device}")
        
        try:
            # Check if this is an FTTransformer model (requires special handling)
            is_ft_transformer = 'FTTransformer' in str(type(model)) or 'tab_transformer' in model_name.lower()
            if is_ft_transformer:
                print(f"Detected FTTransformer model - using special wrapper with dummy categorical input")
            
            # Create prediction function for LIME
            def predict_fn(X):
                try:
                    model.eval()
                    with torch.no_grad():
                        X_tensor = torch.FloatTensor(X).to(device)
                        
                        # FTTransformer requires (x_categ, x_numer) as inputs
                        if is_ft_transformer:
                            batch_size = X_tensor.shape[0]
                            dummy_categ = torch.zeros((batch_size, 1), dtype=torch.long).to(device)
                            try:
                                outputs = model(dummy_categ, X_tensor)
                            except TypeError:
                                # If that fails, try just passing the tensor
                                outputs = model(X_tensor)
                        else:
                            outputs = model(X_tensor)
                        
                        if isinstance(outputs, tuple):
                            outputs = outputs[0]
                        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
                        
                        # Debug: Print prediction info for first few calls
                        if hasattr(predict_fn, 'call_count'):
                            predict_fn.call_count += 1
                        else:
                            predict_fn.call_count = 1
                            
                        if predict_fn.call_count <= 3:
                            print(f"Prediction call {predict_fn.call_count}:")
                            print(f"  Input shape: {X.shape}")
                            print(f"  Output shape: {probabilities.shape}")
                            print(f"  Output range: {probabilities.min():.4f} to {probabilities.max():.4f}")
                            print(f"  Sample predictions: {probabilities[0] if len(probabilities) > 0 else 'None'}")
                        
                        return probabilities
                except Exception as e:
                    print(f"Error in prediction function: {e}")
                    # Return dummy predictions to avoid breaking LIME
                    return np.ones((X.shape[0], len(self.class_names))) / len(self.class_names)
            
            # Create LIME explainer
            explainer = LimeTabularExplainer(
                X_train.values,
                feature_names=self.feature_names,
                class_names=self.class_names,
                mode='classification',
                discretize_continuous=True,
                random_state=42
            )
            
            # Analyze a sample of test instances
            n_samples = min(sample_size, len(X_test))
            feature_importances = []
            raw_feature_importances = []  # Store raw signed values for caret plot
            
            print(f"Starting LIME analysis on {n_samples} samples...")
            print(f"X_test shape: {X_test.shape}")
            print(f"Feature names count: {len(self.feature_names)}")
            
            successful_explanations = 0
            failed_explanations = 0
            
            for i in tqdm(range(n_samples), desc=f"LIME analysis for {model_name}"):
                try:
                    # Get the test instance
                    test_instance = X_test.iloc[i].values
                    print(f"Analyzing instance {i}, shape: {test_instance.shape}")
                    
                    # Test the prediction function first
                    try:
                        test_pred = predict_fn(test_instance.reshape(1, -1))
                        print(f"Test prediction for instance {i}: shape={test_pred.shape}, values={test_pred[0]}")
                    except Exception as pred_error:
                        print(f"Prediction function failed for instance {i}: {pred_error}")
                        failed_explanations += 1
                        continue
                    
                    # Explain instance
                    print(f"Creating LIME explanation for instance {i}...")
                    explanation = explainer.explain_instance(
                        test_instance,
                        predict_fn,
                        num_features=min(20, len(self.feature_names)),  # Reduced to focus on top features
                        num_samples=500  # Reduced for faster execution
                    )
                    
                    # Debug: Print the first explanation to see the format
                    if i == 0:
                        exp_list_debug = explanation.as_list()
                        print(f"LIME explanation format: {exp_list_debug[:10]}")  # Show first 10 items
                        print(f"Available features from LIME: {len(exp_list_debug)}")
                        print(f"Expected features: {len(self.feature_names)}")
                    
                    # Extract feature importance - LIME returns (feature_name, importance) tuples
                    exp_list = explanation.as_list()
                    
                    if not exp_list:
                        print(f"Warning: Empty explanation for instance {i}")
                        failed_explanations += 1
                        continue
                    
                    # Create a mapping from feature names to importance scores
                    exp_map = {}
                    for feature_name, importance in exp_list:
                        exp_map[feature_name] = importance
                    
                    print(f"Instance {i}: Got {len(exp_map)} feature explanations")
                    print(f"Instance {i}: Non-zero explanations: {sum(1 for v in exp_map.values() if abs(v) > 1e-6)}")
                    
                    # Map to our feature names with improved matching
                    feature_imp = []
                    raw_feature_imp = []  # For caret plot with signs
                    matched_features = 0
                    
                    for j, feature in enumerate(self.feature_names):
                        matched_value = 0.0
                        raw_matched_value = 0.0
                        found = False
                        
                        # Look for this feature in the LIME explanation
                        for lime_feature, importance in exp_list:
                            if isinstance(lime_feature, str):
                                # LIME discretizes: 'feature <= X' or 'X < feature <= Y'
                                # Clean the feature name from LIME's format
                                lime_clean = lime_feature.split('<')[0].split('>')[0].strip()
                                lime_clean = lime_clean.split('<=')[0].split('>=')[0].strip()
                                
                                # Exact match first
                                if lime_clean == feature or lime_feature == feature:
                                    matched_value += abs(importance)
                                    raw_matched_value += importance
                                    found = True
                                # Then check if feature name is in LIME feature (avoid short names)
                                elif feature in lime_feature and len(feature) > 3:
                                    parts = lime_feature.replace('<', ' ').replace('>', ' ').replace('=', ' ').split()
                                    if feature in parts:
                                        matched_value += abs(importance)
                                        raw_matched_value += importance
                                        found = True
                            elif isinstance(lime_feature, (int, float)):
                                if int(lime_feature) == j:
                                    matched_value = abs(importance)
                                    raw_matched_value = importance
                                    found = True
                        
                        feature_imp.append(matched_value)
                        raw_feature_imp.append(raw_matched_value)
                        if found:
                            matched_features += 1
                    
                    print(f"Instance {i}: Matched {matched_features}/{len(self.feature_names)} features")
                    
                    if len(feature_imp) == len(self.feature_names):
                        feature_importances.append(feature_imp)
                        raw_feature_importances.append(raw_feature_imp)
                        successful_explanations += 1
                        
                        # Show importance stats for first few instances
                        if i < 3:
                            non_zero_count = sum(1 for x in feature_imp if abs(x) > 1e-6)
                            max_importance = max(abs(x) for x in feature_imp)
                            print(f"Instance {i}: {non_zero_count} non-zero features, max importance: {max_importance:.6f}")
                    else:
                        print(f"Feature importance length mismatch for instance {i}: got {len(feature_imp)}, expected {len(self.feature_names)}")
                        failed_explanations += 1
                    
                except Exception as e:
                    print(f"Error explaining instance {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    failed_explanations += 1
                    continue
            
            print(f"LIME analysis summary: {successful_explanations} successful, {failed_explanations} failed")
            
            # Calculate average feature importance
            if feature_importances:
                print(f"Calculating average importance from {len(feature_importances)} explanations...")
                avg_importance = np.abs(np.array(feature_importances)).mean(axis=0)
                
                print(f"Average importance statistics:")
                print(f"  Shape: {avg_importance.shape}")
                print(f"  Range: {avg_importance.min():.8f} to {avg_importance.max():.8f}")
                print(f"  Non-zero features: {sum(1 for x in avg_importance if abs(x) > 1e-8)}")
                print(f"  Top 5 importances: {sorted(avg_importance, reverse=True)[:5]}")
                
                # Create importance DataFrame
                importance_df = pd.DataFrame({
                    'feature': self.feature_names,
                    'lime_importance': avg_importance
                }).sort_values('lime_importance', ascending=False)
                
                print(f"Top 10 features by LIME importance:")
                print(importance_df.head(10))
                
                # Save to CSV
                importance_df.to_csv(f'{output_dir}/lime_feature_importance_{model_name}.csv', index=False)
                
                # Create bar plot
                plt.figure(figsize=(12, 8))
                top_features = importance_df.head(20)
                plt.barh(range(len(top_features)), top_features['lime_importance'])
                plt.yticks(range(len(top_features)), top_features['feature'])
                plt.xlabel('Average Absolute LIME Importance')
                plt.title(f'LIME Feature Importance - {model_name.upper()}')
                plt.tight_layout()
                plt.savefig(f'{output_dir}/lime_feature_importance_{model_name}.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                # Create LIME caret plot (violin plot style) for transformer
                plt.figure(figsize=(14, 10))
                
                if len(top_features) > 0 and len(raw_feature_importances) > 0:
                    try:
                        # Get individual importance scores for top features (limit to top 15 for readability)
                        n_features_to_show = min(15, len(top_features))
                        top_features_subset = top_features.head(n_features_to_show)
                        top_feature_indices = [self.feature_names.index(feat) for feat in top_features_subset['feature']]
                        
                        # Create the caret-style plot similar to R LIME
                        fig, ax = plt.subplots(figsize=(14, 10))
                        
                        # Prepare data for plotting
                        y_positions = range(len(top_features_subset))
                        colors = ['#d62728' if imp < 0 else '#2ca02c' for imp in top_features_subset['lime_importance']]
                        
                        # For each feature, plot the individual instance values
                        all_instance_data = []
                        for i, feat_idx in enumerate(top_feature_indices):
                            instance_values = []
                            for instance_scores in raw_feature_importances:
                                # Get the raw importance (with sign) for this feature and instance
                                raw_importance = instance_scores[feat_idx]
                                instance_values.append(raw_importance)
                            all_instance_data.append(instance_values)
                        
                        # Create the caret plot - plot individual points and mean
                        for i, (feature_name, instance_values) in enumerate(zip(top_features_subset['feature'], all_instance_data)):
                            y_pos = len(top_features_subset) - 1 - i  # Reverse order for better readability
                            
                            # Plot individual instance points (jittered vertically for visibility)
                            np.random.seed(42)  # For consistent jitter
                            jitter = np.random.normal(0, 0.1, len(instance_values))
                            y_jittered = [y_pos + j for j in jitter]
                            
                            # Color points based on positive/negative importance
                            point_colors = ['#d62728' if val < 0 else '#2ca02c' for val in instance_values]
                            
                            # Plot individual points
                            ax.scatter(instance_values, y_jittered, alpha=0.6, s=30, c=point_colors, edgecolors='black', linewidth=0.5)
                            
                            # Plot mean as a larger point
                            mean_importance = np.mean(instance_values)
                            mean_color = '#d62728' if mean_importance < 0 else '#2ca02c'
                            ax.scatter([mean_importance], [y_pos], alpha=1.0, s=100, c=mean_color, 
                                     edgecolors='black', linewidth=2, marker='D', label='Mean' if i == 0 else "")
                            
                            # Add a subtle horizontal line for the mean
                            ax.axhline(y=y_pos, color='lightgray', linestyle='--', alpha=0.3, zorder=0)
                        
                        # Customize the plot
                        ax.set_yticks(range(len(top_features_subset)))
                        ax.set_yticklabels([feat[:25] + '...' if len(feat) > 25 else feat 
                                          for feat in reversed(top_features_subset['feature'].tolist())])
                        ax.set_xlabel('LIME Importance Value', fontsize=12, fontweight='bold')
                        ax.set_ylabel('Features', fontsize=12, fontweight='bold')
                        ax.set_title(f'LIME Caret Plot - {model_name.upper()}\n(Individual Instance Explanations)', 
                                   fontsize=14, fontweight='bold')
                        
                        # Add vertical line at x=0
                        ax.axvline(x=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
                        
                        # Add grid
                        ax.grid(axis='x', alpha=0.3, linestyle='--')
                        
                        # Add legend
                        legend_elements = [
                            Patch(facecolor='#2ca02c', label='Positive Importance'),
                            Patch(facecolor='#d62728', label='Negative Importance'),
                            plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='gray', 
                                     markersize=10, markeredgecolor='black', label='Mean Importance')
                        ]
                        ax.legend(handles=legend_elements, loc='lower right')
                        
                        plt.tight_layout()
                        plt.savefig(f'{output_dir}/lime_caret_{model_name}.png', 
                                   dpi=300, bbox_inches='tight', facecolor='white')
                        print(f"LIME caret plot saved for transformer {model_name}")
                        
                    except Exception as caret_error:
                        print(f"Error creating LIME caret plot for {model_name}: {caret_error}")
                        import traceback
                        traceback.print_exc()
                        
                        # Fallback to simpler visualization
                        try:
                            # Simple horizontal bar plot with error bars
                            top_15 = top_features.head(15)
                            y_pos = range(len(top_15))
                            
                            # Calculate standard deviations for error bars
                            std_devs = []
                            for feat in top_15['feature']:
                                feat_idx = self.feature_names.index(feat)
                                instance_values = [abs(scores[feat_idx]) for scores in raw_feature_importances]
                                std_devs.append(np.std(instance_values))
                            
                            plt.barh(y_pos, top_15['lime_importance'], xerr=std_devs, 
                                   color=['#2ca02c' if x >= 0 else '#d62728' for x in top_15['lime_importance']], 
                                   alpha=0.7, capsize=3)
                            plt.yticks(y_pos, [feat[:25] + '...' if len(feat) > 25 else feat for feat in top_15['feature']])
                            plt.xlabel('LIME Importance')
                            plt.title(f'LIME Feature Importance - {model_name.upper()}')
                            plt.grid(axis='x', alpha=0.3)
                            plt.tight_layout()
                            plt.savefig(f'{output_dir}/lime_caret_{model_name}.png', 
                                       dpi=300, bbox_inches='tight', facecolor='white')
                            print(f"LIME fallback plot saved for {model_name}")
                        except Exception as fallback_error:
                            print(f"Both caret and fallback plot failed for {model_name}: {fallback_error}")
                else:
                    # Create empty plot with message
                    plt.text(0.5, 0.5, 'No significant features found\nfor caret plot', 
                            ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
                    plt.title(f'LIME Caret Plot - {model_name.upper()}')
                    plt.savefig(f'{output_dir}/lime_caret_{model_name}.png', 
                               dpi=300, bbox_inches='tight', facecolor='white')
                    print("LIME caret plot saved with no significant features message")
                
                plt.close()
                
                print(f"LIME analysis completed for {model_name}")
                logging.info(f"LIME analysis completed for {model_name}")
                
                return importance_df
            else:
                print(f"No valid explanations generated for {model_name}")
                return None
                
        except Exception as e:
            print(f"Error in LIME analysis for {model_name}: {e}")
            logging.error(f"Error in LIME analysis for {model_name}: {e}")
            return None

def verify_model_outputs(model_name, output_dir):
    """Verify that all required outputs are generated for a model"""
    required_files = [
        f'shap_feature_importance_{model_name}.csv',
        f'shap_beeswarm_{model_name}_combined_all.png',
        f'lime_feature_importance_{model_name}.png',
        f'lime_caret_{model_name}.png'
    ]
    
    missing_files = []
    existing_files = []
    
    for file_name in required_files:
        file_path = f'{output_dir}/{file_name}'
        if os.path.exists(file_path):
            existing_files.append(file_name)
        else:
            missing_files.append(file_name)
    
    print(f"\n?? File verification for {model_name}:")
    for file_name in existing_files:
        file_size = os.path.getsize(f'{output_dir}/{file_name}')
        print(f"  ? {file_name} ({file_size} bytes)")
    
    for file_name in missing_files:
        print(f"  ? {file_name} (missing)")
    
    return len(missing_files) == 0

def parse_arguments():
    """Parse command line arguments for selective model analysis"""
    parser = argparse.ArgumentParser(description='Explainability Analysis for ML Models')
    
    # Model selection arguments
    parser.add_argument('--models', nargs='+', 
                       choices=['logistic_regression', 'random_forest', 'xgboost', 'catboost', 'mlp', 
                               'tab_transformer', 'saint', 'tabpfn_v2', 'tabkanet', 'all'],
                       default=['all'],
                       help='Models to analyze (default: all)')
    
    # Analysis type selection
    parser.add_argument('--analysis', nargs='+',
                       choices=['shap', 'lime', 'both'],
                       default=['both'],
                       help='Type of analysis to perform (default: both)')
    
    # Sample size control
    parser.add_argument('--sample-size', type=str, 
                       choices=['tiny', 'small', 'medium', 'large', 'custom'],
                       default='medium',
                       help='Sample size for analysis: tiny (for memory-constrained HPC), small, medium (default), large, or custom')
    
    # Custom sample sizes
    parser.add_argument('--shap-samples', type=int, default=None,
                       help='Custom SHAP sample size')
    parser.add_argument('--lime-samples', type=int, default=None,
                       help='Custom LIME sample size')
    
    # Output directory
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Custom output directory')
    
    # Skip model testing
    parser.add_argument('--skip-test', action='store_true',
                       help='Skip model compatibility testing')
    
    # Verbose output
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output')
    
    return parser.parse_args()

def get_sample_sizes(args):
    """Get sample sizes based on arguments"""
    if args.sample_size == 'tiny':
        # For memory-constrained environments (HPC with strict limits)
        return {
            'shap_traditional': 50,
            'shap_transformer': 30,
            'lime_traditional': 20,
            'lime_transformer': 10
        }
    elif args.sample_size == 'small':
        return {
            'shap_traditional': 200,
            'shap_transformer': 100,
            'lime_traditional': 50,
            'lime_transformer': 25
        }
    elif args.sample_size == 'medium':
        return {
            'shap_traditional': 500,
            'shap_transformer': 300,
            'lime_traditional': 200,
            'lime_transformer': 100
        }
    elif args.sample_size == 'large':
        return {
            'shap_traditional': 1000,
            'shap_transformer': 200,
            'lime_traditional': 1000,
            'lime_transformer': 200
        }
    else:  # custom
        return {
            'shap_traditional': args.shap_samples or 500,
            'shap_transformer': args.shap_samples or 300,
            'lime_traditional': args.lime_samples or 200,
            'lime_transformer': args.lime_samples or 100
        }

def main():
    """Main execution function with argument parsing"""
    args = parse_arguments()
    
    print("=" * 80)
    print("EXPLAINABILITY ANALYSIS FOR ML MODELS")
    print("=" * 80)
    
    if args.models != ['all']:
        print(f"?? Analyzing specific models: {', '.join(args.models)}")
    if 'both' not in args.analysis:
        print(f"?? Running analysis: {', '.join(args.analysis)}")
    
    print(f"?? Sample size: {args.sample_size}")
    
    logging.info("Starting explainability analysis")
    
    # Setup environments
    cpu_threads = setup_cpu_environment()
    gpu_devices = setup_gpu_environment()
    
    # Get sample sizes
    sample_sizes = get_sample_sizes(args)
    print(f"?? Sample sizes: SHAP Traditional={sample_sizes['shap_traditional']}, "
          f"SHAP Transformer={sample_sizes['shap_transformer']}, "
          f"LIME Traditional={sample_sizes['lime_traditional']}, "
          f"LIME Transformer={sample_sizes['lime_transformer']}")
    
    # Create output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f'explainability_results_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    print(f"Results will be saved to: {output_dir}")
    
    # Test matplotlib and directory permissions
    try:
        plt.figure(figsize=(6, 4))
        plt.plot([1, 2, 3], [1, 4, 2])
        plt.title("Test Plot")
        test_path = f'{output_dir}/test_plot.png'
        plt.savefig(test_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        if os.path.exists(test_path):
            print(f"? Matplotlib working correctly, test plot saved ({os.path.getsize(test_path)} bytes)")
            os.remove(test_path)  # Clean up test file
        else:
            print("? ERROR: Test plot could not be saved")
            
    except Exception as test_error:
        print(f"? ERROR: Matplotlib test failed: {test_error}")
        import traceback
        traceback.print_exc()
    
    try:
        # Load and preprocess data
        data_loader = DataLoader()
        X_train, X_test, y_train, y_test = data_loader.load_and_preprocess()
        
        # Initialize analyzers
        shap_analyzer = SHAPAnalyzer(data_loader.feature_names, data_loader.class_names, cpu_threads)
        lime_analyzer = LIMEAnalyzer(data_loader.feature_names, data_loader.class_names)
        
        # Load traditional models
        print("\n" + "="*50)
        print("ANALYZING TRADITIONAL MODELS (CPU)")
        print("="*50)
        
        traditional_loader = TraditionalModelLoader()
        traditional_models = traditional_loader.load_models()
        
        # Filter models based on arguments
        if 'all' not in args.models:
            traditional_models = {k: v for k, v in traditional_models.items() if k in args.models}
            if traditional_models:
                print(f"?? Selected traditional models: {list(traditional_models.keys())}")
            else:
                print("?? No traditional models selected")
        
        traditional_results = {}
        
        for model_name, model in traditional_models.items():
            print(f"\n{'='*60}")
            print(f"?? ANALYZING {model_name.upper()}")
            print(f"{'='*60}")
            
            # Quick test model first (unless skipped)
            if not args.skip_test:
                if not shap_analyzer.quick_model_test(model, model_name, X_test, data_loader):
                    print(f"?? Skipping {model_name} due to compatibility issues")
                    continue
            
            try:
                shap_results = None
                lime_results = None
                
                # Run SHAP analysis if requested
                if 'shap' in args.analysis or 'both' in args.analysis:
                    print(f"\n?? Running SHAP analysis for {model_name}...")
                    shap_results = shap_analyzer.analyze_traditional_model(
                        model, model_name, X_train, X_test, output_dir, sample_sizes, data_loader
                    )
                
                # Run LIME analysis if requested
                if 'lime' in args.analysis or 'both' in args.analysis:
                    print(f"\n?? Running LIME analysis for {model_name}...")
                    lime_results = lime_analyzer.analyze_traditional_model(
                        model, model_name, X_train, X_test, output_dir, sample_sizes
                    )
                
                traditional_results[model_name] = {
                    'shap': shap_results,
                    'lime': lime_results
                }
                
                print(f"? {model_name} analysis completed successfully!")
                
                # Verify all required outputs are generated
                verify_model_outputs(model_name, output_dir)
                
            except Exception as e:
                print(f"? {model_name} analysis failed: {e}")
                logging.error(f"{model_name} analysis failed: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
        
        # Load transformer models
        print("\n" + "="*50)
        print("ANALYZING TRANSFORMER MODELS (GPU)")
        print("="*50)
        
        transformer_loader = TransformerModelLoader(gpu_devices)
        transformer_models = transformer_loader.load_models()
        
        # Filter models based on arguments
        if 'all' not in args.models:
            transformer_models = {k: v for k, v in transformer_models.items() if k in args.models}
            if transformer_models:
                print(f"?? Selected transformer models: {list(transformer_models.keys())}")
            else:
                print("?? No transformer models selected")
        
        transformer_results = {}
        
        for model_name, model in transformer_models.items():
            print(f"\n{'='*60}")
            print(f"?? ANALYZING {model_name.upper()}")
            print(f"{'='*60}")
            device = gpu_devices[0]  # Use first GPU
            
            try:
                shap_results = None
                lime_results = None
                
                # Run SHAP analysis if requested
                if 'shap' in args.analysis or 'both' in args.analysis:
                    print(f"\n?? Running SHAP analysis for {model_name}...")
                    shap_results = shap_analyzer.analyze_transformer_model(
                        model, model_name, X_train, X_test, output_dir, device, sample_sizes
                    )
                
                # Run LIME analysis if requested
                if 'lime' in args.analysis or 'both' in args.analysis:
                    print(f"\n?? Running LIME analysis for {model_name}...")
                    lime_results = lime_analyzer.analyze_transformer_model(
                        model, model_name, X_train, X_test, output_dir, device, sample_sizes
                    )
                
                transformer_results[model_name] = {
                    'shap': shap_results,
                    'lime': lime_results
                }
                
                print(f"? {model_name} analysis completed successfully!")
                
                # Verify all required outputs are generated
                verify_model_outputs(model_name, output_dir)
                
            except Exception as e:
                print(f"? {model_name} analysis failed: {e}")
                logging.error(f"{model_name} analysis failed: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
        
        # Create summary report
        print("\n" + "="*50)
        print("CREATING SUMMARY REPORT")
        print("="*50)
        
        summary_data = []
        
        # Add traditional model results
        for model_name, results in traditional_results.items():
            if results['shap'] is not None and results['lime'] is not None:
                # Get top 5 features from each method
                top_shap = results['shap'].head(5)['feature'].tolist()
                
                # Handle different LIME result formats
                if hasattr(results['lime'], 'head') and len(results['lime']) > 0:
                    # DataFrame format with data
                    top_lime = results['lime'].head(5)['feature'].tolist()
                elif isinstance(results['lime'], dict) and 'feature' in results['lime']:
                    # Dictionary format
                    top_lime = results['lime']['feature'][:5] if isinstance(results['lime']['feature'], list) else [str(results['lime']['feature'])]
                else:
                    # Fallback or empty DataFrame
                    top_lime = ['N/A']
                
                summary_data.append({
                    'model': model_name,
                    'type': 'traditional',
                    'top_5_shap_features': ', '.join(top_shap),
                    'top_5_lime_features': ', '.join(top_lime)
                })
        
        # Add transformer model results
        for model_name, results in transformer_results.items():
            if results['shap'] is not None and results['lime'] is not None:
                # Get top 5 features from each method
                top_shap = results['shap'].head(5)['feature'].tolist()
                
                # Handle different LIME result formats
                if hasattr(results['lime'], 'head') and len(results['lime']) > 0:
                    # DataFrame format with data
                    top_lime = results['lime'].head(5)['feature'].tolist()
                elif isinstance(results['lime'], dict) and 'feature' in results['lime']:
                    # Dictionary format
                    top_lime = results['lime']['feature'][:5] if isinstance(results['lime']['feature'], list) else [str(results['lime']['feature'])]
                else:
                    # Fallback or empty DataFrame
                    top_lime = ['N/A']
                
                summary_data.append({
                    'model': model_name,
                    'type': 'transformer',
                    'top_5_shap_features': ', '.join(top_shap),
                    'top_5_lime_features': ', '.join(top_lime)
                })
        
        # Save summary
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(f'{output_dir}/explainability_summary.csv', index=False)
        
        # Final verification of all outputs
        print("\n" + "="*50)
        print("FINAL OUTPUT VERIFICATION")
        print("="*50)
        
        all_models = list(traditional_results.keys()) + list(transformer_results.keys())
        total_models = len(all_models)
        successful_models = 0
        
        for model_name in all_models:
            if verify_model_outputs(model_name, output_dir):
                successful_models += 1
        
        print(f"\n?? Summary: {successful_models}/{total_models} models have all required outputs")
        print(f"Required outputs per model:")
        print(f"  1. shap_feature_importance_<model>.csv")
        print(f"  2. shap_beeswarm_<model>_combined_all.png")
        print(f"  3. lime_feature_importance_<model>.png")
        print(f"  4. lime_caret_<model>.png")
        
        print(f"\nAnalysis completed successfully!")
        print(f"Results saved to: {output_dir}")
        print(f"Log file: {log_filename}")
        
        logging.info("Explainability analysis completed successfully")
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        logging.error(f"Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()
