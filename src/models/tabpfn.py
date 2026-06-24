import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import time
import logging
import pickle
import warnings
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
import math
import os
import argparse

def parse_args():
    """Parse command line arguments for training configuration."""
    parser = argparse.ArgumentParser(description='TabPFN v2 Model Training for Attack Classification')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='UNSW_NB15_combined_dataset.csv',
                        help='Path to the dataset CSV file')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Fraction of data to use for testing (default: 0.2)')
    
    # Model architecture parameters
    parser.add_argument('--d_model', type=int, default=256,
                        help='Model dimension (default: 256)')
    parser.add_argument('--nhead', type=int, default=16,
                        help='Number of attention heads (default: 16)')
    parser.add_argument('--num_layers', type=int, default=8,
                        help='Number of transformer layers (default: 8)')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate (default: 0.1)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=300,
                        help='Number of training epochs (default: 300)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training (default: 64)')
    parser.add_argument('--learning_rate', '--lr', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (default: 10)')
    
    # Other parameters
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--save_dir', type=str, default='.',
                        help='Directory to save model and results (default: current directory)')
    
    return parser.parse_args()

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Helper functions for model output directory
def create_model_output_dir(base_dir='.', model_name='TabPFN'):
    """Create output directory for model artifacts"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_output_dir = os.path.join(base_dir, f'{model_name}_{timestamp}')
    os.makedirs(model_output_dir, exist_ok=True)
    print(f"Created output directory: {model_output_dir}")
    return model_output_dir

def update_training_plots(metrics_history, model_dir, epoch, model_name='TabPFN'):
    """Update and save training plots after each epoch"""
    plt.ioff()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{model_name} Training Progress - Epoch {epoch}', fontsize=16, fontweight='bold')
    
    epochs_range = range(1, len(metrics_history['train_loss']) + 1)
    
    # Loss plot
    axes[0, 0].plot(epochs_range, metrics_history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs_range, metrics_history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[0, 1].plot(epochs_range, metrics_history['train_accuracy'], 'b-', label='Train Acc', linewidth=2)
    axes[0, 1].plot(epochs_range, metrics_history['val_accuracy'], 'r-', label='Val Acc', linewidth=2)
    axes[0, 1].set_title('Accuracy', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score plot
    axes[0, 2].plot(epochs_range, metrics_history['train_f1'], 'b-', label='Train F1', linewidth=2)
    axes[0, 2].plot(epochs_range, metrics_history['val_f1'], 'r-', label='Val F1', linewidth=2)
    axes[0, 2].set_title('F1 Score', fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('F1 Score')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Learning rate plot
    axes[1, 0].plot(epochs_range, metrics_history['learning_rate'], 'g-', linewidth=2)
    axes[1, 0].set_title('Learning Rate', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('LR')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Epoch time plot
    axes[1, 1].plot(epochs_range, metrics_history['epoch_time'], 'purple', linewidth=2)
    axes[1, 1].axhline(y=np.mean(metrics_history['epoch_time']), color='orange', linestyle='--', label=f'Avg: {np.mean(metrics_history["epoch_time"]):.1f}s')
    axes[1, 1].set_title('Epoch Time', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Time (seconds)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Stats box
    axes[1, 2].axis('off')
    best_val_f1 = max(metrics_history['val_f1'])
    best_epoch = metrics_history['val_f1'].index(best_val_f1) + 1
    stats_text = f"""
    Training Statistics
    {'='*30}
    Current Epoch: {epoch}
    Best Val F1: {best_val_f1:.4f} (Epoch {best_epoch})
    Latest Val F1: {metrics_history['val_f1'][-1]:.4f}
    Latest Val Acc: {metrics_history['val_accuracy'][-1]:.4f}
    Total Time: {sum(metrics_history['epoch_time']):.1f}s
    """
    axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes,
                    fontsize=12, verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, 'training_progress.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

# Global variables - will be set when running as main script
model_dir = None
log_filename = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args = None

def setup_environment():
    """Setup environment when running as main script"""
    global args, model_dir, log_filename, device
    
    # Parse arguments
    args = parse_args()

    # Create model output directory
    model_dir = create_model_output_dir(args.save_dir, 'TabPFN')

    # Set up logging in model directory
    log_filename = os.path.join(model_dir, 'training.log')
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Also log to console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

    print("="*80)
    print("TABULAR DEEP LEARNING MODEL: TabPFN v2 Implementation")
    print("="*80)
    logging.info("Starting TabPFN v2 model training session")

    # Set device and optimization settings
    global device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    else:
        print("Warning: CUDA not available, running on CPU")
        # Set number of CPUs to use
        num_cpus = 60
        torch.set_num_threads(num_cpus)
        print(f"Using {num_cpus} CPU threads for PyTorch operations")
    
    logging.info(f"Device configuration: {device}")
    
    return args

class TabularDataset(Dataset):
    """Custom dataset for tabular data"""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer models"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)

class TabPFNv2(nn.Module):
    """
    TabPFN v2 Implementation - Enhanced Tabular Pre-trained Feature Network
    Based on transformer architecture with specific adaptations for tabular data
    """
    def __init__(self, num_features, num_classes, d_model=256, nhead=16, num_layers=8, dropout=0.1):
        super(TabPFNv2, self).__init__()
        
        print(f"Initializing TabPFN v2 with {num_features} features, {num_classes} classes")
        logging.info(f"TabPFN v2 architecture: d_model={d_model}, nhead={nhead}, num_layers={num_layers}")
        
        # Feature embedding layers
        self.feature_embedding = nn.Sequential(
            nn.Linear(num_features, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        # CLS token for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # Multi-head attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Feed-forward networks
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout)
            )
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.layer_norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
        
        # Feature importance weights
        self.feature_importance = nn.Parameter(torch.ones(num_features))
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Apply feature importance weighting
        x = x * torch.sigmoid(self.feature_importance)
        
        # Feature embedding
        x = self.feature_embedding(x)  # [batch_size, d_model]
        x = x.unsqueeze(1)  # [batch_size, 1, d_model]
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # [batch_size, 2, d_model]
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply transformer layers
        for i in range(len(self.attention_layers)):
            # Multi-head attention with residual connection
            attn_output, _ = self.attention_layers[i](x, x, x)
            x = self.layer_norms1[i](x + attn_output)
            
            # Feed-forward with residual connection
            ffn_output = self.ffn_layers[i](x)
            x = self.layer_norms2[i](x + ffn_output)
        
        # Use CLS token for classification
        cls_output = x[:, 0, :]  # [batch_size, d_model]
        
        # Classification
        output = self.classifier(cls_output)
        
        return output

def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def load_and_preprocess_data(data_path='UNSW_NB15_combined_dataset.csv', test_size=0.2, seed=42):
    """Load and preprocess the UNSW_NB15 dataset"""
    print("\n" + "="*50)
    print("DATA LOADING AND PREPROCESSING")
    print("="*50)
    
    logging.info("Starting data loading and preprocessing")
    
    # Load dataset
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    logging.info(f"Dataset loaded with shape: {df.shape}")
    
    # Remove non-predictive columns BEFORE processing
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
        print("Removed 'id' column (non-predictive)")
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
        print("Removed 'label' column (redundant with attack_cat)")
    print(f"Dataset shape after removing non-predictive columns: {df.shape}")
    
    # Get categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"Categorical columns found: {categorical_cols}")
    
    # Define target column
    target_col = 'attack_cat'
    categorical_cols_no_target = [col for col in categorical_cols if col != target_col]
    
    # Create a copy for preprocessing
    df_copy = df.copy()
    
    # One-hot encode categorical features (except target)
    if categorical_cols_no_target:
        print(f"Applying one-hot encoding to {len(categorical_cols_no_target)} categorical columns...")
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_data = encoder.fit_transform(df_copy[categorical_cols_no_target])
        encoded_feature_names = encoder.get_feature_names_out(categorical_cols_no_target)
        encoded_df = pd.DataFrame(encoded_data, columns=encoded_feature_names)
        
        # Drop original categorical columns and add encoded ones
        df_copy = df_copy.drop(columns=categorical_cols_no_target)
        df_encoded = pd.concat([df_copy, encoded_df], axis=1)
        print(f"Shape after one-hot encoding: {df_encoded.shape}")
        logging.info(f"One-hot encoding completed. New shape: {df_encoded.shape}")
    else:
        df_encoded = df_copy
        print("No categorical columns to encode (excluding target)")
    
    # Prepare features and target
    X = df_encoded.drop(columns=[target_col], errors='ignore')
    
    # Encode target variable
    if target_col in df.columns and df[target_col].dtype == 'object':
        print(f"Encoding target variable '{target_col}'...")
        y_raw = df[target_col]
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw)
        
        # Print class distribution
        classes_mapping = {i: cls for i, cls in enumerate(label_encoder.classes_)}
        print(f"Target classes mapping: {classes_mapping}")
        print(f"Class distribution:")
        unique, counts = np.unique(y, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"  {classes_mapping[cls]}: {count} samples")
        
        logging.info(f"Target encoding completed. Classes: {len(label_encoder.classes_)}")
    else:
        y = df_encoded[target_col].values
        label_encoder = None
    
    print(f"Feature set shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Apply feature scaling
    print("Applying Min-Max scaling to features...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)
    logging.info("Feature scaling completed")
    
    # Split data
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=seed, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    logging.info(f"Data split completed - Train: {X_train.shape}, Test: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, label_encoder, scaler

def train_model(model, model_name, trainloader, testloader, epochs=100, lr=1e-4, patience=15):
    """Train a model with comprehensive logging and early stopping"""
    print(f"\n{'='*50}")
    print(f"TRAINING {model_name.upper()}")
    print(f"{'='*50}")
    
    logging.info(f"Starting {model_name} training")
    
    # Count parameters
    total_params = count_parameters(model)
    print(f"Total trainable parameters: {total_params:,}")
    logging.info(f"{model_name} total parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training tracking
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    early_stopping_counter = 0
    best_model_state = None
    
    # Metrics tracking
    metrics_history = {
        'train_loss': [], 'val_loss': [],
        'train_accuracy': [], 'val_accuracy': [],
        'train_f1': [], 'val_f1': [],
        'train_precision': [], 'val_precision': [],
        'train_recall': [], 'val_recall': [],
        'epoch_time': [], 'learning_rate': []
    }
    
    # Print training header (tabular format)
    header = f"\n{'='*140}\n{model_name} Training Started - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*140}"
    print(header)
    logging.info(header)
    
    col_header = f"{'Epoch':<8}{'Tr Loss':<12}{'Tr Acc':<12}{'Tr F1':<12}{'Val Loss':<12}{'Val Acc':<12}{'Val F1':<12}{'LR':<12}{'Time':<10}{'Status':<20}"
    separator = "-" * 140
    print(col_header)
    print(separator)
    logging.info(col_header)
    logging.info(separator)
    
    training_start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_preds = []
        train_targets = []
        
        batch_progress = tqdm(trainloader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        
        for batch_idx, (inputs, targets) in enumerate(batch_progress):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
            
            train_preds.extend(predicted.cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            
            # Update batch progress
            batch_progress.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        # Calculate training metrics
        train_accuracy = train_correct / train_total
        train_f1 = f1_score(train_targets, train_preds, average='weighted')
        train_precision = precision_score(train_targets, train_preds, average='weighted')
        train_recall = recall_score(train_targets, train_preds, average='weighted')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
                
                val_preds.extend(predicted.cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
        
        # Calculate validation metrics
        val_accuracy = val_correct / val_total
        val_f1 = f1_score(val_targets, val_preds, average='weighted')
        val_precision = precision_score(val_targets, val_preds, average='weighted')
        val_recall = recall_score(val_targets, val_preds, average='weighted')
        
        # Calculate epoch time
        epoch_time = time.time() - epoch_start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store metrics
        avg_train_loss = train_loss / len(trainloader)
        avg_val_loss = val_loss / len(testloader)
        
        metrics_history['train_loss'].append(avg_train_loss)
        metrics_history['val_loss'].append(avg_val_loss)
        metrics_history['train_accuracy'].append(train_accuracy)
        metrics_history['val_accuracy'].append(val_accuracy)
        metrics_history['train_f1'].append(train_f1)
        metrics_history['val_f1'].append(val_f1)
        metrics_history['train_precision'].append(train_precision)
        metrics_history['val_precision'].append(val_precision)
        metrics_history['train_recall'].append(train_recall)
        metrics_history['val_recall'].append(val_recall)
        metrics_history['epoch_time'].append(epoch_time)
        metrics_history['learning_rate'].append(current_lr)
        
        # Update learning rate scheduler
        scheduler.step(avg_val_loss)
        
        # Determine status based on validation F1 (better for imbalanced data)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_loss = avg_val_loss
            early_stopping_counter = 0
            status = "BEST MODEL"
            # Save best model
            best_model_state = model.state_dict().copy()
        else:
            early_stopping_counter += 1
            status = f"patience {early_stopping_counter}/{patience}"
        
        # Print tabular row
        row = f"{epoch+1:<8}{avg_train_loss:<12.4f}{train_accuracy:<12.4f}{train_f1:<12.4f}{avg_val_loss:<12.4f}{val_accuracy:<12.4f}{val_f1:<12.4f}{current_lr:<12.2e}{epoch_time:<10.1f}{status:<20}"
        print(row)
        logging.info(row)
        
        # Update training plots after each epoch
        update_training_plots(metrics_history, model_dir, epoch + 1, model_name)
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(model_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'metrics_history': metrics_history
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
        
        # Check early stopping
        if early_stopping_counter >= patience:
            stop_msg = f"\n{'='*140}\nEarly stopping triggered after {epoch + 1} epochs. Best Val F1: {best_val_f1:.4f}\n{'='*140}"
            print(stop_msg)
            logging.info(stop_msg)
            break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Save best model to model_dir
    best_model_path = os.path.join(model_dir, 'best_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_val_f1': best_val_f1,
        'best_val_loss': best_val_loss,
        'metrics_history': metrics_history
    }, best_model_path)
    print(f"Best model saved to: {best_model_path}")
    
    total_training_time = time.time() - training_start_time
    
    # Print training summary
    summary = f"""
{'='*140}
{model_name} Training Complete!
Total time: {total_training_time:.2f} seconds ({total_training_time/60:.1f} minutes)
Best Validation F1: {best_val_f1:.4f}
Best Validation Loss: {best_val_loss:.4f}
Average epoch time: {np.mean(metrics_history['epoch_time']):.2f} seconds
{'='*140}
"""
    print(summary)
    logging.info(summary)
    
    return metrics_history, total_training_time

def evaluate_model(model, model_name, testloader, label_encoder=None):
    """Comprehensive model evaluation"""
    print(f"\n{'='*50}")
    print(f"EVALUATING {model_name.upper()}")
    print(f"{'='*50}")
    
    logging.info(f"Starting {model_name} evaluation")
    
    model.eval()
    all_preds = []
    all_targets = []
    eval_start_time = time.time()
    
    with torch.no_grad():
        for inputs, targets in tqdm(testloader, desc=f"Evaluating {model_name}"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    eval_time = time.time() - eval_start_time
    
    # Calculate comprehensive metrics
    accuracy = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='weighted')
    precision = precision_score(all_targets, all_preds, average='weighted')
    recall = recall_score(all_targets, all_preds, average='weighted')
    
    # Get class names if available
    if label_encoder is not None:
        target_names = label_encoder.classes_
    else:
        target_names = [f"Class_{i}" for i in range(len(np.unique(all_targets)))]
    
    # Classification report
    class_report = classification_report(
        all_targets, all_preds, 
        target_names=target_names,
        output_dict=True
    )
    
    # Print results
    results_summary = f"""
{model_name} Final Evaluation Results (completed in {eval_time:.2f}s):
{'='*60}
Overall Metrics:
  Accuracy:  {accuracy:.4f}
  F1 Score:  {f1:.4f}
  Precision: {precision:.4f}
  Recall:    {recall:.4f}

Per-Class Results:
"""
    
    for class_name in target_names:
        if class_name in class_report:
            metrics = class_report[class_name]
            results_summary += f"  {class_name}:\n"
            results_summary += f"    Precision: {metrics['precision']:.4f}\n"
            results_summary += f"    Recall:    {metrics['recall']:.4f}\n"
            results_summary += f"    F1-Score:  {metrics['f1-score']:.4f}\n"
            results_summary += f"    Support:   {metrics['support']}\n"
    
    print(results_summary)
    logging.info(results_summary)
    
    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'classification_report': class_report,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'targets': all_targets,
        'eval_time': eval_time
    }

def save_model_artifacts(model, model_name, metrics_history, evaluation_results, label_encoder, scaler, save_dir=None):
    """Save model, metrics, and results to model directory"""
    print(f"\nSaving {model_name} artifacts...")
    
    # Use provided save_dir or default to model_dir
    if save_dir is None:
        save_dir = model_dir
    
    # Save model
    model_filename = os.path.join(save_dir, "final_model.pkl")
    with open(model_filename, 'wb') as f:
        pickle.dump({
            'model_state_dict': model.state_dict(),
            'model_class': model.__class__.__name__,
            'model_config': {
                'num_features': model.feature_embedding[0].in_features if hasattr(model, 'feature_embedding') else model.input_projection.in_features,
                'num_classes': model.classifier[-1].out_features,
            }
        }, f)
    
    # Save preprocessing objects
    preprocessing_filename = os.path.join(save_dir, "preprocessing.pkl")
    with open(preprocessing_filename, 'wb') as f:
        pickle.dump({
            'label_encoder': label_encoder,
            'scaler': scaler
        }, f)
    
    # Save results
    results_filename = os.path.join(save_dir, "results.pkl")
    with open(results_filename, 'wb') as f:
        pickle.dump({
            'metrics_history': metrics_history,
            'evaluation_results': evaluation_results,
            'timestamp': datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        }, f)
    
    # Save text results
    text_results_filename = os.path.join(save_dir, "results.txt")
    with open(text_results_filename, 'w') as f:
        f.write(f"{model_name} Model Results\n")
        f.write("="*50 + "\n")
        f.write(f"Timestamp: {datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}\n\n")
        
        f.write("Final Evaluation Metrics:\n")
        f.write(f"Accuracy: {evaluation_results['accuracy']:.4f}\n")
        f.write(f"F1 Score: {evaluation_results['f1']:.4f}\n")
        f.write(f"Precision: {evaluation_results['precision']:.4f}\n")
        f.write(f"Recall: {evaluation_results['recall']:.4f}\n\n")
        
        f.write("Classification Report:\n")
        for class_name, metrics in evaluation_results['classification_report'].items():
            if isinstance(metrics, dict) and 'precision' in metrics:
                f.write(f"{class_name}:\n")
                f.write(f"  Precision: {metrics['precision']:.4f}\n")
                f.write(f"  Recall: {metrics['recall']:.4f}\n")
                f.write(f"  F1-Score: {metrics['f1-score']:.4f}\n")
                f.write(f"  Support: {metrics['support']}\n\n")
    
    print(f"Saved files to {save_dir}:")
    print(f"  Model: final_model.pkl")
    print(f"  Preprocessing: preprocessing.pkl")
    print(f"  Results: results.pkl, results.txt")
    
    logging.info(f"Saved {model_name} artifacts to {save_dir}")
    
    return model_filename, results_filename

def plot_training_metrics(metrics_history, model_name, save_dir=None):
    """Create comprehensive training plots and save to model directory"""
    # Use provided save_dir or default to model_dir
    if save_dir is None:
        save_dir = model_dir
    
    plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    fig.suptitle(f'{model_name} Training Metrics', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(metrics_history['train_loss']) + 1)
    
    # Loss plot
    axes[0, 0].plot(epochs, metrics_history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, metrics_history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[0, 1].plot(epochs, metrics_history['train_accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, metrics_history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title('Model Accuracy', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score plot
    axes[1, 0].plot(epochs, metrics_history['train_f1'], 'b-', label='Training F1', linewidth=2)
    axes[1, 0].plot(epochs, metrics_history['val_f1'], 'r-', label='Validation F1', linewidth=2)
    axes[1, 0].set_title('F1 Score', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Precision plot
    axes[1, 1].plot(epochs, metrics_history['train_precision'], 'b-', label='Training Precision', linewidth=2)
    axes[1, 1].plot(epochs, metrics_history['val_precision'], 'r-', label='Validation Precision', linewidth=2)
    axes[1, 1].set_title('Precision', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Precision')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Recall plot
    axes[2, 0].plot(epochs, metrics_history['train_recall'], 'b-', label='Training Recall', linewidth=2)
    axes[2, 0].plot(epochs, metrics_history['val_recall'], 'r-', label='Validation Recall', linewidth=2)
    axes[2, 0].set_title('Recall', fontweight='bold')
    axes[2, 0].set_xlabel('Epoch')
    axes[2, 0].set_ylabel('Recall')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)
    
    # Learning rate and epoch time
    axes[2, 1].plot(epochs, metrics_history['epoch_time'], 'g-', label='Epoch Time', linewidth=2)
    axes[2, 1].set_title('Training Time per Epoch', fontweight='bold')
    axes[2, 1].set_xlabel('Epoch')
    axes[2, 1].set_ylabel('Time (seconds)')
    axes[2, 1].grid(True, alpha=0.3)
    
    # Add learning rate on secondary y-axis
    ax2 = axes[2, 1].twinx()
    ax2.plot(epochs, metrics_history['learning_rate'], 'orange', label='Learning Rate', linewidth=2, linestyle='--')
    ax2.set_ylabel('Learning Rate', color='orange')
    ax2.tick_params(axis='y', labelcolor='orange')
    
    plt.tight_layout()
    
    # Save plot to model directory
    plot_filename = os.path.join(save_dir, "training_metrics_final.png")
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    logging.info(f"Saved training metrics plot: {plot_filename}")
    plt.show()
    
    return plot_filename

def plot_confusion_matrix(cm, class_names, model_name, save_dir=None):
    """Plot confusion matrix and save to model directory"""
    # Use provided save_dir or default to model_dir
    if save_dir is None:
        save_dir = model_dir
    
    plt.figure(figsize=(12, 10))
    
    # Calculate percentages
    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create heatmap
    sns.heatmap(cm_percentage, 
                annot=True, 
                fmt='.1f', 
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Percentage (%)'})
    
    plt.title(f'{model_name} - Confusion Matrix (Percentages)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    # Save plot to model directory
    cm_filename = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_filename, dpi=300, bbox_inches='tight')
    logging.info(f"Saved confusion matrix plot: {cm_filename}")
    plt.show()
    
    return cm_filename

def plot_model_metrics(tabpfn_results, save_dir=None):
    """Plot TabPFN model performance metrics and save to model directory"""
    # Use provided save_dir or default to model_dir
    if save_dir is None:
        save_dir = model_dir
    
    # Prepare data
    metrics = ['Accuracy', 'F1 Score', 'Precision', 'Recall']
    tabpfn_values = [tabpfn_results['accuracy'], tabpfn_results['f1'], 
                     tabpfn_results['precision'], tabpfn_results['recall']]
    
    # Create performance plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar plot
    bars = ax1.bar(metrics, tabpfn_values, color='skyblue', alpha=0.8)
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Score')
    ax1.set_title('TabPFN v2 Performance Metrics')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom',
                   fontsize=10)
    
    # Radar plot
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    tabpfn_values += tabpfn_values[:1]
    
    ax2 = plt.subplot(122, projection='polar')
    ax2.plot(angles, tabpfn_values, 'o-', linewidth=2, label='TabPFN v2', color='skyblue')
    ax2.fill(angles, tabpfn_values, alpha=0.25, color='skyblue')
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 1)
    ax2.set_title('TabPFN v2 Performance Radar Chart', y=1.08)
    ax2.grid(True)
    
    plt.tight_layout()
    
    # Save performance plot to model directory
    performance_filename = os.path.join(save_dir, "performance_metrics.png")
    plt.savefig(performance_filename, dpi=300, bbox_inches='tight')
    logging.info(f"Saved TabPFN performance plot: {performance_filename}")
    plt.show()
    
    return performance_filename

def main(args=None):
    """Main execution function"""
    # Use default values if args not provided (for backward compatibility)
    if args is None:
        class Args:
            data_path = 'UNSW_NB15_combined_dataset.csv'
            test_size = 0.2
            d_model = 256
            nhead = 16
            num_layers = 8
            dropout = 0.1
            epochs = 300
            batch_size = 64
            learning_rate = 1e-4
            patience = 10
            num_workers = 4
            seed = 42
            save_dir = '.'
        args = Args()
    
    print("Starting comprehensive TabPFN v2 training session...")
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test, label_encoder, scaler = load_and_preprocess_data(
        data_path=args.data_path, test_size=args.test_size, seed=args.seed
    )
    
    # Create datasets and dataloaders
    train_dataset = TabularDataset(X_train, y_train)
    test_dataset = TabularDataset(X_test, y_test)
    
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    testloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    num_features = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    print(f"\nDataset Summary:")
    print(f"  Features: {num_features}")
    print(f"  Classes: {num_classes}")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Initialize models
    print(f"\n{'='*80}")
    print("INITIALIZING MODELS")
    print(f"{'='*80}")
    
    # TabPFN v2 Model
    tabpfn_model = TabPFNv2(
        num_features=num_features,
        num_classes=num_classes,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    # Train TabPFN v2
    tabpfn_metrics, tabpfn_train_time = train_model(
        tabpfn_model, "TabPFN_v2", trainloader, testloader, 
        epochs=args.epochs, lr=args.learning_rate, patience=args.patience
    )
    
    # Evaluate TabPFN v2
    tabpfn_results = evaluate_model(tabpfn_model, "TabPFN_v2", testloader, label_encoder)
    
    # Save TabPFN v2 artifacts
    tabpfn_model_file, tabpfn_results_file = save_model_artifacts(
        tabpfn_model, "TabPFN_v2", tabpfn_metrics, tabpfn_results, label_encoder, scaler
    )
    
    # Plot TabPFN v2 metrics
    tabpfn_plot = plot_training_metrics(tabpfn_metrics, "TabPFN_v2")
    tabpfn_cm_plot = plot_confusion_matrix(
        tabpfn_results['confusion_matrix'], 
        label_encoder.classes_ if label_encoder else [f"Class_{i}" for i in range(num_classes)],
        "TabPFN_v2"
    )
    
    # Create TabPFN performance visualization
    performance_plot = plot_model_metrics(tabpfn_results)
    
    # Final summary
    print(f"\n{'='*80}")
    print("TRAINING SESSION SUMMARY")
    print(f"{'='*80}")
    
    summary = f"""
Training Session Completed Successfully!

TabPFN v2 Results:
  Final Accuracy: {tabpfn_results['accuracy']:.4f}
  Final F1 Score: {tabpfn_results['f1']:.4f}
  Final Precision: {tabpfn_results['precision']:.4f}
  Final Recall: {tabpfn_results['recall']:.4f}
  Training Time: {tabpfn_train_time:.2f} seconds
  Model Parameters: {count_parameters(tabpfn_model):,}

All Outputs Saved to: {model_dir}
  - best_model.pt (best checkpoint)
  - final_model.pkl (final model)
  - preprocessing.pkl
  - results.pkl, results.txt
  - training_progress.png (live updates during training)
  - training_metrics_final.png
  - confusion_matrix.png
  - performance_metrics.png
  - training.log

Total Session Time: {tabpfn_train_time:.2f} seconds
"""
    
    print(summary)
    logging.info("="*50)
    logging.info("TRAINING SESSION SUMMARY")
    logging.info("="*50)
    logging.info(summary)
    logging.info("Training session completed successfully!")
    
    return {
        'tabpfn_results': tabpfn_results,
        'tabpfn_metrics': tabpfn_metrics,
        'model_dir': model_dir
    }

if __name__ == "__main__":
    # Setup training environment (parse args, create directories, configure logging)
    args = setup_environment()
    print(f"\nTraining Configuration:")
    print(f"  Data path: {args.data_path}")
    print(f"  Model: d_model={args.d_model}, nhead={args.nhead}, num_layers={args.num_layers}")
    print(f"  Training: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}")
    print(f"  Early stopping patience: {args.patience}")
    try:
        results = main(args)
        print("\n🎉 All models trained and evaluated successfully!")
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        logging.error(f"Training failed with error: {str(e)}", exc_info=True)
        raise
