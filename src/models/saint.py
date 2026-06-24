
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import time
import datetime
import logging
import math
import pickle
import os
import argparse

def parse_args():
    """Parse command line arguments for training configuration."""
    parser = argparse.ArgumentParser(description='SAINT Model Training for Attack Classification')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='UNSW_NB15_combined_dataset.csv',
                        help='Path to the dataset CSV file')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Fraction of data to use for testing (default: 0.2)')
    
    # Model architecture parameters (balanced for performance)
    parser.add_argument('--d_model', type=int, default=128,
                        help='Model dimension (default: 128)')
    parser.add_argument('--nhead', type=int, default=8,
                        help='Number of attention heads (default: 8)')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of transformer layers (default: 4)')
    parser.add_argument('--dropout', type=float, default=0.15,
                        help='Dropout rate (default: 0.15)')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing factor (default: 0.1)')
    parser.add_argument('--mixup_alpha', type=float, default=0.2,
                        help='Mixup alpha parameter, 0 to disable (default: 0.2)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for training (default: 256)')
    parser.add_argument('--learning_rate', '--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay for optimizer (default: 1e-5)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--warmup_epochs', type=int, default=10,
                        help='Number of warmup epochs (default: 10)')
    parser.add_argument('--use_class_weights', action='store_true', default=True,
                        help='Use class weights for imbalanced data (default: True)')
    
    # Other parameters
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--save_dir', type=str, default='.',
                        help='Directory to save model and results (default: current directory)')
    
    return parser.parse_args()

# Set up logging - will be configured in main() with proper filename
log_filename = None
model_output_dir = None

def create_model_output_dir(base_dir='.', model_name='SAINT'):
    """Create output directory for model artifacts"""
    global model_output_dir
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_output_dir = os.path.join(base_dir, f'{model_name}_{timestamp}')
    os.makedirs(model_output_dir, exist_ok=True)
    print(f"Created output directory: {model_output_dir}")
    return model_output_dir

def setup_logging(model_dir):
    """Setup logging with proper filename in model directory"""
    global log_filename
    log_filename = os.path.join(model_dir, 'training.log')
    
    # Clear any existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format='%(message)s',  # Clean format for tabular output
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return log_filename

def update_training_plots(metrics_history, model_dir, epoch):
    """Update and save training plots after each epoch"""
    plt.ioff()  # Turn off interactive mode for saving
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'SAINT Training Progress - Epoch {epoch}', fontsize=16, fontweight='bold')
    
    epochs_range = range(1, len(metrics_history['train_loss']) + 1)
    
    # Loss plot
    axes[0, 0].clear()
    axes[0, 0].plot(epochs_range, metrics_history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs_range, metrics_history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[0, 1].clear()
    axes[0, 1].plot(epochs_range, metrics_history['train_accuracy'], 'b-', label='Train Acc', linewidth=2)
    axes[0, 1].plot(epochs_range, metrics_history['val_accuracy'], 'r-', label='Val Acc', linewidth=2)
    axes[0, 1].set_title('Accuracy', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # F1 Score plot
    axes[0, 2].clear()
    axes[0, 2].plot(epochs_range, metrics_history['train_f1'], 'b-', label='Train F1', linewidth=2)
    axes[0, 2].plot(epochs_range, metrics_history['val_f1'], 'r-', label='Val F1', linewidth=2)
    axes[0, 2].set_title('F1 Score', fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('F1 Score')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Learning rate plot
    axes[1, 0].clear()
    axes[1, 0].plot(epochs_range, metrics_history['learning_rate'], 'g-', linewidth=2)
    axes[1, 0].set_title('Learning Rate', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('LR')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Epoch time plot
    axes[1, 1].clear()
    axes[1, 1].plot(epochs_range, metrics_history['epoch_time'], 'purple', linewidth=2)
    axes[1, 1].axhline(y=np.mean(metrics_history['epoch_time']), color='orange', linestyle='--', label=f'Avg: {np.mean(metrics_history["epoch_time"]):.1f}s')
    axes[1, 1].set_title('Epoch Time', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Time (seconds)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Best metrics text box
    axes[1, 2].clear()
    axes[1, 2].axis('off')
    best_val_f1 = max(metrics_history['val_f1'])
    best_val_acc = max(metrics_history['val_accuracy'])
    best_epoch = metrics_history['val_f1'].index(best_val_f1) + 1
    min_val_loss = min(metrics_history['val_loss'])
    
    stats_text = f"""
    Training Statistics
    {'='*30}
    
    Current Epoch: {epoch}
    
    Best Validation F1: {best_val_f1:.4f}
    Best Validation Acc: {best_val_acc:.4f}
    Best Epoch: {best_epoch}
    Min Val Loss: {min_val_loss:.4f}
    
    Latest Train Loss: {metrics_history['train_loss'][-1]:.4f}
    Latest Val Loss: {metrics_history['val_loss'][-1]:.4f}
    Latest Train F1: {metrics_history['train_f1'][-1]:.4f}
    Latest Val F1: {metrics_history['val_f1'][-1]:.4f}
    
    Total Time: {sum(metrics_history['epoch_time']):.1f}s
    Avg Epoch Time: {np.mean(metrics_history['epoch_time']):.1f}s
    """
    axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes,
                    fontsize=12, verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(model_dir, 'training_progress.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return plot_path

def print_and_log(message, also_print=True):
    """Print to console and log to file"""
    if also_print:
        print(message)
    logging.info(message)

print("Starting SAINT-style training with custom implementation...")

# Mixup data augmentation for tabular data
def mixup_data(x, y, alpha=0.2):
    """Apply mixup augmentation to batch"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute mixup loss"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# Enhanced SAINT-style model implementation
class SimpleSAINT(nn.Module):
    def __init__(self, num_features, num_classes, d_model=128, nhead=8, num_layers=4, dropout=0.15):
        super(SimpleSAINT, self).__init__()
        
        self.num_features = num_features
        self.d_model = d_model
        
        # Add CLS token embedding (properly initialized)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        
        # Enhanced feature projection - embed each feature individually (SAINT style)
        self.feature_embed = nn.Sequential(
            nn.Linear(num_features, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        
        # Column attention (inter-sample attention in SAINT)
        self.col_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.col_norm = nn.LayerNorm(d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder (row attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-norm for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Final LayerNorm
        self.final_norm = nn.LayerNorm(d_model)
        
        # Enhanced classification head with residual connection
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model * 2, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights properly
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for better training stability"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # Project features to model dimension
        x = self.feature_embed(x)  # [batch_size, d_model]
        x = x.unsqueeze(1)  # [batch_size, 1, d_model] - treat as single sequence
        
        # Apply column attention (self-attention on features)
        col_attn_out, _ = self.col_attention(x, x, x)
        x = self.col_norm(x + col_attn_out)  # Residual connection
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # [batch_size, 1, d_model]
        x = torch.cat([cls_tokens, x], dim=1)  # [batch_size, 2, d_model]
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply transformer (row attention)
        x = self.transformer(x)
        
        # Apply final LayerNorm
        x = self.final_norm(x)
        
        # Use CLS token for classification
        cls_output = x[:, 0, :]  # [batch_size, d_model]
        
        # Apply classification head
        output = self.classifier(cls_output)
        
        return output

class PositionalEncoding(nn.Module):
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

class SimpleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main(args=None):
    # Use default values if args not provided (for backward compatibility)
    if args is None:
        class Args:
            data_path = 'UNSW_NB15_combined_dataset.csv'
            test_size = 0.2
            d_model = 128
            nhead = 8
            num_layers = 4
            dropout = 0.15
            label_smoothing = 0.1
            mixup_alpha = 0.2
            epochs = 100
            batch_size = 256
            learning_rate = 1e-3
            weight_decay = 1e-5
            patience = 20
            warmup_epochs = 10
            use_class_weights = True
            num_workers = 4
            seed = 42
            save_dir = '.'
        args = Args()
    
    # Create model output directory
    model_dir = create_model_output_dir(args.save_dir, 'SAINT')
    
    # Setup logging in model directory
    log_file = setup_logging(model_dir)
    
    # Set device with enhanced GPU detection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        # Enable optimizations for larger models
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    else:
        print("Warning: CUDA not available, running on CPU")
    
    # Set number of CPUs to use
    num_cpus = 60
    torch.set_num_threads(num_cpus)
    print(f"Using {num_cpus} CPU threads for PyTorch operations")
    logging.info(f"Starting SAINT-style training with {num_cpus} CPU threads on {device}")
    
    # Load and preprocess data (same as your TabTransformer script)
    print(f"Loading and preprocessing dataset from {args.data_path}...")
    df = pd.read_csv(args.data_path)
    
    # Remove non-predictive columns
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
        print("Removed 'id' column (non-predictive)")
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
        print("Removed 'label' column (redundant with attack_cat)")
    
    # Get categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"Categorical columns: {categorical_cols}")
    
    # Target column
    target_col = 'attack_cat'
    categorical_cols_no_target = [col for col in categorical_cols if col != target_col]
    
    # Create a copy of the DataFrame
    df_copy = df.copy()
    
    # Apply OneHotEncoder to categorical columns (except the target)
    if categorical_cols_no_target:
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_data = encoder.fit_transform(df_copy[categorical_cols_no_target])
        encoded_feature_names = encoder.get_feature_names_out(categorical_cols_no_target)
        encoded_df = pd.DataFrame(encoded_data, columns=encoded_feature_names)
        df_copy = df_copy.drop(columns=categorical_cols_no_target)
        df_encoded = pd.concat([df_copy, encoded_df], axis=1)
        print(f"Shape after one-hot encoding: {df_encoded.shape}")
    else:
        df_encoded = df_copy
        print("No categorical columns to encode (excluding target)")
    
    # Prepare features and target
    X = df_encoded.drop(columns=[target_col], errors='ignore')
    
    # Encode target
    if target_col in df.columns and df[target_col].dtype == 'object':
        y_raw = df[target_col]
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw)
        
        # Print mapping for reference
        classes_mapping = {i: cls for i, cls in enumerate(label_encoder.classes_)}
        print(f"Target classes encoding mapping: {classes_mapping}")
    else:
        y = df_encoded[target_col].values
    
    print(f"Feature set shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    print(f"Target unique values: {np.unique(y)}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Apply Min-Max scaling to features
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # Create datasets
    train_dataset = SimpleDataset(X_train, y_train)
    test_dataset = SimpleDataset(X_test, y_test)
    
    # Create data loaders
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    testloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    # Model parameters
    num_classes = len(np.unique(y))
    num_features = X_train.shape[1]
    
    print(f"Number of features: {num_features}")
    print(f"Number of classes: {num_classes}")
    
    # Create SAINT-style model using command line arguments
    model = SimpleSAINT(
        num_features=num_features,
        num_classes=num_classes,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    total_params = count_parameters(model)
    
    # Calculate class weights for imbalanced data
    label_smoothing = getattr(args, 'label_smoothing', 0.1)
    mixup_alpha = getattr(args, 'mixup_alpha', 0.2)
    
    if hasattr(args, 'use_class_weights') and args.use_class_weights:
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=label_smoothing)
        using_class_weights = True
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        using_class_weights = False
    
    print(f"Label smoothing: {label_smoothing}")
    print(f"Mixup alpha: {mixup_alpha}")
    
    # Optimizer with AdamW
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # Learning rate scheduler with warmup
    warmup_epochs = getattr(args, 'warmup_epochs', 5)
    
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            # Linear warmup
            return (epoch + 1) / warmup_epochs
        else:
            # Cosine decay after warmup
            progress = (epoch - warmup_epochs) / (args.epochs - warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training parameters from args
    epochs = args.epochs
    patience = args.patience
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    early_stopping_counter = 0
    
    # Metrics tracking
    metrics_history = {
        'train_loss': [], 'val_loss': [],
        'train_accuracy': [], 'val_accuracy': [],
        'train_f1': [], 'val_f1': [],
        'epoch_time': [], 'learning_rate': []
    }
    
    # ============================================================
    # PRINT TRAINING HEADER (Clean tabular format)
    # ============================================================
    header = f"""
SAINT Model Training Metrics
Started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Model: {total_params:,} parameters
Architecture: d_model={args.d_model}, nhead={args.nhead}, num_layers={args.num_layers}
Batch size: {args.batch_size}
Learning rate: {args.learning_rate} (with {warmup_epochs} warmup epochs)
Label smoothing: {label_smoothing}, Mixup alpha: {mixup_alpha}
Class weights: {'Enabled' if using_class_weights else 'Disabled'}
Early stopping: patience={patience}
{'='*120}

{'Epoch':<8}{'Tr Loss':<12}{'Tr Acc':<12}{'Tr F1':<12}{'Val Loss':<12}{'Val Acc':<12}{'Val F1':<12}{'LR':<12}{'Time':<10}{'Status':<20}
{'-'*120}"""
    
    print(header)
    logging.info(header)
    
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
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # Apply mixup augmentation during training
            if mixup_alpha > 0:
                inputs_mixed, targets_a, targets_b, lam = mixup_data(inputs, targets, mixup_alpha)
                outputs = model(inputs_mixed)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
                
                # For accuracy calculation, use original targets
                _, predicted = torch.max(outputs.data, 1)
                # Use weighted accuracy based on mixup lambda
                train_correct += (lam * (predicted == targets_a).sum().item() + 
                                 (1 - lam) * (predicted == targets_b).sum().item())
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                _, predicted = torch.max(outputs.data, 1)
                train_correct += (predicted == targets).sum().item()
            
            loss.backward()
            
            # Gradient clipping for stability with larger model
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_total += targets.size(0)
            
            train_preds.extend(predicted.cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            
            # Update batch progress
            batch_progress.set_postfix({"loss": f"{loss.item():.4f}"})
        
        train_accuracy = train_correct / train_total
        train_f1 = f1_score(train_targets, train_preds, average='weighted')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
                
                val_preds.extend(predicted.cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
        
        val_accuracy = val_correct / val_total
        val_f1 = f1_score(val_targets, val_preds, average='weighted')
        
        epoch_time = time.time() - epoch_start_time
        
        # Step the learning rate scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # Store metrics
        avg_train_loss = train_loss / len(trainloader)
        avg_val_loss = val_loss / len(testloader)
        
        metrics_history['train_loss'].append(avg_train_loss)
        metrics_history['val_loss'].append(avg_val_loss)
        metrics_history['train_accuracy'].append(train_accuracy)
        metrics_history['val_accuracy'].append(val_accuracy)
        metrics_history['train_f1'].append(train_f1)
        metrics_history['val_f1'].append(val_f1)
        metrics_history['epoch_time'].append(epoch_time)
        metrics_history['learning_rate'].append(current_lr)
        
        # Determine status
        current_val_loss = avg_val_loss
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_loss = current_val_loss
            early_stopping_counter = 0
            status = "BEST MODEL"
            # Save best model to model directory
            best_model_path = os.path.join(model_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_accuracy': val_accuracy,
                'val_loss': avg_val_loss,
            }, best_model_path)
        else:
            early_stopping_counter += 1
            status = f"patience {early_stopping_counter}/{patience}"
        
        # Print tabular row
        row = f"{epoch+1:<8}{avg_train_loss:<12.4f}{train_accuracy:<12.4f}{train_f1:<12.4f}{avg_val_loss:<12.4f}{val_accuracy:<12.4f}{val_f1:<12.4f}{current_lr:<12.2e}{epoch_time:<10.1f}{status:<20}"
        print(row)
        logging.info(row)
        
        # Update and save training plots after each epoch
        update_training_plots(metrics_history, model_dir, epoch + 1)
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(model_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics_history': metrics_history,
                'best_val_f1': best_val_f1,
            }, checkpoint_path)
            print(f"  [Checkpoint saved: epoch {epoch+1}]")
        
        # Check early stopping
        if early_stopping_counter >= patience:
            stop_msg = f"\n{'='*120}\nEarly stopping triggered after {epoch + 1} epochs. Best Val F1: {best_val_f1:.4f}\n{'='*120}"
            print(stop_msg)
            logging.info(stop_msg)
            break
    
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    
    # Print training summary
    summary = f"""
{'='*120}
Training Complete!
Total time: {total_training_time:.2f} seconds ({total_training_time/60:.1f} minutes)
Best Validation F1: {best_val_f1:.4f}
Best Validation Loss: {best_val_loss:.4f}
{'='*120}
"""
    print(summary)
    logging.info(summary)
    
    # Save the trained model and preprocessing objects to model directory
    print(f"\nSaving all artifacts to: {model_dir}")
    logging.info(f"Saving all artifacts to: {model_dir}")
    
    # Save model configuration
    model_config = {
        'num_features': num_features,
        'num_classes': num_classes,
        'd_model': args.d_model,
        'nhead': args.nhead,
        'num_layers': args.num_layers,
        'dropout': args.dropout
    }
    
    # Save the full model for explainability compatibility
    model_filename = os.path.join(model_dir, 'final_model.pkl')
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': model_config,
        'full_model': model,
        'best_val_f1': best_val_f1,
        'best_val_loss': best_val_loss,
        'total_epochs': epoch + 1,
    }, model_filename)
    print(f"  Final model saved to {model_filename}")
    logging.info(f"Final model saved to {model_filename}")
    
    # Save the scaler
    scaler_filename = os.path.join(model_dir, 'scaler.pkl')
    with open(scaler_filename, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved to {scaler_filename}")
    logging.info(f"Scaler saved to {scaler_filename}")
    
    # Save the label encoder
    encoder_filename = os.path.join(model_dir, 'label_encoder.pkl')
    with open(encoder_filename, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"  Label encoder saved to {encoder_filename}")
    logging.info(f"Label encoder saved to {encoder_filename}")
    
    # Save the one-hot encoder if it exists
    if 'encoder' in locals():
        onehot_filename = os.path.join(model_dir, 'onehot_encoder.pkl')
        with open(onehot_filename, 'wb') as f:
            pickle.dump(encoder, f)
        print(f"  One-hot encoder saved to {onehot_filename}")
        logging.info(f"One-hot encoder saved to {onehot_filename}")
    
    # Save model configuration for reconstruction
    config_filename = os.path.join(model_dir, 'model_config.pkl')
    with open(config_filename, 'wb') as f:
        pickle.dump(model_config, f)
    print(f"  Model configuration saved to {config_filename}")
    logging.info(f"Model configuration saved to {config_filename}")
    
    # Save training metrics
    metrics_filename = os.path.join(model_dir, 'training_metrics.pkl')
    with open(metrics_filename, 'wb') as f:
        pickle.dump(metrics_history, f)
    print(f"  Training metrics saved to {metrics_filename}")
    logging.info(f"Training metrics saved to {metrics_filename}")
    
    print(f"\\nAll artifacts saved to: {model_dir}")
    logging.info(f"All artifacts saved to: {model_dir}")

    # Final evaluation
    print("\nFinal Evaluation...")
    logging.info("Starting final model evaluation")
    
    model.eval()
    all_preds = []
    all_targets = []
    
    eval_start_time = time.time()
    
    with torch.no_grad():
        for inputs, targets in tqdm(testloader, desc="Evaluating"):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    eval_end_time = time.time()
    eval_time = eval_end_time - eval_start_time
    
    # Calculate final metrics
    final_accuracy = accuracy_score(all_targets, all_preds)
    final_f1 = f1_score(all_targets, all_preds, average='weighted')
    final_precision = precision_score(all_targets, all_preds, average='weighted')
    final_recall = recall_score(all_targets, all_preds, average='weighted')
    
    # Classification report
    class_names = label_encoder.classes_
    class_report = classification_report(all_targets, all_preds, target_names=class_names)
    
    # Print and log final results
    final_results = f"\nSAINT-style Final Evaluation (completed in {eval_time:.2f}s):\n"
    final_results += f"Final Accuracy: {final_accuracy:.4f}\n"
    final_results += f"Final F1 Score: {final_f1:.4f}\n"
    final_results += f"Final Precision: {final_precision:.4f}\n"
    final_results += f"Final Recall: {final_recall:.4f}\n"
    final_results += f"Classification Report:\n{class_report}"
    
    print(final_results)
    logging.info(final_results)
    
    # Plot metrics
    plt.figure(figsize=(15, 10))
    
    # Loss plot
    plt.subplot(2, 3, 1)
    plt.plot(metrics_history['train_loss'], label='Training Loss')
    plt.plot(metrics_history['val_loss'], label='Validation Loss')
    plt.title('Loss over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Accuracy plot
    plt.subplot(2, 3, 2)
    plt.plot(metrics_history['train_accuracy'], label='Training Accuracy')
    plt.plot(metrics_history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    # F1 Score plot
    plt.subplot(2, 3, 3)
    plt.plot(metrics_history['train_f1'], label='Training F1')
    plt.plot(metrics_history['val_f1'], label='Validation F1')
    plt.title('F1 Score over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.grid(True)
    
    # Time per epoch
    plt.subplot(2, 3, 4)
    plt.plot(metrics_history['epoch_time'], label='Time per epoch')
    plt.title('Time per epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Time (seconds)')
    plt.grid(True)
    
    plt.tight_layout()
    plot_filename = os.path.join(model_dir, 'final_metrics.png')
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    logging.info(f"Saved final metrics plot to {plot_filename}")
    plt.close()
    
    # Print summary of all saved files
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE - All outputs saved to:")
    print(f"  {model_dir}")
    print(f"{'='*60}")
    print(f"Files in output directory:")
    for f in sorted(os.listdir(model_dir)):
        fpath = os.path.join(model_dir, f)
        size = os.path.getsize(fpath) / 1024  # KB
        print(f"  - {f} ({size:.1f} KB)")
    print(f"{'='*60}")
    
    # Log completion
    logging.info("SAINT training and evaluation complete")
    print(f"\nLog file: {log_filename}")

if __name__ == "__main__":
    args = parse_args()
    print(f"\nTraining Configuration:")
    print(f"  Data path: {args.data_path}")
    print(f"  Model: d_model={args.d_model}, nhead={args.nhead}, num_layers={args.num_layers}")
    print(f"  Training: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}")
    print(f"  Early stopping patience: {args.patience}")
    main(args)
