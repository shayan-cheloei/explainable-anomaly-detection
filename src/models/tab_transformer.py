import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.multiprocessing as mp
from torch.nn.parallel import DataParallel
from tab_transformer_pytorch import TabTransformer, FTTransformer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from tqdm.auto import tqdm
import time
import datetime
import logging
import pickle
import os
import argparse

def parse_args():
    """Parse command line arguments for training configuration."""
    parser = argparse.ArgumentParser(description='FTTransformer Model Training for Attack Classification')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='UNSW_NB15_combined_dataset.csv',
                        help='Path to the dataset CSV file')
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='Fraction of data to use for testing (default: 0.2)')
    
    # Model architecture parameters
    parser.add_argument('--dim', type=int, default=32,
                        help='Model dimension (default: 32)')
    parser.add_argument('--depth', type=int, default=6,
                        help='Number of transformer layers/depth (default: 6)')
    parser.add_argument('--heads', type=int, default=8,
                        help='Number of attention heads (default: 8)')
    parser.add_argument('--attn_dropout', type=float, default=0.1,
                        help='Attention dropout rate (default: 0.1)')
    parser.add_argument('--ff_dropout', type=float, default=0.1,
                        help='Feed-forward dropout rate (default: 0.1)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for training (default: 256)')
    parser.add_argument('--learning_rate', '--lr', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (default: 10)')
    
    # System parameters
    parser.add_argument('--num_cpus', type=int, default=60,
                        help='Number of CPU threads to use (default: 60)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--save_dir', type=str, default='.',
                        help='Directory to save model and results (default: current directory)')
    
    return parser.parse_args()

# Helper functions for model output directory and plotting
def create_model_output_dir(base_dir='.', model_name='TabTransformer'):
    """Create output directory for model artifacts"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_output_dir = os.path.join(base_dir, f'{model_name}_{timestamp}')
    os.makedirs(model_output_dir, exist_ok=True)
    print(f"Created output directory: {model_output_dir}")
    return model_output_dir

def update_training_plots(metrics_history, model_dir, epoch):
    """Update and save training plots after each epoch"""
    plt.ioff()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'FTTransformer Training Progress - Epoch {epoch}', fontsize=16, fontweight='bold')
    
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
    
    # Precision plot
    axes[1, 0].plot(epochs_range, metrics_history['train_precision'], 'b-', label='Train Prec', linewidth=2)
    axes[1, 0].plot(epochs_range, metrics_history['val_precision'], 'r-', label='Val Prec', linewidth=2)
    axes[1, 0].set_title('Precision', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Recall plot
    axes[1, 1].plot(epochs_range, metrics_history['train_recall'], 'b-', label='Train Recall', linewidth=2)
    axes[1, 1].plot(epochs_range, metrics_history['val_recall'], 'r-', label='Val Recall', linewidth=2)
    axes[1, 1].set_title('Recall', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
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
scaler = None
label_encoder = None

# Helper function to calculate metrics for each batch or dataset
def calculate_metrics(model, X, y, dummy_categ=None, batch_size=None):
    model.eval()
    
    if dummy_categ is None:
        dummy_categ = torch.zeros((X.shape[0], 1), dtype=torch.long).to(device)
    
    all_outputs = []
    all_targets = []
    
    with torch.no_grad():
        if batch_size:
            # Process in batches
            n_samples = X.shape[0]
            for i in range(0, n_samples, batch_size):
                end_idx = min(i + batch_size, n_samples)
                batch_X = X[i:end_idx].to(device)
                batch_y = y[i:end_idx].to(device)
                batch_dummy = dummy_categ[i:end_idx] if dummy_categ is not None else torch.zeros((end_idx-i, 1), dtype=torch.long).to(device)
                
                outputs = model(batch_dummy, batch_X)
                all_outputs.append(outputs.cpu())
                all_targets.append(batch_y.cpu())
                
            outputs = torch.cat(all_outputs, dim=0)
            targets = torch.cat(all_targets, dim=0)
        else:
            # Process all at once
            outputs = model(dummy_categ, X.to(device))
            targets = y.to(device)
    
    # Get predictions
    _, predicted = torch.max(outputs.cpu(), 1)
    y_true = targets.cpu().numpy()
    y_pred = predicted.numpy()
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Calculate loss
    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs.cpu(), targets.cpu()).item()
    
    model.train()
    
    return {
        'loss': loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

# Create simple training function
def train_tab_transformer(model, X_train, y_train, X_test=None, y_test=None, 
                          epochs=100, batch_size=256, lr=1e-4, patience=10, 
                          num_cpus=60, model_dir_path='.'):
    """Train the TabTransformer model"""
    global model_dir
    model_dir = model_dir_path
    
    # Convert data to PyTorch datasets
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # Increase batch size for multi-CPU training to better utilize parallelism
    if torch.get_num_threads() > 1:
        print(f"Adjusting batch size for {torch.get_num_threads()} CPU threads")
        # Scale the batch size proportionally to the number of CPUs, but cap it to avoid memory issues
        batch_size = min(batch_size * 4, 1024)  # Increased batch size for multi-CPU processing
        print(f"Using batch size: {batch_size}")
        logging.info(f"Adjusted batch size to {batch_size} for {torch.get_num_threads()} CPU threads")
    
    n_samples = X_train.shape[0]
    n_batches = n_samples // batch_size + (1 if n_samples % batch_size != 0 else 0)
    
    # For FTTransformer, we need to create a dummy categorical tensor since the model expects it
    dummy_categ_train = torch.zeros((X_train.shape[0], 1), dtype=torch.long).to(device)
    if X_test is not None:
        dummy_categ_test = torch.zeros((X_test.shape[0], 1), dtype=torch.long).to(device)
    
    # Early stopping variables
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    early_stopping_counter = 0
    early_stopping = False
    
    # Metrics tracking
    metrics_history = {
        'train_loss': [], 'val_loss': [],
        'train_accuracy': [], 'val_accuracy': [],
        'train_precision': [], 'val_precision': [],
        'train_recall': [], 'val_recall': [],
        'train_f1': [], 'val_f1': [],
        'epoch_time': [], 'learning_rate': []
    }
    
    model.train()
    
    # Print training header (tabular format)
    header = f"\n{'='*130}\nFTTransformer Training Started - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*130}"
    print(header)
    logging.info(header)
    
    col_header = f"{'Epoch':<8}{'Tr Loss':<12}{'Tr Acc':<12}{'Tr F1':<12}{'Val Loss':<12}{'Val Acc':<12}{'Val F1':<12}{'Time':<10}{'Status':<20}"
    separator = "-" * 130
    print(col_header)
    print(separator)
    logging.info(col_header)
    logging.info(separator)
    
    training_start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        epoch_loss = 0
        
        # Create an inner progress bar for batches
        batch_progress = tqdm(range(n_batches), 
                             desc=f"Epoch {epoch+1}/{epochs}", 
                             unit="batch",
                             leave=False)
        
        # Training loop
        for i in batch_progress:
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_samples)
            
            batch_X = X_train[start_idx:end_idx].to(device)
            batch_y = y_train[start_idx:end_idx].to(device)
            batch_dummy = dummy_categ_train[start_idx:end_idx]
            
            optimizer.zero_grad()
            
            # For FTTransformer, pass the dummy categorical tensor and continuous features
            outputs = model(batch_dummy, batch_X)
            
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update batch progress bar with current loss
            batch_progress.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_train_loss = epoch_loss / n_batches
        
        # Calculate training metrics after each epoch
        train_metrics = calculate_metrics(
            model, X_train, y_train, 
            dummy_categ=dummy_categ_train, 
            batch_size=batch_size
        )
        
        # Calculate validation metrics after each epoch
        val_metrics = calculate_metrics(
            model, X_test, y_test, 
            dummy_categ=dummy_categ_test, 
            batch_size=batch_size
        )
        
        # Calculate epoch time
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        
        # Store metrics for plotting
        metrics_history['train_loss'].append(train_metrics['loss'])
        metrics_history['val_loss'].append(val_metrics['loss'])
        metrics_history['train_accuracy'].append(train_metrics['accuracy'])
        metrics_history['val_accuracy'].append(val_metrics['accuracy'])
        metrics_history['train_precision'].append(train_metrics['precision'])
        metrics_history['val_precision'].append(val_metrics['precision'])
        metrics_history['train_recall'].append(train_metrics['recall'])
        metrics_history['val_recall'].append(val_metrics['recall'])
        metrics_history['train_f1'].append(train_metrics['f1'])
        metrics_history['val_f1'].append(val_metrics['f1'])
        metrics_history['epoch_time'].append(epoch_time)
        
        # Determine status based on validation F1 (better for imbalanced data)
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_val_loss = val_metrics['loss']
            early_stopping_counter = 0
            status = "BEST MODEL"
            # Save best model to model directory
            best_model_path = os.path.join(model_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_f1': val_metrics['f1'],
                'val_accuracy': val_metrics['accuracy'],
                'val_loss': val_metrics['loss'],
            }, best_model_path)
        else:
            early_stopping_counter += 1
            status = f"patience {early_stopping_counter}/{patience}"
        
        # Print tabular row
        row = f"{epoch+1:<8}{train_metrics['loss']:<12.4f}{train_metrics['accuracy']:<12.4f}{train_metrics['f1']:<12.4f}{val_metrics['loss']:<12.4f}{val_metrics['accuracy']:<12.4f}{val_metrics['f1']:<12.4f}{epoch_time:<10.1f}{status:<20}"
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
                'metrics_history': metrics_history,
                'best_val_f1': best_val_f1,
            }, checkpoint_path)
            print(f"  [Checkpoint saved: epoch {epoch+1}]")
        
        # Check early stopping
        if early_stopping_counter >= patience:
            stop_msg = f"\n{'='*130}\nEarly stopping triggered after {epoch + 1} epochs. Best Val F1: {best_val_f1:.4f}\n{'='*130}"
            print(stop_msg)
            logging.info(stop_msg)
            early_stopping = True
            break
    
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time
    
    # Print training summary
    summary = f"""
{'='*130}
Training Complete!
Total time: {total_training_time:.2f} seconds ({total_training_time/60:.1f} minutes)
Best Validation F1: {best_val_f1:.4f}
Best Validation Loss: {best_val_loss:.4f}
Average epoch time: {np.mean(metrics_history['epoch_time']):.2f} seconds
{'='*130}
"""
    print(summary)
    logging.info(summary)
    
    # Plot metrics
    plot_metrics(metrics_history, model_dir)
    
    return metrics_history, early_stopping

# Function to plot all metrics
def plot_metrics(metrics_history, save_dir='.'):
    metrics_to_plot = [
        ('loss', 'Loss'),
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1 Score')
    ]
    
    plt.figure(figsize=(15, 15))
    
    for i, (metric_key, metric_title) in enumerate(metrics_to_plot, 1):
        plt.subplot(3, 2, i)
        
        train_key = f'train_{metric_key}'
        val_key = f'val_{metric_key}'
        
        plt.plot(metrics_history[train_key], label=f'Training {metric_title}')
        plt.plot(metrics_history[val_key], label=f'Validation {metric_title}')
        
        plt.title(f'{metric_title} over epochs')
        plt.xlabel('Epochs')
        plt.ylabel(metric_title)
        plt.legend()
        plt.grid(True)
    
    # Plot time per epoch if available
    if 'epoch_time' in metrics_history and len(metrics_history['epoch_time']) > 0:
        plt.subplot(3, 2, 6)
        plt.plot(metrics_history['epoch_time'], label='Time per epoch')
        plt.title('Time per epoch')
        plt.xlabel('Epochs')
        plt.ylabel('Time (seconds)')
        plt.grid(True)
    
    plt.tight_layout()
    plot_filename = os.path.join(save_dir, f"training_metrics_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(plot_filename)
    logging.info(f"Saved metrics plot to {plot_filename}")
    plt.close()


def main(args):
    """Main training function"""
    global model_dir, log_filename, device, scaler, label_encoder
    
    # Create model output directory
    model_dir = create_model_output_dir(args.save_dir, 'TabTransformer')

    # Set number of CPUs to use
    num_cpus = args.num_cpus
    torch.set_num_threads(num_cpus)
    print(f"Using {num_cpus} CPU threads for PyTorch operations")
    print(f"\nTraining Configuration:")
    print(f"  Data path: {args.data_path}")
    print(f"  Model: dim={args.dim}, depth={args.depth}, heads={args.heads}")
    print(f"  Training: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}")
    print(f"  Early stopping patience: {args.patience}")

    # Set up logging in model directory
    log_filename = os.path.join(model_dir, 'training.log')
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    logging.info(f"Starting TabTransformer training with {num_cpus} CPU threads")

    df = pd.read_csv(args.data_path)
    print(f"Loaded dataset from {args.data_path}")

    # Remove non-predictive columns
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
        print("Removed 'id' column (non-predictive)")
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
        print("Removed 'label' column (redundant with attack_cat)")

    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print("\nCategorical columns:")
    print(categorical_cols)

    # Create a copy of the DataFrame to work with
    df_copy = df.copy()

    # Define the column transformer with OneHotEncoder for categorical columns
    # We'll handle the target column separately
    target_col = 'attack_cat'
    categorical_cols_no_target = [col for col in categorical_cols if col != target_col]

    # Apply OneHotEncoder to categorical columns (except the target)
    encoder = None
    if categorical_cols_no_target:
        # Initialize OneHotEncoder with appropriate parameters
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        
        # Fit and transform the categorical columns
        encoded_data = encoder.fit_transform(df_copy[categorical_cols_no_target])
        
        # Get the feature names after encoding
        encoded_feature_names = encoder.get_feature_names_out(categorical_cols_no_target)
        
        # Create a DataFrame with the encoded data
        encoded_df = pd.DataFrame(encoded_data, columns=encoded_feature_names)
        
        # Drop the original categorical columns and concatenate the encoded columns
        df_copy = df_copy.drop(columns=categorical_cols_no_target)
        df_encoded = pd.concat([df_copy, encoded_df], axis=1)
        
        print("\nShape after one-hot encoding:", df_encoded.shape)
        print(f"Number of new features created: {len(encoded_feature_names)}")
    else:
        df_encoded = df_copy
        print("\nNo categorical columns to encode (excluding target)")

    # Look at unique values in potential target columns
    if 'attack_cat' in df.columns:
        print("Unique values in 'attack_cat' column:")
        print(df['attack_cat'].value_counts())
        target_col = 'attack_cat'

    # Separate features
    X = df_encoded.drop(columns=[target_col], errors='ignore')

    # For categorical target (attack_cat), we need to encode it
    if target_col in df.columns and df[target_col].dtype == 'object':
        # Get the target values
        y_raw = df[target_col]
        
        # Encode categorical target with LabelEncoder
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw)
        
        # Print mapping for reference
        classes_mapping = {i: cls for i, cls in enumerate(label_encoder.classes_)}
        print(f"Target classes encoding mapping: {classes_mapping}")
    else:
        y = df_encoded[target_col]

    print(f"Feature set shape: {X.shape}")
    print(f"Target variable shape: {y.shape if hasattr(y, 'shape') else (len(y),)}")
    print(f"Target unique values: {np.unique(y)}")

    # Apply Min-Max scaling to the features
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)

    # Convert back to DataFrame to maintain column names
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y, test_size=args.test_size, random_state=args.seed, stratify=y)

    # Check if CUDA is available and set the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # First, we need to prepare our data for the TabTransformer
    # We need to identify categorical and continuous columns
    numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_cols_data = X.select_dtypes(exclude=['float64', 'int64']).columns.tolist()

    print(f"Number of numerical features: {len(numerical_cols)}")
    print(f"Number of categorical features: {len(categorical_cols_data)}")

    # For categorical data, we need to know unique values in each column
    categories = []
    if len(categorical_cols_data) > 0:
        for col in categorical_cols_data:
            categories.append(X[col].nunique())
        print(f"Categories per feature: {categories}")
    else:
        print("No categorical features found, using numerical only")

    # Convert data to torch tensors
    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Get the number of unique target classes
    num_classes = len(np.unique(y))
    print(f"Number of target classes: {num_classes}")

    # Initialize TabTransformer model using command line arguments
    tab_transformer = FTTransformer(
        categories=tuple([1]),               # Dummy category since we need at least one
        num_continuous=X_train.shape[1],     # all features are continuous after preprocessing
        dim=args.dim,                        # dimension
        dim_out=num_classes,                 # number of output classes
        depth=args.depth,                    # depth
        heads=args.heads,                    # heads
        attn_dropout=args.attn_dropout,      # attention dropout
        ff_dropout=args.ff_dropout           # feed forward dropout
    ).to(device)

    # Wrap the model with DataParallel to utilize multiple CPUs
    if device.type == 'cpu' and num_cpus > 1:
        tab_transformer = DataParallel(tab_transformer, device_ids=None)
        print(f"Model wrapped with DataParallel to utilize {num_cpus} CPUs")

    # Train the model
    print("Training Tab Transformer...")
    logging.info("Starting Tab Transformer training")

    training_start_time = time.time()
    metrics_history, early_stopped = train_tab_transformer(
        tab_transformer, 
        X_train_tensor, 
        y_train_tensor,
        X_test_tensor,
        y_test_tensor,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        patience=args.patience,
        num_cpus=num_cpus,
        model_dir_path=model_dir
    )
    training_end_time = time.time()
    total_training_time = training_end_time - training_start_time

    print(f"Total training time: {total_training_time:.2f} seconds")
    logging.info(f"Total training time: {total_training_time:.2f} seconds")

    # Save the trained model and preprocessing objects
    print("Saving trained model and preprocessing objects...")
    logging.info("Saving trained model and preprocessing objects")

    # Save all artifacts to model directory
    print(f"\nSaving all artifacts to: {model_dir}")
    logging.info(f"Saving all artifacts to: {model_dir}")

    save_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save model configuration for reconstruction
    model_config = {
        'num_continuous': X_train.shape[1],
        'num_classes': num_classes,
        'categories': tuple([1]),
        'dim': args.dim,
        'dim_out': num_classes,
        'depth': args.depth,
        'heads': args.heads,
        'attn_dropout': args.attn_dropout,
        'ff_dropout': args.ff_dropout
    }

    # Save the full model for explainability compatibility
    model_filename = os.path.join(model_dir, 'final_model.pkl')
    torch.save({
        'model_state_dict': tab_transformer.state_dict(),
        'model_config': model_config,
        'full_model': tab_transformer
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
    if label_encoder is not None:
        encoder_filename = os.path.join(model_dir, 'label_encoder.pkl')
        with open(encoder_filename, 'wb') as f:
            pickle.dump(label_encoder, f)
        print(f"  Label encoder saved to {encoder_filename}")
        logging.info(f"Label encoder saved to {encoder_filename}")

    # Save the one-hot encoder if it exists
    if encoder is not None:
        onehot_filename = os.path.join(model_dir, 'onehot_encoder.pkl')
        with open(onehot_filename, 'wb') as f:
            pickle.dump(encoder, f)
        print(f"  One-hot encoder saved to {onehot_filename}")
        logging.info(f"One-hot encoder saved to {onehot_filename}")

    # Save model configuration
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

    print(f"All files saved with timestamp: {save_timestamp}")
    logging.info(f"All files saved with timestamp: {save_timestamp}")

    # Evaluate the model
    tab_transformer.eval()
    logging.info("Starting final model evaluation")
    eval_start_time = time.time()

    with torch.no_grad():
        # Create a dummy categorical tensor for FTTransformer
        dummy_categ_test = torch.zeros((X_test_tensor.shape[0], 1), dtype=torch.long).to(device)
        
        # Use a larger batch size for evaluation on multi-CPU setup
        batch_size = 1024 if torch.get_num_threads() > 1 else 256
        test_samples = X_test_tensor.shape[0]
        all_predicted = []
        
        # Process test data in batches to avoid memory issues with large test sets
        for i in tqdm(range(0, test_samples, batch_size), desc="Evaluating model"):
            end_idx = min(i + batch_size, test_samples)
            batch_X = X_test_tensor[i:end_idx].to(device)
            batch_dummy = dummy_categ_test[i:end_idx]
            
            # Pass both the dummy categorical tensor and the continuous features
            batch_outputs = tab_transformer(batch_dummy, batch_X)
            
            _, batch_predicted = torch.max(batch_outputs, 1)
            all_predicted.append(batch_predicted.cpu().numpy())
        
        # Combine all predictions
        predicted = np.concatenate(all_predicted)
        tab_transformer_accuracy = accuracy_score(y_test, predicted)
        
        # Get the full classification report
        class_report = classification_report(y_test, predicted)
        
        eval_end_time = time.time()
        eval_time = eval_end_time - eval_start_time
        
        # Print and log final results
        final_results = f"\nTab Transformer Final Evaluation (completed in {eval_time:.2f}s):\n"
        final_results += f"Final Accuracy: {tab_transformer_accuracy:.4f}\n"
        final_results += f"Classification Report:\n{class_report}"
        
        print(final_results)
        logging.info(final_results)
        
        # Log end of training session
        logging.info("TabTransformer training and evaluation complete")
    
    return {
        'metrics_history': metrics_history,
        'model_dir': model_dir,
        'accuracy': tab_transformer_accuracy
    }


if __name__ == "__main__":
    args = parse_args()
    try:
        results = main(args)
        print("\n🎉 TabTransformer training completed successfully!")
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        logging.error(f"Training failed with error: {str(e)}", exc_info=True)
        raise
