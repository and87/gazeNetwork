import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import glob
import joblib

# The provided list of landmark indices to be used as features.
ordered_indices = [476, 475, 474, 477, 473, 336, 454, 291, 362, 327, 387, 263, 385, 380, 373, 432, 460, 469, 470, 471,
                   472, 468, 168, 6, 1, 0, 17, 107, 234, 61, 133, 98, 160, 33, 158, 153, 144, 212, 240, 70, 300, 152]


# --- 1. Configuration and Hyperparameters ---
class Config:
    """Configuration class for hyperparameters and paths."""
    DATA_DIR = 'Synthetic-Gaze-Estimation-Dataset--main/Csv'
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001     # Initial Learning Rate
    NUM_EPOCHS = 100
    TEST_SPLIT_SIZE = 0.2
    RANDOM_STATE = 42
    TRAIN_IMAGE_SIZE = (1920, 1080)
    
    # Scheduler Parameters
    PATIENCE = 5              # Epochs to wait before reducing LR
    FACTOR = 0.1              # Factor to reduce LR by (new_lr = lr * factor)
    
    # Save paths
    MODEL_SAVE_PATH = 'models/gaze_model_dynamic_lr.pth'
    SCALER_SAVE_PATH = 'models/gaze_scaler_dynamic_lr.joblib'


# --- 2. Data Loading and Dataset Class ---
def load_data_from_directory(directory_path):
    """Loads and combines all CSV files from a specified directory."""
    if not os.path.isdir(directory_path):
        raise FileNotFoundError(f"Data directory not found: '{directory_path}'.")

    csv_files = glob.glob(os.path.join(directory_path, '*.csv'))
    if not csv_files:
        raise ValueError(f"No CSV files found in directory: {directory_path}")
    
    print(f"Found {len(csv_files)} CSV files to load.")
    df_list = [pd.read_csv(file, sep=';', header=0) for file in csv_files]
    combined_df = pd.concat(df_list, ignore_index=True)
    print(f"Successfully loaded and combined data. Total rows: {len(combined_df)}")
    return combined_df

class GazeDataset(Dataset):
    """
    Custom Dataset class for loading gaze data.
    Handles geometric normalization of landmarks.
    """
    def __init__(self, dataframe, scaler=None, train_image_size=(1920, 1080)):
        self.scaler = scaler
        
        # 1. Extract and Normalize Labels (Target)
        label_columns = ["gaze_direction_x", "gaze_direction_y", "gaze_direction_z"]
        labels = dataframe[label_columns].values.astype(np.float32)
        
        # Normalize labels to unit vectors
        norms = np.linalg.norm(labels, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.labels = labels / norms

        # 2. Extract and Normalize Features (Landmarks)
        landmark_columns = [f"{i}_{axis}" for i in ordered_indices for axis in ['x', 'y']]
        landmarks = dataframe[landmark_columns].values.astype(np.float32)

        # Reshape for geometric manipulation: (N_samples, N_landmarks, 2)
        num_samples = landmarks.shape[0]
        width, height = train_image_size
        landmarks = landmarks.reshape(num_samples, len(ordered_indices), 2)

        # A. Geometric Normalization (relative to image size)
        landmarks[:, :, 0] /= width
        landmarks[:, :, 1] /= height

        # B. Translation Invariance (Center of face becomes 0,0)
        center_of_face = np.mean(landmarks, axis=1, keepdims=True)
        translated_landmarks = landmarks - center_of_face

        # C. Scale Invariance (Face size becomes 1)
        scale = np.mean(np.linalg.norm(translated_landmarks, axis=2), axis=1, keepdims=True)
        scale[scale <= 1e-8] = 1.0
        normalized_landmarks = translated_landmarks / scale[:, :, np.newaxis]

        # Flatten back for MLP input
        self.features = normalized_landmarks.reshape(num_samples, -1)

        # D. Standardization
        if self.scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features)
        else:
            self.features = self.scaler.transform(self.features)

        # Convert to PyTorch Tensors
        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# --- 3. Model Architecture ---
class GazeMLP(nn.Module):
    """A Multilayer Perceptron (MLP) for gaze estimation."""
    def __init__(self, input_size, output_size=3):
        super(GazeMLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_size) 
        )

    def forward(self, x):
        return self.layers(x)


# --- 4. Custom Loss Function ---
class AngularLoss(nn.Module):
    """Calculates the angular error (in radians) between predicted and true vectors."""
    def __init__(self):
        super(AngularLoss, self).__init__()

    def forward(self, y_pred, y_true):
        # Ensure vectors are normalized (unit vectors)
        y_pred = y_pred / (torch.norm(y_pred, dim=1, keepdim=True) + 1e-8)
        y_true = y_true / (torch.norm(y_true, dim=1, keepdim=True) + 1e-8)
        
        # Dot product
        dot_product = torch.sum(y_pred * y_true, dim=1)
        
        # Clip to avoid NaN errors with acos
        dot_product = torch.clamp(dot_product, -1.0, 1.0)
        
        # Calculate angle (radians)
        loss = torch.acos(dot_product)
        return torch.mean(loss)


# --- 5. Training and Evaluation Logic ---
def train_model(config):
    """Main function to run the training and validation process."""
    torch.manual_seed(config.RANDOM_STATE)
    np.random.seed(config.RANDOM_STATE)

    # 1. Load and Split Data
    df = load_data_from_directory(config.DATA_DIR)
    train_df, val_df = train_test_split(
        df, test_size=config.TEST_SPLIT_SIZE, random_state=config.RANDOM_STATE
    )

    # 2. Create Datasets and DataLoaders
    # The scaler is fitted on training data and applied to validation data
    train_dataset = GazeDataset(train_df, train_image_size=config.TRAIN_IMAGE_SIZE)
    val_dataset = GazeDataset(val_df, scaler=train_dataset.scaler, train_image_size=config.TRAIN_IMAGE_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    # 3. Initialize Model, Loss, Optimizer and Scheduler
    input_features = train_dataset.features.shape[1]
    model = GazeMLP(input_size=input_features)

    criterion = AngularLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # Dynamic Learning Rate Scheduler
    # Reduces LR if validation loss stops improving
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=config.FACTOR, 
        patience=config.PATIENCE, 
        verbose=True
    )

    print("\nStarting model training with Dynamic Learning Rate...")
    best_val_loss = np.infty
    wait = 0

    # 4. Training Loop
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        total_train_loss = 0.0
        
        for features, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)

        # 5. Validation Loop
        model.eval()
        all_val_preds = []
        all_val_labels = []
        
        with torch.no_grad():
            for features, labels in val_loader:
                outputs = model(features)
                all_val_preds.append(outputs)
                all_val_labels.append(labels)

        val_preds = torch.cat(all_val_preds)
        val_labels = torch.cat(all_val_labels)
        
        val_loss_rad = criterion(val_preds, val_labels).item()
        val_loss_deg = np.rad2deg(val_loss_rad)

        # 6. Scheduler Step
        # Update the LR based on the validation loss of this epoch
        scheduler.step(val_loss_deg)
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"Epoch [{epoch + 1}/{config.NUM_EPOCHS}], "
            f"LR: {current_lr:.6f}, "
            f"Train Loss (rad): {avg_train_loss:.4f}, "
            f"Val Loss (deg): {val_loss_deg:.2f}"
        )

        # 7. Model Checkpointing (Save Best)
        if val_loss_deg < best_val_loss:
            best_val_loss = val_loss_deg
            wait = 0
            os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
            os.makedirs(os.path.dirname(config.SCALER_SAVE_PATH), exist_ok=True)
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            joblib.dump(train_dataset.scaler, config.SCALER_SAVE_PATH)
        else:
            wait += 1
            # Note: With scheduler, we might want to increase patience for early stopping
            # to allow the model time to recover after an LR drop.
            # Here we keep it linked to the config.
            if wait >= config.PATIENCE + 5: # Give it a bit more time than the scheduler
                print(f"\nEarly stopping: No improvement for {config.PATIENCE + 5} epochs.")
                break

    print(f"\nTraining complete. Best Validation Loss: {best_val_loss:.2f} degrees")
    print(f"Model saved to '{config.MODEL_SAVE_PATH}'")
    print(f"Data scaler saved to '{config.SCALER_SAVE_PATH}'")


if __name__ == '__main__':
    try:
        train_model(Config())
    except Exception as e:
        print(f"An error occurred: {e}")