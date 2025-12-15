import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import glob
import joblib
import time

# The provided list of landmark indices to be used as features.
ordered_indices = [476, 475, 474, 477, 473, 336, 454, 291, 362, 327, 387, 263, 385, 380, 373, 432, 460, 469, 470, 471,
                   472, 468, 168, 6, 1, 0, 17, 107, 234, 61, 133, 98, 160, 33, 158, 153, 144, 212, 240, 70, 300, 152]


# --- 1. Configuration and Hyperparameters ---
class Config:
    """Configuration class for hyperparameters and paths."""
    DATA_DIR = 'Synthetic-Gaze-Estimation-Dataset--main/Csv'
    TEST_SPLIT_SIZE = 0.2
    RANDOM_STATE = 42
    TRAIN_IMAGE_SIZE = (1920, 1080)  # (width, height)
    
    # XGBoost Hyperparameters
    N_ESTIMATORS = 1000      # Number of trees
    LEARNING_RATE = 0.05     # Learning rate (eta)
    MAX_DEPTH = 6            # Maximum depth of a tree
    
    # Save paths
    MODEL_SAVE_PATH = 'models/xgboost_gaze_model.json' 
    SCALER_SAVE_PATH = 'models/xgboost_scaler.joblib'


# --- 2. Data Loading from Multiple Files ---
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


# --- 3. Data Preprocessing and Feature Engineering ---
def preprocess_data(df, image_size, scaler=None, is_training=True):
    """
    Prepares features (X) and labels (y) for XGBoost.
    Includes geometric normalization of landmarks.
    """
    print("Preprocessing data...")
    
    # 1. Extract Labels (Target)
    label_columns = ["gaze_direction_x", "gaze_direction_y", "gaze_direction_z"]
    y = df[label_columns].values.astype(np.float32)
    
    # Normalize labels to unit vectors
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    y = y / norms

    # 2. Extract and Normalize Features (Landmarks)
    landmark_columns = [f"{i}_{axis}" for i in ordered_indices for axis in ['x', 'y']]
    landmarks = df[landmark_columns].values.astype(np.float32)
    
    # Reshape for geometric manipulation: (N_samples, N_landmarks, 2)
    num_samples = landmarks.shape[0]
    width, height = image_size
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

    # Flatten back for XGBoost input: (N_samples, N_landmarks * 2)
    X = normalized_landmarks.reshape(num_samples, -1)

    # D. Standardization (using StandardScaler)
    if is_training:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        if scaler is None:
            raise ValueError("Scaler must be provided for the test set.")
        X = scaler.transform(X)

    return X, y, scaler


# --- 4. Evaluation Metrics ---
def calculate_mean_angular_error(y_true, y_pred):
    """
    Calculates the mean angular error in degrees between predicted and true vectors.
    Also provides detailed statistics (Accuracy, Max Error).
    """
    # Ensure vectors are unit vectors
    y_true_norm = y_true / np.linalg.norm(y_true, axis=1, keepdims=True)
    y_pred_norm = y_pred / np.linalg.norm(y_pred, axis=1, keepdims=True)

    # Dot product (cosine similarity)
    dot_product = np.sum(y_true_norm * y_pred_norm, axis=1)
    
    # Clip to avoid numerical errors outside [-1, 1]
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    # Convert to angles
    angles_rad = np.arccos(dot_product)
    angles_deg = np.degrees(angles_rad)
    
    # Calculate Metrics
    mae = np.mean(angles_deg)
    max_error = np.max(angles_deg)
    
    # Accuracy thresholds
    acc_2 = np.mean(angles_deg < 2.0) * 100
    acc_5 = np.mean(angles_deg < 5.0) * 100
    
    print(f"\n--- Detailed Metrics ---")
    print(f"Mean Angular Error (MAE): {mae:.2f}°")
    print(f"Max Error (Worst Case): {max_error:.2f}°")
    print(f"Accuracy (< 2°): {acc_2:.2f}% (High Precision)")
    print(f"Accuracy (< 5°): {acc_5:.2f}% (Acceptable Precision)")
    print(f"------------------------\n")
    
    return mae


# --- 5. Training and Evaluation Logic ---
def train_xgboost(config):
    """Main function to run the XGBoost training and validation process."""
    
    # 1. Data Loading
    df = load_data_from_directory(config.DATA_DIR)
    
    # Split Train/Test
    train_df, val_df = train_test_split(
        df, test_size=config.TEST_SPLIT_SIZE, random_state=config.RANDOM_STATE
    )

    # 2. Preprocessing
    # Prepare training set
    X_train, y_train, scaler = preprocess_data(train_df, config.TRAIN_IMAGE_SIZE, is_training=True)
    
    # Prepare validation set (using the scaler learned from training)
    X_val, y_val, _ = preprocess_data(val_df, config.TRAIN_IMAGE_SIZE, scaler=scaler, is_training=False)

    print(f"\nTraining Set shape: {X_train.shape}, Validation Set shape: {X_val.shape}")

    # 3. Define XGBoost Model
    print("\nStarting XGBoost training...")
    start_time = time.time()

    # Use MultiOutputRegressor because XGBoost native API predicts a single value,
    # but we need to predict X, Y, Z coordinates simultaneously.
    xgb_regressor = xgb.XGBRegressor(
        n_estimators=config.N_ESTIMATORS,
        learning_rate=config.LEARNING_RATE,
        max_depth=config.MAX_DEPTH,
        objective='reg:squarederror',
        n_jobs=-1,            # Use all available CPU cores
        tree_method='hist',   # Faster training method for large datasets
        random_state=config.RANDOM_STATE
    )
    
    model = MultiOutputRegressor(xgb_regressor)

    # 4. Training
    model.fit(X_train, y_train)
    
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")

    # 5. Evaluation
    print("\nEvaluating on Validation Set...")
    preds = model.predict(X_val)
    
    mae_degrees = calculate_mean_angular_error(y_val, preds)
    # Note: Detailed metrics are printed inside the function above

    # 6. Save Model
    # MultiOutputRegressor wraps XGBoost, so we use joblib for saving the full object.
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(model, config.MODEL_SAVE_PATH)
    joblib.dump(scaler, config.SCALER_SAVE_PATH)
    
    print(f"Model saved to: {config.MODEL_SAVE_PATH}")
    print(f"Scaler saved to: {config.SCALER_SAVE_PATH}")


if __name__ == '__main__':
    try:
        train_xgboost(Config())
    except Exception as e:
        print(f"An error occurred: {e}")