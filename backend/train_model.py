import os
import time
import numpy as np
import librosa
import soundfile as sf
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import pandas as pd

# --- Configuration ---
# --- DATA AUGMENTATION ---
# Enabled by default for the final, high-accuracy model.
AUGMENT_DATA = True

# --- Multi-Class Sound Categories ---
# !!! CRITICAL: This list MUST exactly match the folder names in your 'final_dataset' directory !!!
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car_horn"] # ADDED "car"
LABEL_MAP = {label: i for i, label in enumerate(CATEGORIES)}
REVERSE_LABEL_MAP = {i: label for label, i in LABEL_MAP.items()}

# Audio settings
SAMPLERATE = 44100

# Data and model paths
DATA_DIR = "final_dataset"
MODEL_FILE = "final_model.joblib"

# --- Data Augmentation Functions ---
def add_noise(data, noise_factor=0.005):
    """Adds random noise to an audio signal."""
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    return augmented_data

def shift_pitch(data, sample_rate, pitch_factor=2):
    """Shifts the pitch of an audio signal."""
    return librosa.effects.pitch_shift(y=data, sr=sample_rate, n_steps=pitch_factor)

# --- Machine Learning Functions ---
def extract_features(audio_data, sample_rate):
    """Extracts an expert-level set of features from audio data."""
    try:
        if sample_rate != SAMPLERATE:
            audio_data = librosa.resample(y=audio_data, orig_sr=sample_rate, target_sr=SAMPLERATE)
        
        # 1. MFCCs (captures timbre) - Increased detail
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=SAMPLERATE, n_mfcc=60).T, axis=0)
        
        # 2. Chroma (captures pitch information)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio_data, sr=SAMPLERATE).T, axis=0)
        
        # 3. Spectral Contrast (captures texture)
        spec_contrast = np.mean(librosa.feature.spectral_contrast(y=audio_data, sr=SAMPLERATE).T, axis=0)
        
        # 4. Mel Spectrogram (captures energy distribution over time) - NEW FEATURE
        mel_spectrogram = np.mean(librosa.feature.melspectrogram(y=audio_data, sr=SAMPLERATE).T, axis=0)

        # Combine all features into our final "expert fingerprint"
        return np.hstack([mfccs, chroma, spec_contrast, mel_spectrogram])
    except Exception as e:
        print(f"    Error extracting features: {e}")
        return None

def load_data():
    """Loads all audio files, applies augmentation, and extracts features."""
    print("--- Starting Data Loading Process ---")
    features = []
    labels = []
    
    for category, label_index in LABEL_MAP.items():
        category_dir = os.path.join(DATA_DIR, category)
        if not os.path.exists(category_dir):
            print(f"Warning: Directory not found, skipping: {category_dir}")
            continue
        

        print(f"Loading data for '{category}'...")
        file_count = 0
        for filename in os.listdir(category_dir):
            if filename.endswith(('.wav', '.mp3', '.flac')):
                filepath = os.path.join(category_dir, filename)
                try:
                    audio, sr = sf.read(filepath, dtype='float32')
                    if len(audio) == 0: continue
                    if audio.ndim > 1: audio = audio.mean(axis=1)

                    # --- Original Features ---
                    feature = extract_features(audio, sr)
                    if feature is not None:
                        features.append(feature)
                        labels.append(label_index)
                        file_count += 1
                    

                    # --- Data Augmentation ---
                    if AUGMENT_DATA and category != 'background': # Don't augment background noise
                        # Add noisy version
                        noisy_audio = add_noise(audio)
                        noisy_feature = extract_features(noisy_audio, sr)
                        if noisy_feature is not None:
                            features.append(noisy_feature)
                            labels.append(label_index)
                        
                except Exception as e:
                    print(f"  Could not process file {filename}: {e}")
                
        print(f"  Loaded {file_count} original files.")
    
    
    print(f"\n--- Total samples to train on: {len(features)} ---")
    return np.array(features), np.array(labels)

def train_model():
    """Trains the XGBoost model and saves it."""
    features, labels = load_data()

    if len(features) < 100 or len(set(labels)) < 2:
        print("Not enough data to train. Please check your 'final_dataset' folder and ensure you have at least two categories with data.")
        return
    

    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)
    
    # --- MODEL: Using XGBoost with increased estimators for more power ---
    model = xgb.XGBClassifier(objective='multi:softmax', num_class=len(CATEGORIES), 
                              n_estimators=300, use_label_encoder=False, 
                              eval_metric='mlogloss', n_jobs=-1, random_state=42)
    
    print("\nTraining the final XGBoost model... This will be the longest training run.")
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds.")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel trained with an accuracy of: {accuracy * 100:.2f}%")
    
    # --- Formatted Confusion Matrix ---
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    active_labels_indices = sorted(list(set(y_train) | set(y_test)))
    active_labels_names = [REVERSE_LABEL_MAP[i] for i in active_labels_indices]
    cm_df = pd.DataFrame(cm, index=active_labels_names, columns=active_labels_names)
    print(cm_df)
    
    # Save the final model
    joblib.dump(model, MODEL_FILE)
    print(f"\nModel successfully saved to '{MODEL_FILE}'")

# --- Main Program Logic ---
if __name__ == "__main__":
    train_model()