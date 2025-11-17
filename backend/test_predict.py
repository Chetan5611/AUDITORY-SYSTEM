import sounddevice as sd
import numpy as np
import librosa
import joblib
import time
from collections import deque

# --- Configuration ---
# --- Model & Audio Configuration ---
# CRITICAL: This list MUST EXACTLY match the one from your training script.
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car"]
LABEL_MAP = {label: i for i, label in enumerate(CATEGORIES)}
REVERSE_LABEL_MAP = {i: label for label, i in LABEL_MAP.items()}

MODEL_FILE = "final_model.joblib"
SAMPLERATE = 44100
WINDOW_SIZE = 8192 # Use a larger window for stability

# --- Prediction Logic Configuration ---
prediction_history = deque(maxlen=5) # Stores the last 5 predictions
last_alert_time = 0
ALERT_COOLDOWN = 3.0 # A 3-second cooldown after an alert is shown

# --- Feature Extraction Function ---
def extract_features(audio_data, sample_rate):
    """
    Extracts the same 'expert-level' features used for training.
    This MUST match the function in your train_model.py script.
    """
    try:
        if sample_rate != SAMPLERATE:
            audio_data = librosa.resample(y=audio_data, orig_sr=sample_rate, target_sr=SAMPLERATE)
        
        # 1. MFCCs
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=SAMPLERATE, n_mfcc=60).T, axis=0)
        
        # 2. Chroma
        chroma = np.mean(librosa.feature.chroma_stft(y=audio_data, sr=SAMPLERATE).T, axis=0)
        
        # 3. Spectral Contrast
        spec_contrast = np.mean(librosa.feature.spectral_contrast(y=audio_data, sr=SAMPLERATE).T, axis=0)
        
        # 4. Mel Spectrogram
        # --- FIX: Corrected 'auto_data' to 'audio_data' ---
        mel_spectrogram = np.mean(librosa.feature.melspectrogram(y=audio_data, sr=SAMPLERATE).T, axis=0)

        return np.hstack([mfccs, chroma, spec_contrast, mel_spectrogram])
    except Exception as e:
        print(f"Error in extract_features: {e}")
        return None

# --- Main Program Logic ---
def main():
    """Main function to run the live prediction loop with stable, consensus-based alerting."""
    global last_alert_time

    # Load the trained AI model
    try:
        model = joblib.load(MODEL_FILE)
        print(f"Successfully loaded model: {MODEL_FILE}")
    except FileNotFoundError:
        print(f"FATAL ERROR: Model file '{MODEL_FILE}' not found.")
        print("Please run train_model.py first to create the model.")
        return

    print("\n--- Starting Live Model Test ---")
    print("Speak or play audio into your microphone. Press Ctrl+C to stop.")
    try:
        with sd.InputStream(channels=1, samplerate=SAMPLERATE, blocksize=WINDOW_SIZE) as stream:
            while True:
                audio_chunk, overflowed = stream.read(WINDOW_SIZE)
                if overflowed:
                    print("!!! WARNING: Input overflowed, audio data was lost !!!")

                features = extract_features(audio_chunk[:, 0], SAMPLERATE)
                if features is not None:
                    features = features.reshape(1, -1)
                    
                    # Get the raw prediction for the current chunk
                    prediction_index = model.predict(features)[0]
                    predicted_label = REVERSE_LABEL_MAP.get(prediction_index, "Unknown")
                    
                    # Add the latest prediction to our history
                    prediction_history.append(predicted_label)
                    print(f"Raw Prediction: {predicted_label}") # For debugging

                    # --- NEW: Majority Vote Logic ---
                    # Check for a consensus only when the history buffer is full
                    if len(prediction_history) == prediction_history.maxlen:
                        # Find the most common prediction in the last 5 chunks
                        most_common = max(set(prediction_history), key=list(prediction_history).count)
                        
                        current_time = time.time()
                        # Check if the consensus is NOT background and we're not in a cooldown period
                        if most_common != 'background' and (current_time - last_alert_time > ALERT_COOLDOWN):
                            # Check if the consensus is strong (e.g., appears at least 3 out of 5 times)
                            consensus_count = list(prediction_history).count(most_common)
                            if consensus_count >= 3:
                                print(f"\n--- STABLE ALERT: {most_common.upper()} ---\n")
                                last_alert_time = current_time # Reset the cooldown timer
                                prediction_history.clear() # Clear history to wait for the next event

    except KeyboardInterrupt:
        print("\nStopping test.")
    except Exception as e:
        print(f"An error occurred in the main loop: {e}")

if __name__ == "__main__":
    main()