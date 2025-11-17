import serial
import time
import numpy as np
import librosa
import joblib
from collections import deque

# --- Configuration ---
# --- Serial Port Configuration ---
# IMPORTANT: Change this to your ESP32's serial port.
SERIAL_PORT = 'COM8' # Make sure this matches your ESP32 port
BAUD_RATE = 115200

# --- Audio Settings (MUST match your ESP32 firmware) ---
ESP32_SAMPLE_RATE = 16000
BUFFER_SIZE_SAMPLES = 1024
BUFFER_SIZE_BYTES = BUFFER_SIZE_SAMPLES * 2 # 2 bytes per 16-bit sample

# --- Model & AI Configuration ---
# CRITICAL: This list MUST EXACTLY match the one from your training script.
MODEL_SAMPLE_RATE = 44100
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car"]
LABEL_MAP = {label: i for i, label in enumerate(CATEGORIES)}
REVERSE_LABEL_MAP = {i: label for label, i in LABEL_MAP.items()}

MODEL_FILE = "final_model.joblib"

# --- Prediction Logic Configuration ---
prediction_history = deque(maxlen=5) # Store the last 5 predictions
last_alert_time = 0
ALERT_COOLDOWN = 3.0 # Cooldown of 3 seconds after an alert

# --- TDOA Direction Finding Configuration ---
# This is a simple threshold. If the lag is more than this, we declare a direction.
# You may need to TUNE this value by testing.
LAG_THRESHOLD = 3 

# --- Feature Extraction Function ---
def extract_features(audio_data, sample_rate):
    """
    Extracts the same 'expert-level' features used for training.
    This MUST match the function in your train_model.py script.
    """
    try:
        if sample_rate != MODEL_SAMPLE_RATE:
            audio_data = librosa.resample(y=audio_data, orig_sr=sample_rate, target_sr=MODEL_SAMPLE_RATE)
        
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=MODEL_SAMPLE_RATE, n_mfcc=60).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio_data, sr=MODEL_SAMPLE_RATE).T, axis=0)
        spec_contrast = np.mean(librosa.feature.spectral_contrast(y=audio_data, sr=MODEL_SAMPLE_RATE).T, axis=0)
        mel_spectrogram = np.mean(librosa.feature.melspectrogram(y=audio_data, sr=MODEL_SAMPLE_RATE).T, axis=0)

        return np.hstack([mfccs, chroma, spec_contrast, mel_spectrogram])
    except Exception:
        return None

def find_direction(audio_left, audio_right):
    """
    Determines direction by finding the time lag between two audio signals
    using cross-correlation.
    """
    try:
        # Calculate the cross-correlation
        correlation = np.correlate(audio_left, audio_right, mode='full')
        # Find the index of the peak correlation
        lag_index = np.argmax(correlation)
        # Calculate the lag (time delay)
        lag = lag_index - (len(audio_right) - 1)
        
        print(f"Debug: TDOA Lag = {lag}") # For debugging

        if lag > LAG_THRESHOLD:
            return "LEFT"
        elif lag < -LAG_THRESHOLD:
            return "RIGHT"
        else:
            return "FRONT"
    except Exception:
        return "FRONT" # Default to FRONT if calculation fails

def main():
    """Main function to run the live prediction loop."""
    global last_alert_time

    # Load the trained AI model
    try:
        model = joblib.load(MODEL_FILE)
        print(f"Successfully loaded model: {MODEL_FILE}")
    except FileNotFoundError:
        print(f"FATAL ERROR: Model file '{MODEL_FILE}' not found.")
        print("Please run train_model.py first to create the model.")
        return

    # Connect to the ESP32
    try:
        esp32 = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        print(f"Successfully connected to ESP32 on {SERIAL_PORT}")
    except serial.SerialException as e:
        print(f"FATAL ERROR: Could not open serial port {SERIAL_PORT}.")
        print(f"Error: {e}")
        return

    print("\n--- Starting Live Prediction ---")
    
    try:
        while True:
            # --- 1. Read Audio Stream ---
            # Wait for and read the audio chunk from the LEFT mic
            raw_audio_left = esp32.read(BUFFER_SIZE_BYTES)
            # Wait for and read the audio chunk from the RIGHT mic
            raw_audio_right = esp32.read(BUFFER_SIZE_BYTES)

            if len(raw_audio_left) == BUFFER_SIZE_BYTES and len(raw_audio_right) == BUFFER_SIZE_BYTES:
                
                # --- 2. Decode Audio ---
                audio_left = np.frombuffer(raw_audio_left, dtype=np.int16).astype(np.float32) / 32767.0
                audio_right = np.frombuffer(raw_audio_right, dtype=np.int16).astype(np.float32) / 32767.0

                # --- 3. Classify the Sound ("What") ---
                # We only need to classify one channel.
                features = extract_features(audio_left, ESP32_SAMPLE_RATE)
                
                if features is not None:
                    features = features.reshape(1, -1)
                    prediction_index = model.predict(features)[0]
                    predicted_label = REVERSE_LABEL_MAP.get(prediction_index, "Unknown")
                    
                    prediction_history.append(predicted_label)
                    #print(f"Raw Prediction: {predicted_label}") # For debugging

                    if len(prediction_history) == prediction_history.maxlen:
                        most_common = max(set(prediction_history), key=list(prediction_history).count)
                        
                        current_time = time.time()
                        if most_common != 'background' and (current_time - last_alert_time > ALERT_COOLDOWN):
                            consensus_count = list(prediction_history).count(most_common)
                            if consensus_count >= 3:
                                
                                # --- 4. Find the Direction ("Where") ---
                                direction = find_direction(audio_left, audio_right)
                                
                                # --- 5. Send the Final Command ---
                                command = f"{most_common.upper()}:{direction}\n"
                                esp32.write(command.encode())
                                
                                print(f"--- ALERT SENT: Stable detection of {most_common.upper()} ({direction}) ---")
                                last_alert_time = current_time
                                prediction_history.clear()
            else:
                # Flush the buffer if we get out of sync
                esp32.reset_input_buffer()

    except KeyboardInterrupt:
        print("\nStopping prediction.")
    except Exception as e:
        print(f"An error occurred in the main loop: {e}")
    
    esp32.close()
    print("Serial connection closed.")

if __name__ == "__main__":
    main()