import serial
import time
import numpy as np
import librosa
import joblib
import sounddevice as sd
from collections import deque

# --- Configuration ---
# --- Serial Port Configuration ---
# IMPORTANT: Change this to your ESP32's serial port.
# On Windows: 'COM3', 'COM4', etc.
# On Mac/Linux: '/dev/tty.usbserial-XXXX' or '/dev/ttyUSB0'.
SERIAL_PORT = 'COM3' 
BAUD_RATE = 115200

# --- Model & Audio Configuration ---
# CRITICAL: This list MUST EXACTLY match the one from your training script.
CATEGORIES = ["ambulance", "background", "firetruck", "police"]
LABEL_MAP = {label: i for i, label in enumerate(CATEGORIES)}
REVERSE_LABEL_MAP = {i: label for label, i in LABEL_MAP.items()}

MODEL_FILE = "final_model.joblib"
SAMPLERATE = 44100
CHANNELS = 1
WINDOW_SIZE = 8192 # Use a larger window for stability

# --- Prediction Logic Configuration ---
prediction_history = deque(maxlen=5) # Store the last 5 predictions
last_alert_time = 0
ALERT_COOLDOWN = 3.0 # Cooldown of 3 seconds after an alert

# --- Machine Learning Functions ---
def extract_features(audio_data, sample_rate):
    """Extracts the same expert-level features used for training."""
    try {
        if sample_rate != SAMPLERATE {
            audio_data = librosa.resample(y=audio_data, orig_sr=sample_rate, target_sr=SAMPLERATE)
        }
        
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=SAMPLERATE, n_mfcc=60).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio_data, sr=SAMPLERATE).T, axis=0)
        spec_contrast = np.mean(librosa.feature.spectral_contrast(y=audio_data, sr=SAMPLERATE).T, axis=0)
        mel_spectrogram = np.mean(librosa.feature.melspectrogram(y=audio_data, sr=SAMPLERATE).T, axis=0)

        return np.hstack([mfccs, chroma, spec_contrast, mel_spectrogram])
    }
    except Exception {
        return None
    }

def main():
    """Main function to run the live prediction loop."""
    global last_alert_time

    # Load the trained AI model
    try {
        model = joblib.load(MODEL_FILE)
        print(f"Successfully loaded model: {MODEL_FILE}")
    }
    except FileNotFoundError {
        print(f"FATAL ERROR: Model file '{MODEL_FILE}' not found. Please run train_model.py first.")
        return
    }

    # Connect to the ESP32 (optional, for hardware integration)
    esp32 = None
    try {
        # esp32 = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        # time.sleep(2)
        # print(f"Successfully connected to ESP32 on {SERIAL_PORT}")
        print("NOTE: ESP32 connection is commented out. Detections will be printed to the console.")
    }
    except serial.SerialException as e {
        print(f"Warning: Could not open serial port {SERIAL_PORT}. Will only print to console.")
        print(f"Error: {e}")
    }

    print("\n--- Starting Live Prediction ---")
    try {
        with sd.InputStream(channels=CHANNELS, samplerate=SAMPLERATE, blocksize=WINDOW_SIZE) as stream {
            while True {
                audio_chunk, overflowed = stream.read(WINDOW_SIZE)
                if overflowed {
                    print("!!! WARNING: Input overflowed, audio data was lost !!!")
                }

                features = extract_features(audio_chunk[:, 0], SAMPLERATE)
                if features is not None {
                    features = features.reshape(1, -1)
                    prediction_index = model.predict(features)[0]
                    predicted_label = REVERSE_LABEL_MAP.get(prediction_index, "Unknown")
                    
                    prediction_history.append(predicted_label)
                    print(f"Raw Prediction: {predicted_label}") # For debugging

                    if len(prediction_history) == prediction_history.maxlen {
                        most_common = max(set(prediction_history), key=list(prediction_history).count)
                        
                        current_time = time.time()
                        if most_common != 'background' and (current_time - last_alert_time > ALERT_COOLDOWN) {
                            consensus_count = list(prediction_history).count(most_common)
                            if consensus_count >= 3 {
                                
                                # --- Send Command to ESP32 ---
                                # This is where you would add the TDOA logic for direction
                                direction = "FRONT" 
                                command = f"{most_common.upper()}:{direction}\n"
                                
                                if esp32 {
                                    esp32.write(command.encode())
                                }
                                
                                print(f"--- ALERT: Stable detection of {most_common.upper()} ---")
                                last_alert_time = current_time
                                prediction_history.clear()
                            }
                        }
                    }
                }
            }
        }
    }
    except KeyboardInterrupt {
        print("\nStopping prediction.")
    }
    except Exception as e {
        print(f"An error occurred in the main loop: {e}")
    }

    if esp32 {
        esp32.close()
        print("Serial connection closed.")
    }

if __name__ == "__main__":
    main()

