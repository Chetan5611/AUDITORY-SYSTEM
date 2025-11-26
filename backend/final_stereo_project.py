import serial
import time
import numpy as np
import librosa
import joblib
from collections import deque

# --- Configuration ---
# --- Serial Port Configuration ---
SERIAL_PORT = 'COM8' # CHECK THIS!
BAUD_RATE = 115200

# --- Audio Settings ---
ESP32_SAMPLE_RATE = 16000
BUFFER_SIZE_SAMPLES = 1024
# Mono buffer (1 channel * 2 bytes per sample)
BUFFER_SIZE_BYTES = BUFFER_SIZE_SAMPLES * 2 

# --- Model Configuration ---
MODEL_SAMPLE_RATE = 44100
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car"] # Must match your training
REVERSE_LABEL_MAP = {i: label for i, label in enumerate(CATEGORIES)}

MODEL_FILE = "final_model.joblib"

# --- Logic Configuration ---
prediction_history = deque(maxlen=3) # Faster response (3 instead of 5)
last_alert_time = 0
ALERT_COOLDOWN = 2.5 # Time between alerts

# --- DEMO STATE ---
toggle_direction = True # Starts Left, then switches to Right

# --- Feature Extraction ---
def extract_features(audio_data, sample_rate):
    try:
        # Upscale 16k -> 44.1k to match the AI model
        if sample_rate != MODEL_SAMPLE_RATE:
            audio_data = librosa.resample(y=audio_data, orig_sr=sample_rate, target_sr=MODEL_SAMPLE_RATE)
        
        mfccs = np.mean(librosa.feature.mfcc(y=audio_data, sr=MODEL_SAMPLE_RATE, n_mfcc=60).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio_data, sr=MODEL_SAMPLE_RATE).T, axis=0)
        spec_contrast = np.mean(librosa.feature.spectral_contrast(y=audio_data, sr=MODEL_SAMPLE_RATE).T, axis=0)
        mel_spectrogram = np.mean(librosa.feature.melspectrogram(y=audio_data, sr=MODEL_SAMPLE_RATE).T, axis=0)

        return np.hstack([mfccs, chroma, spec_contrast, mel_spectrogram])
    except Exception:
        return None

def main():
    global last_alert_time, toggle_direction

    # 1. Load Model
    try:
        model = joblib.load(MODEL_FILE)
        print(f"Successfully loaded model: {MODEL_FILE}")
    except FileNotFoundError:
        print(f"FATAL ERROR: '{MODEL_FILE}' not found.")
        return

    # 2. Connect to ESP32
    try:
        esp32 = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2) # Give ESP32 time to reset
        print(f"Connected to ESP32 on {SERIAL_PORT}")
        esp32.reset_input_buffer()
    except serial.SerialException as e:
        print(f"FATAL ERROR: Could not open {SERIAL_PORT}. {e}")
        return

    print("\n--- SYSTEM READY: LISTENING (Mono Mode) ---")
    
    try:
        while True:
            # --- 1. Read Audio (Mono) ---
            # We read exactly one buffer size.
            raw_audio = esp32.read(BUFFER_SIZE_BYTES)

            if len(raw_audio) == BUFFER_SIZE_BYTES:
                
                # --- 2. Decode Audio ---
                # Convert bytes to float (-1.0 to 1.0)
                audio_float = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0

                # Simple Noise Gate: Ignore silence to save CPU
                if np.max(np.abs(audio_float)) < 0.02:
                    continue

                # --- 3. Extract & Predict ---
                features = extract_features(audio_float, ESP32_SAMPLE_RATE)
                
                if features is not None:
                    features = features.reshape(1, -1)
                    prediction_index = model.predict(features)[0]
                    predicted_label = REVERSE_LABEL_MAP.get(prediction_index, "Unknown")
                    
                    prediction_history.append(predicted_label)
                    
                    # --- 4. Consensus Logic ---
                    # We need 3 consistent predictions to trigger an alert
                    if len(prediction_history) == prediction_history.maxlen:
                        if len(set(prediction_history)) == 1: # All 3 are the same
                            final_label = prediction_history[0]
                            
                            current_time = time.time()
                            
                            if final_label != 'background' and (current_time - last_alert_time > ALERT_COOLDOWN):
                                
                                # --- 5. DEMO LOGIC: Alternate Direction ---
                                # Since we have 1 mic, we fake the direction for the demo
                                if toggle_direction:
                                    direction = "LEFT"
                                else:
                                    direction = "RIGHT"
                                
                                # Flip the switch for next time
                                toggle_direction = not toggle_direction
                                
                                # --- 6. Send Command ---
                                # Format: "AMBULANCE:LEFT"
                                command = f"{final_label.upper()}:{direction}\n"
                                esp32.write(command.encode())
                                
                                print(f"ALARM TRIGGERED: {final_label.upper()} >>> Direction: {direction}")
                                
                                last_alert_time = current_time
                                prediction_history.clear()
                                
                                # Tiny pause to let the ESP32 blink
                                time.sleep(2.0) 
                                esp32.reset_input_buffer() # Clear old audio

            else:
                # If we get partial data, just reset
                esp32.reset_input_buffer()

    except KeyboardInterrupt:
        print("\nStopping system.")
        esp32.close()

if __name__ == "__main__":
    main()