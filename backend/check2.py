import serial
import time
import numpy as np
import librosa
import joblib
from collections import deque

# --- CONFIGURATION ---
SERIAL_PORT = 'COM8'  # <--- CHECK YOUR PORT
BAUD_RATE = 115200

# Audio Settings
ESP_SR = 16000
BUFFER_SAMPLES = 256 
# 256 samples * 2 channels * 2 bytes = 1024 bytes
BUFFER_BYTES = BUFFER_SAMPLES * 2 * 2 

# Model Settings
MODEL_SR = 44100
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car"]
REVERSE_MAP = {i: c for i, c in enumerate(CATEGORIES)}
MODEL_FILE = "final_model.joblib"

# --- TUNING KNOBS (Adjust these to fix sensitivity) ---
CONFIDENCE_THRESHOLD = 0.60  # Only alert if AI is >60% sure
VOL_DIFFERENCE_REQ = 30.0    # Difference in volume to decide L vs R

# Direction State
last_direction = "CENTER"

def extract_features(audio_mono):
    try:
        # Upscale to 44.1k
        audio_hq = librosa.resample(y=audio_mono, orig_sr=ESP_SR, target_sr=MODEL_SR)
        
        mfccs = np.mean(librosa.feature.mfcc(y=audio_hq, sr=MODEL_SR, n_mfcc=60).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio_hq, sr=MODEL_SR).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(y=audio_hq, sr=MODEL_SR).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=audio_hq, sr=MODEL_SR).T, axis=0)
        return np.hstack([mfccs, chroma, contrast, mel])
    except:
        return None

def main():
    print("Loading AI Model...")
    try:
        model = joblib.load(MODEL_FILE)
    except:
        print(f"Error: {MODEL_FILE} not found!")
        return

    print("Connecting to ESP32...")
    try:
        esp = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        esp.reset_input_buffer()
    except:
        print("Error: Hardware not connected.")
        return

    print("\n--- FINAL SYSTEM ACTIVE: PRO MODE ---")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD*100}%")
    
    # History buffers for stability
    label_history = deque(maxlen=3)
    
    while True:
        try:
            raw_data = esp.read(BUFFER_BYTES)
            
            if len(raw_data) == BUFFER_BYTES:
                # 1. Parse Audio
                audio_int16 = np.frombuffer(raw_data, dtype=np.int16)
                
                # Split Left/Right channels
                audio_l = audio_int16[0::2].astype(np.float32) / 32768.0
                audio_r = audio_int16[1::2].astype(np.float32) / 32768.0
                
                # 2. Measure Volume (For Direction)
                vol_l = np.mean(np.abs(audio_l)) * 1000
                vol_r = np.mean(np.abs(audio_r)) * 1000
                
                # 3. AI Prediction (Using Mix)
                audio_mono = (audio_l + audio_r) / 2
                
                # Skip if silent (Noise Gate)
                if max(vol_l, vol_r) < 5.0:
                    print(f"\rStatus: SILENCE    [L: {vol_l:.0f} | R: {vol_r:.0f}]      ", end="", flush=True)
                    continue

                feats = extract_features(audio_mono)
                
                if feats is not None:
                    # PRO TIP: Use predict_proba to get confidence %
                    probs = model.predict_proba(feats.reshape(1, -1))[0]
                    max_prob = np.max(probs)
                    pred_idx = np.argmax(probs)
                    label = REVERSE_MAP.get(pred_idx, "Unknown")
                    
                    # --- DASHBOARD DISPLAY ---
                    # Shows what the AI is thinking in real-time
                    print(f"\rStatus: {label.upper()} ({max_prob*100:.0f}%)  [L: {vol_l:.0f} | R: {vol_r:.0f}]   ", end="", flush=True)

                    # 4. DECISION LOGIC
                    if max_prob > CONFIDENCE_THRESHOLD:
                        label_history.append(label)
                    else:
                        label_history.append("background") # Treat low confidence as background

                    # Check for Consensus (3 in a row)
                    if len(label_history) == 3 and len(set(label_history)) == 1:
                        final_label = label_history[0]
                        
                        # TRIGGER ALERT
                        if final_label not in ["background", "unknown"]:
                            
                            # Determine Direction based on Volume
                            direction = "CENTER"
                            if vol_l > vol_r + VOL_DIFFERENCE_REQ:
                                direction = "LEFT"
                            elif vol_r > vol_l + VOL_DIFFERENCE_REQ:
                                direction = "RIGHT"
                            else:
                                # If vague, default to last known or Left
                                direction = "LEFT" 

                            print(f"\n\n>>> ALERT: {final_label.upper()} detected on {direction} <<<")
                            
                            # Send Command to ESP32
                            # ESP32 Logic:
                            # - If "AMBULANCE" or "FIRE": LED + MOTOR
                            # - If "CAR": LED ONLY
                            cmd = f"{final_label.upper()}:{direction}\n"
                            esp.write(cmd.encode())
                            
                            # Wait slightly for lights, then clear buffer to catch up
                            time.sleep(2.0) 
                            label_history.clear()
                            esp.reset_input_buffer()
                            print("--- LISTENING ---")

            else:
                esp.reset_input_buffer()

        except KeyboardInterrupt:
            print("\nStopped.")
            break
        except Exception as e:
            print(f"Error: {e}")
            esp.reset_input_buffer()

if __name__ == "__main__":
    main()