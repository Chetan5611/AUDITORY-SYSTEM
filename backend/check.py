import serial
import time
import numpy as np
import librosa
import joblib
from collections import deque

# --- CONFIGURATION ---
SERIAL_PORT = 'COM8' 
BAUD_RATE = 115200

# Audio
ESP_SR = 16000
BUFFER_SAMPLES = 256 
BUFFER_BYTES = BUFFER_SAMPLES * 2 * 2 

# Model
MODEL_SR = 44100
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car"] 
REVERSE_MAP = {i: c for i, c in enumerate(CATEGORIES)}
MODEL_FILE = "final_model.joblib"

# --- 🎛 THE TUNING KNOBS (EDIT THIS!) ---
# If Right is ignoring you, INCREASE this number (Try 3.0, 5.0, even 10.0)
RIGHT_GAIN = 2.0  

# Difference required to declare a direction (Lower = More Sensitive)
VOL_THRESHOLD = 20.0 

def extract_features(audio_mono):
    try:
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
        print("Model file not found!")
        return

    print("Connecting to Hardware...")
    try:
        esp = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        esp.reset_input_buffer()
    except:
        print("Hardware connection failed.")
        return

    print(f"\n--- STEREO ACTIVE (Right Boost: {RIGHT_GAIN}x) ---")
    
    history = deque(maxlen=3)
    
    while True:
        raw_data = esp.read(BUFFER_BYTES)
        
        if len(raw_data) == BUFFER_BYTES:
            # 1. Parse Data
            audio_int16 = np.frombuffer(raw_data, dtype=np.int16)
            
            # Split Channels
            audio_l = audio_int16[0::2].astype(np.float32) / 32768.0
            audio_r = audio_int16[1::2].astype(np.float32) / 32768.0
            
            # 2. APPLY THE "HEARING AID" (Gain Boost)
            audio_r = audio_r * RIGHT_GAIN  
            
            # 3. Check Volumes
            vol_l = np.mean(np.abs(audio_l)) * 1000
            vol_r = np.mean(np.abs(audio_r)) * 1000
            
            # 4. AI Prediction
            audio_mono = (audio_l + audio_r) / 2
            feats = extract_features(audio_mono)
            
            if feats is not None:
                probs = model.predict_proba(feats.reshape(1, -1))[0]
                max_prob = np.max(probs)
                pred_idx = np.argmax(probs)
                label = REVERSE_MAP.get(pred_idx, "Unknown")
                
                # --- LIVE DEBUGGER ---
                # Watch this line to tune your Gain
                direction_hint = "CENTER"
                if vol_l > vol_r + VOL_THRESHOLD: direction_hint = "<< LEFT"
                elif vol_r > vol_l + VOL_THRESHOLD: direction_hint = "RIGHT >>"
                
                print(f"\rL: {vol_l:.0f} | R: {vol_r:.0f} | {direction_hint}      ", end="", flush=True)

                if max_prob > 0.60: 
                    history.append(label)
                else:
                    history.append("background")

                # 5. Action Trigger
                if len(history) == 3 and len(set(history)) == 1:
                    final_label = history[0]
                    
                    if final_label != "background" and final_label != "car":
                        
                        # --- DIRECTION LOGIC ---
                        direction = "CENTER"
                        if vol_l > vol_r + VOL_THRESHOLD:
                            direction = "LEFT"
                        elif vol_r > vol_l + VOL_THRESHOLD:
                            direction = "RIGHT"
                        
                        if direction != "CENTER":
                            print(f"\n\n!!! {final_label.upper()} detected on {direction} !!!")
                            
                            cmd = f"{final_label.upper()}:{direction}\n"
                            esp.write(cmd.encode())
                            time.sleep(2.5) 
                            
                            history.clear()
                            esp.reset_input_buffer()
                            print("--- LISTENING ---")
        else:
            esp.reset_input_buffer()

if __name__ == "__main__":
    main()