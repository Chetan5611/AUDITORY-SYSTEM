import serial
import time
import numpy as np
import os
import soundfile as sf

# --- Configuration ---
# --- Serial Port Configuration ---
# IMPORTANT: Change this to your ESP32's serial port.
SERIAL_PORT = 'COM8' # Make sure this matches your ESP32 port
BAUD_RATE = 115200

# --- Audio Settings (MUST match your ESP32 firmware) ---
SAMPLERATE = 16000
BUFFER_SIZE_SAMPLES = 1024
BUFFER_SIZE_BYTES = BUFFER_SIZE_SAMPLES * 2 # 2 bytes per 16-bit sample

# --- DURATION SETTING (UPDATED) ---
CLIP_DURATION_SECONDS = 3.0 # <--- CHANGED TO 3 SECONDS
# Calculate how many chunks to read for a 3-second clip
CLIPS_TO_READ = int((SAMPLERATE * CLIP_DURATION_SECONDS) // BUFFER_SIZE_SAMPLES)

# --- Sound Categories ---
# This list MUST exactly match the folders in your 'final_dataset'
CATEGORIES = ["ambulance", "background", "firetruck", "police", "car_horn"] 

# Data path
DATA_DIR = "final_dataset"

def record_clips(esp32, save_dir, label):
    """Records 3-second audio clips from the ESP32 stream and saves them."""
    os.makedirs(save_dir, exist_ok=True)
    
    existing_files = [f for f in os.listdir(save_dir) if f.endswith('.wav')]
    num_clips = len(existing_files)
    
    print(f"\n--- Recording for category: '{label}' ---")
    print(f"Saving new files to: {save_dir}")
    print(f"You currently have {num_clips} clips in this folder.")
    print("Press Ctrl+C to stop recording for this category.")
    
    try:
        while True:
            input("Press Enter to start recording the next clip...")
            
            # Flush any old data from the serial buffer
            esp32.reset_input_buffer()
            
            audio_data_left = []
            audio_data_right = []
            
            print(f"Recording ({CLIP_DURATION_SECONDS}s)...")
            
            for _ in range(CLIPS_TO_READ):
                # Read left channel data
                raw_audio_left = esp32.read(BUFFER_SIZE_BYTES)
                # Read right channel data
                raw_audio_right = esp32.read(BUFFER_SIZE_BYTES)
                
                if len(raw_audio_left) == BUFFER_SIZE_BYTES and len(raw_audio_right) == BUFFER_SIZE_BYTES:
                    audio_left = np.frombuffer(raw_audio_left, dtype=np.int16)
                    audio_right = np.frombuffer(raw_audio_right, dtype=np.int16)
                    audio_data_left.append(audio_left)
                    audio_data_right.append(audio_right)
            
            # Combine all the chunks into a single audio clip
            # We'll just save the LEFT channel for simplicity in our model
            if len(audio_data_left) > 0:
                full_audio_clip = np.concatenate(audio_data_left).astype(np.float32) / 32767.0
                
                num_clips += 1
                filename = f"i2s_recorded_{label}_{num_clips}.wav"
                filepath = os.path.join(save_dir, filename)
                sf.write(filepath, full_audio_clip, SAMPLERATE)
                print(f"Successfully saved clip to: {filepath}")
            else:
                print("Error: No data received from ESP32. Check connection.")

    except KeyboardInterrupt:
        print(f"\nStopped recording. You now have {num_clips} clips for '{label}'.")
    except Exception as e:
        print(f"An error occurred: {e}")

def main():
    # --- Connect to the ESP32 ---
    try:
        esp32 = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
        time.sleep(2) # Wait for the serial connection to initialize
        print(f"Successfully connected to ESP32 on {SERIAL_PORT}")
    except serial.SerialException as e:
        print(f"FATAL ERROR: Could not open serial port {SERIAL_PORT}.")
        print(f"Error: {e}")
        return

    while True:
        print("\n--- Manual I2S Data Insertion Menu ---")
        for i, category in enumerate(CATEGORIES):
            print(f"{i+1}: Record for '{category}'")
        print("0: Exit")
        
        choice = input("Choose a category to record for (or 0 to exit): ")
        if choice.isdigit():
            choice = int(choice)
            if 0 < choice <= len(CATEGORIES):
                category_to_record = CATEGORIES[choice - 1]
                category_dir = os.path.join(DATA_DIR, category_to_record)
                record_clips(esp32, category_dir, category_to_record)
            elif choice == 0:
                break
            else:
                print("Invalid choice.")
        else:
            print("Invalid input.")
            
    esp32.close()
    print("Serial connection closed.")

if __name__ == "__main__":
    main()