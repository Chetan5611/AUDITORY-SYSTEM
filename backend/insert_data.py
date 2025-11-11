import sounddevice as sd
import numpy as np
import os
import soundfile as sf

# --- Configuration ---
# --- Sound Categories ---
# This list MUST exactly match the folders in your 'final_dataset' where you want to add data.
CATEGORIES = ["ambulance", "background", "firetruck", "police"] 

# Audio settings
SAMPLERATE = 44100
CHANNELS = 1
CLIP_DURATION_SECONDS = 2 # Duration of each recording

# Data path
DATA_DIR = "final_dataset"

# --- Data Recording Function ---
def record_clips(save_dir, label):
    """Records 2-second audio clips and saves them into the specified directory."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Check existing files to number new ones correctly and avoid overwriting
    existing_files = [f for f in os.listdir(save_dir) if f.endswith('.wav')]
    num_clips = len(existing_files)
    
    print(f"\n--- Recording for category: '{label}' ---")
    print(f"Saving new files to: {save_dir}")
    print(f"You currently have {num_clips} clips in this folder.")
    print(f"Each new recording will be {CLIP_DURATION_SECONDS} seconds long.")
    print("Press Ctrl+C to stop recording for this category.")
    
    try:
        while True:
            input("Press Enter to start recording the next clip...")
            # Get the sound ready to play from your phone
            
            recording = sd.rec(int(CLIP_DURATION_SECONDS * SAMPLERATE), samplerate=SAMPLERATE, channels=CHANNELS)
            print("Recording...")
            sd.wait() # Wait for the recording to finish
            
            num_clips += 1
            # Create a unique filename
            filename = f"user_recorded_{label}_{num_clips}.wav"
            filepath = os.path.join(save_dir, filename)
            
            sf.write(filepath, recording, SAMPLERATE)
            print(f"Successfully saved clip to: {filepath}")

    except KeyboardInterrupt:
        print(f"\nStopped recording. You now have {num_clips} clips for '{label}'.")

# --- Main Program Logic ---
if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"Error: The '{DATA_DIR}' folder was not found in this directory.")
        print("Please make sure you are running this script from your 'backend' folder.")
    else:
        while True:
            print("\n--- Manual Data Insertion Menu ---")
            for i, category in enumerate(CATEGORIES):
                print(f"{i+1}: Record for '{category}'")
            print("0: Exit")
            
            choice = input("Choose a category to record for (or 0 to exit): ")
            if choice.isdigit():
                choice = int(choice)
                if 0 < choice <= len(CATEGORIES):
                    category_to_record = CATEGORIES[choice - 1]
                    category_dir = os.path.join(DATA_DIR, category_to_record)
                    record_clips(category_dir, category_to_record)
                elif choice == 0:
                    break
                else:
                    print("Invalid choice. Please try again.")
            else:
                print("Invalid input. Please enter a number.")
# ```

# ### **Step 2: How to Use the Script**

# This script is designed to be very simple to use.

# 1.  **Connect Your Mic:** Make sure your USB microphone is plugged into your laptop and set as the default input device.
# 2.  **Run the Script:** Open your terminal in your `backend` folder and run the command:
#     ```bash
#     python insert_data.py
#     ```
# 3.  **Choose a Category:** The script will show you a menu. To record an ambulance sound, type `1` and press Enter.
#     ```
#     --- Manual Data Insertion Menu ---
#     1: Record for 'ambulance'
#     2: Record for 'background'
#     3: Record for 'firetruck'
#     4: Record for 'police'
#     0: Exit
#     Choose a category to record for (or 0 to exit): 1
    
