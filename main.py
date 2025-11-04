import cv2
import pyttsx3
import os
import time
import face_module
import voice_module

# --- Global State ---
known_faces = {"names": [], "encodings": []}
known_voices = {}
recently_greeted = {} # Dict to track {name: last_greeted_timestamp}
GREETING_COOLDOWN = 60 # Seconds before greeting the same person again

# --- Helper Functions ---

def setup():
    """Initial setup to create directories and load models."""
    global known_faces, known_voices
    print("System starting up...")
    
    print("Initializing directories...")
    face_module.setup_directories()
    voice_module.setup_directories()
    
    print("Loading models...")
    known_faces = face_module.load_known_faces()
    known_voices = voice_module.load_known_voices()
    
    print("\n--- System Ready ---")
    print(f"Known Faces: {list(set(known_faces['names']))}")
    print(f"Known Voices: {list(known_voices.keys())}")
    print("--------------------\n")

def initialize_tts():
    """Initializes the Text-to-Speech engine."""
    try:
        engine = pyttsx3.init()
        # Optional: Adjust rate, volume, or voice
        # voices = engine.getProperty('voices')
        # engine.setProperty('voice', voices[1].id) # Example: use female voice
        engine.setProperty('rate', 150)
        return engine
    except Exception as e:
        print(f"Error initializing TTS engine: {e}. Speaking will be disabled.")
        return None

tts_engine = initialize_tts()

def speak(text):
    """Speaks the given text if the TTS engine is available."""
    if tts_engine:
        try:
            print(f"[SPEAKING]: {text}")
            tts_engine.say(text)
            tts_engine.runAndWait()
        except Exception as e:
            print(f"Error during speech: {e}")
    else:
        print(f"[TTS DISABLED]: {text}")

def register_new_person(frame):
    """Guides the user through registering a new face and voice."""
    global known_faces, known_voices
    
    speak("I don't recognize you. What is your name?")
    name = input("I don't recognize you. What is your name? (Press Enter to skip) ").strip()
    
    if not name:
        print("Registration skipped.")
        return

    # 1. Capture Face
    print(f"Thank you, {name}. Please look at the camera.")
    speak(f"Thank you, {name}. Please look at the camera.")
    time.sleep(1) # Give user time to prepare
    
    # Save the current frame
    face_path = face_module.capture_new_face(name, frame)
    
    # Update the face encodings in memory and on disk
    if face_module.update_known_faces(name, face_path):
        print(f"Face for {name} registered.")
        speak(f"Face registered.")
        # Reload faces into memory
        known_faces = face_module.load_known_faces()
    else:
        print("Could not register face.")
        speak("I had a problem registering your face.")
        return # Stop registration if face fails

    # 2. Capture Voice
    print(f"Now, I will record your voice. Please speak for {voice_module.RECORD_SECONDS} seconds after I say 'start'.")
    speak(f"Now, I will record your voice. Please speak for {voice_module.RECORD_SECONDS} seconds after I say start.")
    time.sleep(2)
    speak("Start speaking.")
    
    audio_data = voice_module.record_audio()
    if audio_data:
        voice_path = voice_module.save_wav(name, audio_data)
        if voice_path:
            print("Voice sample saved. Re-processing all voice models...")
            # This will rescan all voice data and update the pickle file
            known_voices = voice_module.update_known_models(name, voice_path)
            print(f"Voice for {name} registered.")
            speak("Voice registered.")
        else:
            print("Failed to save voice sample.")
            speak("I had a problem saving your voice.")
    else:
        print("Failed to record audio.")
        speak("I had a problem recording your audio.")

    print(f"Welcome, {name}! I will remember you now.")
    speak(f"Welcome, {name}! I will remember you now.")
    recently_greeted[name] = time.time() # Add to greeted list to prevent immediate re-greeting

def process_frame(frame):
    """Main processing logic for each video frame."""
    
    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    # Convert from BGR (OpenCV) to RGB (face_recognition)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # --- Face Recognition ---
    face_name, face_box = face_module.recognize_face(rgb_small_frame, known_faces)
    
    display_name = "Unknown"
    is_unknown = True
    
    if face_name:
        display_name = face_name
        is_unknown = False
        
        # Check if we should greet this person
        current_time = time.time()
        last_greeted = recently_greeted.get(face_name, 0)
        
        if (current_time - last_greeted) > GREETING_COOLDOWN:
            recently_greeted[face_name] = current_time
            speak(f"Hello again, {face_name}!")
            
    # Draw face-box on the display frame
    if face_box:
        top, right, bottom, left = [v * 4 for v in face_box] # Scale up box
        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, display_name, (left + 6, bottom - 6), font, 1.0, (0, 0, 0), 1)
        
    return frame, is_unknown, (face_box is not None)

def main_loop():
    """Starts the main video loop for recognition."""
    
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("Error: Cannot open webcam.")
        speak("Error. Cannot open webcam.")
        return

    print("\nStarting video stream. Press 'q' to quit.")
    print("Press 'n' to register a new person when 'Unknown' is shown.")
    print("Press 'v' to attempt voice recognition.")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break
            
        processed_frame, is_unknown, face_detected = process_frame(frame)
        
        # Display instructions
        cv2.putText(processed_frame, "q: Quit | n: New Person | v: Voice Rec", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display the resulting image
        cv2.imshow('Facial and Voice Recognition', processed_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # --- Key Handlers ---
        
        # 'q' to quit
        if key == ord('q'):
            speak("Goodbye.")
            break
            
        # 'n' to register a new person
        elif key == ord('n'):
            if is_unknown and face_detected:
                # Pause video processing temporarily
                cv2.imshow('Facial and Voice Recognition', frame) # Show still image
                cv2.waitKey(100)
                register_new_person(frame) # Pass the full-res frame
            elif not face_detected:
                print("No face detected to register.")
                speak("I don't see a face to register.")
            else:
                print("This person is already known.")
                speak("I already know this person.")
                
        # 'v' to attempt voice recognition
        elif key == ord('v'):
            speak("Listening for voice.")
            audio_data = voice_module.record_audio()
            if audio_data:
                voice_name = voice_module.recognize_voice(audio_data, known_voices)
                if voice_name:
                    speak(f"I recognize your voice as {voice_name}.")
                else:
                    speak("I do not recognize that voice.")
            else:
                speak("Sorry, I could not record any audio.")

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    setup()
    main_loop()
