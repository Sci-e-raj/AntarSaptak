from rmn import RMN
import streamlit as st
import numpy as np
import cv2
from PIL import Image
from collections import Counter
import random
import os
import threading




model = RMN()


emotion_folders = {
    "angry": r"songs\angry",
    "happy": r"songs\happy",
    "surprise": r"songs\surprise",
    "sad": r"songs\sad",
    "calm": r"songs\calm",
}


emotion_css_files = {
        "happy": "happy.css",
        "sad": "sad.css",
        "calm":"calm.css",
        "angry":"angry.css",
        "surprise":"surprise.css"

}





def process_image(image):
    image = np.array(image)
    emotion = model.detect_emotion_for_single_frame(image)
    return emotion

def capture_face():
    capture_duration = 1  # Capture images for 5 seconds
    cap = cv2.VideoCapture(0)  # Open the camera (0 for default camera)

    images = []
    start_time = cv2.getTickCount()

    while True:
        ret, frame = cap.read()  # Read a frame from the camera
        if not ret:
            break

        # Convert the frame to RGB format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(rgb_frame))
        #st.image(rgb_frame, channels="RGB", use_column_width=True, caption="Camera Capture")
        # Check if capture duration is reached
        elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        if elapsed_time >= capture_duration:
            break

    cap.release()  # Release the camera
    
    emotions = []
    for image in images:
        emotions.append(process_image(image))
    emotion_counts = Counter(emotions)
    most_common_emotion = emotion_counts.most_common(1)[0][0]
    
    return most_common_emotion



def get_songs(emotion):
    folder = emotion_folders.get(emotion)
    if not folder or not os.path.exists(folder):
        return []
    return [f for f in os.listdir(folder) if f.endswith(('.mp3', '.wav', '.ogg'))]

def main():
    st.set_page_config(page_title="EmoTune - AI Mood Player", page_icon="🎵", layout="centered")
    
    # Custom CSS for a premium look
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .main {
            background: #0f0c29;
            background: -webkit-linear-gradient(to right, #24243e, #302b63, #0f0c29);
            background: linear-gradient(to right, #24243e, #302b63, #0f0c29);
            color: white;
        }
        
        .stButton>button {
            width: 100%;
            border-radius: 20px;
            height: 3em;
            background-color: #6c5ce7;
            color: white;
            font-weight: bold;
            border: none;
            transition: 0.3s;
        }
        
        .stButton>button:hover {
            background-color: #a29bfe;
            transform: scale(1.02);
        }
        
        .emotion-card {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            padding: 20px;
            border-radius: 15px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            text-align: center;
            margin-bottom: 20px;
        }
        
        .song-item {
            background: rgba(255, 255, 255, 0.05);
            padding: 10px 20px;
            border-radius: 10px;
            margin: 5px 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        </style>
    """, unsafe_allow_html=True)

    st.title("🎵 EmoTune")
    st.write("### Tune your music to your mood using AI.")
    
    # Sidebar for Library Management
    with st.sidebar:
        st.header("🗂️ Music Library")
        for emo, path in emotion_folders.items():
            count = len(get_songs(emo))
            st.write(f"**{emo.capitalize()}:** {count} songs")
        
        st.divider()
        st.info("To add more songs, place your .mp3 files in the `songs/` folder inside the project directory under the corresponding emotion folder.")

    if "curr_emo" not in st.session_state:
        st.session_state.curr_emo = None

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("✨ Scan My Mood"):
            with st.spinner("Analyzing facial expressions..."):
                st.session_state.curr_emo = capture_face()

    if st.session_state.curr_emo:
        emo = st.session_state.curr_emo
        st.markdown(f"""
            <div class="emotion-card">
                <h2>Current Mood: {emo.capitalize()}</h2>
                <p>We've curated a playlist just for you.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Load mood specific CSS if exists
        if emo in emotion_css_files:
            css_file = emotion_css_files[emo]
            if os.path.exists(css_file):
                with open(css_file) as f:
                    st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

        songs = get_songs(emo)
        if songs:
            st.write("#### 🎧 Your Playlist")
            selected_song = st.selectbox("Pick a song to play:", songs)
            
            song_path = os.path.join(emotion_folders[emo], selected_song)
            st.audio(song_path, format="audio/mp3")
            
            st.write("---")
            st.write("Available songs in this mood:")
            for s in songs:
                st.markdown(f'<div class="song-item"><span>🎵 {s}</span></div>', unsafe_allow_html=True)
        else:
            st.warning(f"No songs found in the `{emo}` folder! Add some MP3s to see them here.")

if __name__ == "__main__":
    main()



