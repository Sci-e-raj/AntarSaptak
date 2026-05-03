from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from rmn import RMN
import numpy as np
import cv2
from PIL import Image
import io
import os

app = FastAPI(title="EmoTune API")

# Allow connections from any device (phone, browser, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the songs folder as static files so the phone can stream music
# e.g. http://YOUR_IP:8000/songs/happy/1.mp3
app.mount("/songs", StaticFiles(directory="songs"), name="songs")

# Initialize the AI model
model = RMN()

# Mapping folders for reference
emotion_folders = {
    "angry": "songs/angry",
    "happy": "songs/happy",
    "surprise": "songs/surprise",
    "sad": "songs/sad",
    "calm": "songs/calm",
}

@app.get("/")
def home():
    return {"message": "EmoTune API is running!", "endpoints": ["/detect-emotion", "/list-songs/{emotion}", "/songs/{emotion}/{filename}"]}

@app.post("/detect-emotion")
async def detect_emotion(file: UploadFile = File(...)):
    # Read the uploaded image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Convert BGR to RGB
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 1. Detect emotion
    results = model.detect_emotion_for_single_frame(rgb_img)
    
    # 2. Print debug info
    if results:
        print("\n" + "="*30)
        print("  AI CONFIDENCE SCORES")
        print("="*30)
        # The model might detect multiple faces, we just take the first one
        first_face = results[0]
        emotion = first_face['emo_label']
        
        # We can also look at the proba_list if we wanted all 7 emotions,
        # but the top few are usually enough:
        for res in results:
            print(f"[{res['emo_label'].upper()}] - Confidence: {res['emo_proba']:.2%}")
        print("="*30 + "\n")
    else:
        emotion = 'calm'
    
    return {
        "emotion": emotion,
        "status": "success"
    }

@app.get("/list-songs/{emotion}")
def list_songs(emotion: str):
    folder = emotion_folders.get(emotion.lower())
    if not folder or not os.path.exists(folder):
        return {"error": "Emotion folder not found", "songs": []}
    
    songs = [f for f in os.listdir(folder) if f.endswith(('.mp3', '.wav', '.ogg'))]
    return {"emotion": emotion, "songs": songs}

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("  EmoTune API Server")
    print("  Open http://localhost:8000 to verify")
    print("  Your phone must be on the same Wi-Fi!")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
