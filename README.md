# AntarSaptak

An AI-powered emotion-based music player built with Flutter (Frontend) and FastAPI (Backend). It uses facial expression detection to play music that matches your mood!

## How it works
1. The **Flutter app** scans your face and sends the image to the backend.
2. The **Python FastAPI backend** processes the image using the RMN model to detect emotions (Happy, Sad, Angry, Calm, Surprised).
3. The backend serves a curated list of songs from the local directory that match your current vibe, and streams them directly to your phone.

## How to run the project

### 1. Start the API Server
Ensure you have the required dependencies:
```bash
pip install fastapi uvicorn python-multipart opencv-python numpy Pillow torch
```
Run the server:
```bash
python api.py
```

### 2. Run the Mobile App
Ensure you have Flutter installed and your device connected.
Navigate to the `emotune_app` directory:
```bash
cd emotune_app
flutter run
```

Enjoy your personalized music experience!
