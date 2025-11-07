from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from utils.preprocess import get_list_frame, interpolate_keypoints, concate_array
import tensorflow as tf
from dotenv import load_dotenv
import os, tempfile, json, uvicorn
import numpy as np

load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH")
LABEL_MAP = os.getenv("LABEL_MAP")
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABEL_MAP, "r") as f:
    label_map = json.load(f)
label2text = {v: k for k, v in label_map.items()}

app = FastAPI(title="Sign Language Model API")

class SignResponse(BaseModel):
    label_int: int
    label_text: str
    confidence: float

@app.get("/")
def root():
    return {"message": "Sign Language API is running"}

@app.post("/video-predict/", response_model=SignResponse)
async def predict_sign_from_video(video: UploadFile = File(...)):
    if not video.filename.endswith((".mp4", ".mov", ".avi")):
        raise HTTPException(status_code=400, detail="File must be a video format")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await video.read())
        tmp_path = tmp.name
        
    keypoints_sequence = get_list_frame(tmp_path)
    processed_frames = [concate_array(f[0], f[1], f[2]) for f in interpolate_keypoints(keypoints_sequence)]
    X_input = np.array(processed_frames, dtype=np.float32)
    
    input_tensor = np.expand_dims(X_input, axis=0)
    preds = model.predict(input_tensor)
    label_int = int(np.argmax(preds))
    confidence = float(np.max(preds))
    label_text = label2text.get(label_int, "Unknown")
    
    os.remove(tmp_path)
    
    return SignResponse(label_int=label_int, label_text=label_text, confidence=confidence)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
    
