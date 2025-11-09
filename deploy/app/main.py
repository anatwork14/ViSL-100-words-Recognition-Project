import traceback
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
# Bạn phải chắc chắn rằng các hàm này tồn tại trong utils/preprocess.py
# VÀ hàm get_list_frame cũng phải tồn tại
from utils.preprocess import interpolate_keypoints, concate_array, get_list_frame
import tensorflow as tf
from dotenv import load_dotenv
import os
import tempfile
import json
import uvicorn
import cv2
import base64
import numpy as np
import mediapipe as mp
# Tải biến môi trường
load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH")
LABEL_MAP = os.getenv("LABEL_MAP")

# Kiểm tra xem các biến có được tải không
if not MODEL_PATH or not os.path.exists(MODEL_PATH):
    print(f"LỖI: Biến MODEL_PATH không được đặt hoặc tệp không tồn tại: {MODEL_PATH}")
    exit(1)
if not LABEL_MAP or not os.path.exists(LABEL_MAP):
    print(f"LỖI: Biến LABEL_MAP không được đặt hoặc tệp không tồn tại: {LABEL_MAP}")
    exit(1)

# Tải model và label map
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABEL_MAP, "r") as f:
    label_map = json.load(f)
label2text = {v: k for k, v in label_map.items()}

app = FastAPI(title="Sign Language Model API")

# --- Các model Pydantic ---

class SignResponse(BaseModel):
    label_int: int
    label_text: str
    confidence: float

# --- Endpoint gốc ---

@app.get("/")
def root():
    return {"message": "Sign Language API is running"}

mp_holistic = mp.solutions.holistic

# === BẮT ĐẦU SỬA LỖI ===
# Xóa hàm process_frame_to_keypoints CŨ và THAY THẾ bằng hàm này.
# Hàm này mô phỏng logic huấn luyện của bạn (Block 2) để tạo ra 177 features.

# Giả định 17 landmarks thân trên là các chỉ số 0-16
# (Nếu hằng số UPPER_BODY_CONNECTIONS của bạn khác, hãy cập nhật list này)
UPPER_BODY_INDICES = list(range(17)) # 17 landmarks

def process_frame_to_keypoints(frame: np.ndarray, holistic) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Xử lý một khung hình và trích xuất keypoints theo ĐÚNG định dạng
    mà script huấn luyện của bạn mong đợi: (left_hand, right_hand, pose)
    với tổng cộng 177 features.
    """
    try:
        # 1. Chuyển đổi màu và xử lý
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)
        
        # 2. Trích xuất Pose (Dáng) - 17 landmarks * 3 features (x,y,z) = 51 features
        pose_landmarks = []
        if results.pose_landmarks:
            all_landmarks = results.pose_landmarks.landmark
            for i in UPPER_BODY_INDICES: # Chỉ lấy 17 landmarks đầu tiên
                if i < len(all_landmarks) and all_landmarks[i].visibility > 0.5:
                    res = all_landmarks[i]
                    pose_landmarks.append([res.x, res.y, res.z])
                else:
                    pose_landmarks.append([0.0, 0.0, 0.0])
        else:
            pose_landmarks = [[0.0, 0.0, 0.0]] * 17 # 17 * 3 = 51

        # 3. Trích xuất Left Hand (Tay trái) - 21 landmarks * 3 features = 63 features
        if results.left_hand_landmarks:
            left_hand_landmarks = [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]
        else:
            left_hand_landmarks = [[0.0, 0.0, 0.0]] * 21 # 21 * 3 = 63

        # 4. Trích xuất Right Hand (Tay phải) - 21 landmarks * 3 features = 63 features
        if results.right_hand_landmarks:
            right_hand_landmarks = [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]
        else:
            right_hand_landmarks = [[0.0, 0.0, 0.0]] * 21 # 21 * 3 = 63
        
        # 5. Trả về theo ĐÚNG THỨ TỰ mà hàm `interpolate_keypoints` mong đợi:
        # (left_hand, right_hand, pose)
        return left_hand_landmarks, right_hand_landmarks, pose_landmarks
        
    except Exception as e:
        print(f"ERROR in process_frame_to_keypoints: {e}")
        traceback.print_exc()
        return None

# === KẾT THÚC SỬA LỖI ===


# Đặt độ dài chuỗi (sequence) mà model của bạn cần
SEQUENCE_LENGTH = 30

# --- HÀM ĐÃ SỬA ---
def decode_base64_to_frame(base64_string: str) -> np.ndarray | None:
    """Chuyển đổi chuỗi Base64 từ canvas.toDataURL thành một numpy array."""
    # ... (Hàm này đã đúng, giữ nguyên) ...
    if "," in base64_string:
        base64_string = base64_string.split(',')[1]
    if not base64_string:
        print("DEBUG: Nhận được chuỗi base64 rỗng, bỏ qua khung hình.")
        return None
    try:
        img_data = base64.b64decode(base64_string)
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            print("DEBUG: cv2.imdecode thất bại (dữ liệu hỏng?), bỏ qua khung hình.")
            return None
        return frame
    except Exception as e:
        print(f"DEBUG: Lỗi khi giải mã base64/cv2: {e}, bỏ qua khung hình.")
        return None

# -----------------------------------------------------------------
# --- ENDPOINT WEBSOCKET ĐÃ SỬA ---
# -----------------------------------------------------------------

@app.websocket("/ws/predict-stream/")
async def websocket_predict(websocket: WebSocket):
    await websocket.accept()
    print("=" * 80)
    print("INFO: WebSocket connection OPENED")
    print("=" * 80)

    holistic = mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    keypoints_buffer = []

    try:
        while True:
            # 1. Receive frame
            print("DEBUG: Waiting to receive frame...")
            try:
                base64_frame = await websocket.receive_text()
                print(f"DEBUG: Received frame (length: {len(base64_frame)} chars)")
            except Exception as e:
                print(f"ERROR: Failed to receive frame: {e}")
                break

            # 2. Decode frame
            print("DEBUG: Decoding frame...")
            frame = decode_base64_to_frame(base64_frame)

            if frame is None:
                print("DEBUG: Invalid frame (None), skipping this iteration.")
                await websocket.send_json({
                    "status": "waiting",
                    "message": "Invalid frame received"
                })
                continue

            print(f"DEBUG: Frame decoded successfully, shape: {frame.shape}")

            # 3. Process keypoints (SỬ DỤNG HÀM MỚI ĐÃ SỬA)
            print("DEBUG: Processing keypoints...")
            # keypoints_tuple bây giờ sẽ là (left_hand, right_hand, pose)
            keypoints_tuple = process_frame_to_keypoints(frame, holistic) 
            
            if keypoints_tuple is None:
                print("DEBUG: No keypoints detected, skipping frame.")
                await websocket.send_json({
                    "status": "waiting",
                    "message": "No keypoints detected"
                })
                continue

            # keypoints_tuple[0] = left_hand (63)
            # keypoints_tuple[1] = right_hand (63)
            # keypoints_tuple[2] = pose (51)
            print(f"DEBUG: Keypoints processed. Buffer size: {len(keypoints_buffer) + 1}/{SEQUENCE_LENGTH}")
            keypoints_buffer.append(keypoints_tuple) # Thêm tuple (left, right, pose)

            # Send progress update
            await websocket.send_json({
                "status": "collecting",
                "frames_collected": len(keypoints_buffer),
                "frames_needed": SEQUENCE_LENGTH
            })

            # 4. When buffer is full, run prediction
            if len(keypoints_buffer) == SEQUENCE_LENGTH:
                print("=" * 80)
                print(f"DEBUG: Sequence complete! Running prediction...")
                print("=" * 80)

                try:
                    # --- BẮT ĐẦU SỬA LỖI ---
                    
                    # 1. Gọi hàm nội suy (interpolation)
                    interpolated_frames = interpolate_keypoints(keypoints_buffer)

                    # 2. KIỂM TRA XEM NÓ CÓ TRẢ VỀ NONE KHÔNG
                    if interpolated_frames is None:
                        print("ERROR: interpolate_keypoints() returned None. Skipping prediction.")
                        print("       (Lý do: không phát hiện thấy tay trong bất kỳ khung hình nào, hoặc K-Means lỗi)")
                        
                        # Gửi lỗi về frontend
                        await websocket.send_json({
                            "status": "error",
                            "message": "Không thể xử lý video (Không phát hiện thấy tay?)."
                        })
                        keypoints_buffer = [] # Xóa buffer và thử lại
                        continue # Bỏ qua phần còn lại của vòng lặp

                    # 3. Nếu an toàn, tiếp tục xử lý
                    # Giờ đây interpolated_frames chắc chắn là một list
                    processed_frames = [concate_array(f[0], f[1], f[2])
                                        for f in interpolated_frames] 
                    
                    # --- KẾT THÚC SỬA LỖI ---

                    X_input = np.array(processed_frames, dtype=np.float32)
                    
                    # X_input.shape bây giờ sẽ là (30, 177)
                    print(f"DEBUG: Input shape (Corrected): {X_input.shape}")

                    input_tensor = np.expand_dims(X_input, axis=0)
                    print(f"DEBUG: Tensor shape: {input_tensor.shape}") # Sẽ là (1, 30, 177)
                    
                    preds = model.predict(input_tensor)
                    print(f"DEBUG: Predictions shape: {preds.shape}")
                    
                    label_int = int(np.argmax(preds))
                    confidence = float(np.max(preds))
                    label_text = label2text.get(label_int, "Unknown")

                    print(f"DEBUG: Prediction - Label: {label_text}, Confidence: {confidence:.4f}")

                    # 5. Send result to frontend
                    await websocket.send_json({
                        "status": "predicted",
                        "label_text": label_text,
                        "confidence": confidence
                    })

                    print("DEBUG: Prediction sent. Clearing buffer.")
                    keypoints_buffer = []
                    
                except Exception as pred_error:
                    print("!" * 80)
                    print(f"ERROR during prediction: {pred_error}")
                    traceback.print_exc()
                    print("!" * 80)
                    await websocket.send_json({
                        "status": "error",
                        "message": f"Prediction error: {str(pred_error)}" 
                    })
                    keypoints_buffer = [] # Xóa buffer ngay cả khi lỗi

    except WebSocketDisconnect:
        print("=" * 80)
        print("INFO: Client disconnected WebSocket.")
        print("=" * 80)
    except Exception as e:
        print("!" * 80)
        print(f"CRITICAL ERROR in WebSocket: {e}")
        traceback.print_exc()
        print("!" * 80)
        try:
            await websocket.close(code=1011, reason="Server error")
        except:
            pass
    finally:
        holistic.close()
        print("=" * 80)
        print("INFO: WebSocket connection CLOSED")
        print("=" * 80)

# --- Chạy máy chủ ---
 
if __name__ == "__main__":
    # Chạy trên port 8001 như trong log của bạn
    uvicorn.run(app, host="0.0.0.0", port=8001)