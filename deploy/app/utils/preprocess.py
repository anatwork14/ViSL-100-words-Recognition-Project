import mediapipe as mp
import numpy as np
import cv2
from utils.constants import N_HAND_LANDMARKS, UPPER_BODY_CONNECTIONS, N_POSE_LANDMARKS, K
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

mp_holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

def mediapipe_detection(image, model):
    """Convert color space and run Mediapipe model."""
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def extract_keypoints(results, visibility_thres=0.5):
    """Extract all keypoints from one video frame."""
    
    # Upper pose
    pose_landmarks = []
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        for idx, i in enumerate(UPPER_BODY_CONNECTIONS):
            if i < len(landmarks):
                res = landmarks[i]
                if res.visibility < visibility_thres:         
                    pose_landmarks.append([0.0, 0.0, 0.0])
                else:
                    pose_landmarks.append([res.x, res.y, res.z])
    else:
        pose_landmarks = [[0.0, 0.0, 0.0]] * N_POSE_LANDMARKS
    
    # Left hand
    if results.left_hand_landmarks:
        left_hand_landmarks = [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]
    else:
        left_hand_landmarks = [[0.0, 0.0, 0.0]] * N_HAND_LANDMARKS

    # Right hand
    if results.right_hand_landmarks:
        right_hand_landmarks = [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]
    else:
        right_hand_landmarks = [[0.0, 0.0, 0.0]] * N_HAND_LANDMARKS
    
    return pose_landmarks, left_hand_landmarks, right_hand_landmarks

def get_list_frame(source_path):
    """Extract keypoints sequences from one video."""
    
    frames_keypoints = []
    cap = cv2.VideoCapture(source_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // 100)
    
    while cap.isOpened():
        # read video frame
        success, image = cap.read()

        # skip empty frames
        if not success:
            break
        
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step != 0:
            continue
        
        try:
            # MediaPipe Holistic processing
            _, results = mediapipe_detection(image, mp_holistic)
            pose_landmarks, left_hand_landmarks, right_hand_landmarks = extract_keypoints(results)
            frames_keypoints.append([left_hand_landmarks, right_hand_landmarks, pose_landmarks])
        except Exception as e:
            continue
        
    cap.release()
    return frames_keypoints

def concate_array(left_hand_landmarks, right_hand_landmarks, pose_landmarks):
    """ """
    a1 = np.array(left_hand_landmarks).reshape(-1)
    a2 = np.array(right_hand_landmarks).reshape(-1)
    a3 = np.array(pose_landmarks).reshape(-1)
    result = np.concatenate((a1, a2, a3), axis=None)
    return result

def check_zeros(list_landmarks):
    data = np.array(list_landmarks)
    if np.all(data == 0):
        return True
    return False

def interpolate_keypoints(keypoints_sequence, target_len = K):
    try:
        list_fr = keypoints_sequence.copy()
        X = []
        list_idx = []
        for i in range(len(list_fr)):
            if check_zeros(list_fr[i][0]) and check_zeros(list_fr[i][1]):
                continue
            X.append(concate_array(list_fr[i][0], list_fr[i][1], list_fr[i][2]))
            list_idx.append(i)
        if len(X) == 0:
            return
        
        # filtering frame
        X_new = np.array(X)
        kmeans = KMeans(n_clusters=target_len)
        kmeans.fit(X_new)
        cluster_centers = kmeans.cluster_centers_
        distances = cdist(X_new, cluster_centers, 'euclidean')
        nearest_indices = np.argmin(distances, axis=0)
        index = np.sort(nearest_indices)
        
        data = []
        for i in index:
            data.append(list_fr[list_idx[i]])
        data_save = np.asarray(data, dtype="object")
        return data_save
    except Exception as e:
        return None