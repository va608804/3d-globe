import os
import time 
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles

CURRENT_RESULT = None 


def open_cam():
    # Initialize webcam
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam.release()
        raise SystemExit("Could not open camera")

    # Set resolution
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cam


def read_cam(cam):
    # Capture frame by frame
    ok, frame = cam.read()
    if not ok:
        raise SystemExit("Camera opened but did not return a frame")
    
    # Mirror display
    frame = cv2.flip(frame, 1)
    return frame 


def open_model():
    # Load mediapipe
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    Drawing = mp.tasks.vision.drawing_utils

    # Pull model from file directory
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

    with open(MODEL_PATH, "rb") as f:
        model_data = f.read()

    options = HandLandmarkerOptions(
        base_options = BaseOptions(model_asset_buffer = model_data),
        running_mode = VisionRunningMode.LIVE_STREAM,
        num_hands = 2,
        result_callback = on_result
    )

    landmarker = HandLandmarker.create_from_options(options)
    return landmarker


def track_hands(landmarker, frame, timestamp_ms):
    # Run detection
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    landmarker.detect_async(mp_image, timestamp_ms)

    # Draw landmarks
    draw_hands(frame, CURRENT_RESULT)
    return frame
  

def draw_hands(frame, result):
    if result is None:
        return
    for hand in result.hand_landmarks:
        drawing_utils.draw_landmarks(
            frame,
            hand,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            drawing_styles.get_default_hand_landmarks_style(),
            drawing_styles.get_default_hand_connections_style()
        )


def on_result(result, output_image: mp.Image, timestamp_ms: int):
    print(f"Detected {len(result.hand_landmarks)} hand(s) at {timestamp_ms} ms")
    global CURRENT_RESULT
    CURRENT_RESULT = result

