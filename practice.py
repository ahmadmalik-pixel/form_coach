import cv2
import numpy as np
import mediapipe as mp


capture = cv2.VideoCapture("C:/Users/Nebula PC/Downloads/IMG_1084.mov")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="C:\\Users\\Nebula PC\\form_checker\\pose_landmarker_lite.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
)

def get_and_print_landmark_coordinates(result, width, height,limb_index):
    scaled_x = int(result.pose_landmarks[0][limb_index].x * width)
    scaled_y = int(result.pose_landmarks[0][limb_index].y * height)
    return scaled_x, scaled_y

if (capture.isOpened() == False):
    print("Error opening video stream or file")
else:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = round((capture.get(cv2.CAP_PROP_FPS)),2)

    cv2.namedWindow('Mirrored Frame', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Mirrored Frame', width//2, height//2)
    timestamp_ms = 0

    with PoseLandmarker.create_from_options(options) as landmarker:
        while(capture.isOpened()):
            timestamp_ms += int(1000 / fps)
            we_good, frame = capture.read()

            if not we_good:
                break
            
            mirrored_frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_landmarks:

                scaled_x, scaled_y = get_and_print_landmark_coordinates(result, width, height, 0)  
                cv2.circle(mirrored_frame, (scaled_x, scaled_y), 5, (0, 255, 0), -1)

            else:
                print("Failed to find person.")

            cv2.imshow('Mirrored Frame', mirrored_frame)
            
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break



capture.release()
cv2.destroyAllWindows()
print(fps)



