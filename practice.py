import cv2
import math
import numpy as np
import mediapipe as mp
import collections

capture = cv2.VideoCapture("C:\\Users\\Nebula PC\\Downloads\\IMG_1087 (1).mov")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="C:\\Users\\Nebula PC\\form_checker\\pose_landmarker_lite.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
)

bones = [(12,11),(24,23),(12,24),(11,23),(24,26),(23,25),(26,28),(25,27),(12,14),(11,13),(14,16),(13,15)]

def get_and_print_landmark_coordinates(result, width, height,limb_index):
    scaled_x = int(result.pose_landmarks[0][limb_index].x * width)
    scaled_y = int(result.pose_landmarks[0][limb_index].y * height)
    return scaled_x, scaled_y


def limb_length(v):
    return math.sqrt(v[0] ** 2 + v[1] ** 2)    

def calculate_angle(vector1, vector2):
    a = (vector1[0] * vector2[0] + vector1[1] * vector2[1])/(limb_length(vector1) * limb_length(vector2))
    if vector1 and vector2:
        return (math.degrees(math.acos(np.clip(a, -1, 1))))

knee_stores = collections.deque(maxlen=3)
rep = 0

chosen_leg = None
moving_down = False

up_threshold = 165
down_threshold = 60
shallow_threshold = 100

lowest_knee_angle = shallow_threshold  # Initialize to shallow threshold
feedback = ""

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

            h_r_k_vector = None
            h_l_k_vector = None 
            r_l_vector = None
            l_l_vector = None  

            mirrored_frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_landmarks:
                for pair in bones:

                    if result.pose_landmarks[0][pair[0]].visibility < 0.5 or result.pose_landmarks[0][pair[1]].visibility < 0.5:
                        continue

                    scaled_x1, scaled_y1 = get_and_print_landmark_coordinates(result, width, height, pair[0])
                    scaled_x2, scaled_y2 = get_and_print_landmark_coordinates(result, width, height, pair[1])

                    cv2.line(mirrored_frame, (scaled_x1, scaled_y1), (scaled_x2, scaled_y2), (0, 255, 0), 2)
                    cv2.circle(mirrored_frame, (scaled_x1, scaled_y1), 7, (0, 255, 0), -1)
                    cv2.circle(mirrored_frame, (scaled_x2, scaled_y2), 7, (0, 255, 0), -1)

                    if pair == (24,26):
                        h_r_k_vector = (scaled_x1 - scaled_x2, scaled_y1 - scaled_y2)
                    elif pair == (23,25):
                        h_l_k_vector = (scaled_x1 - scaled_x2, scaled_y1 - scaled_y2)
                    elif pair == (26,28):
                        r_l_vector = (scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)
                    elif pair == (25,27):
                        l_l_vector = (scaled_x2 - scaled_x1, scaled_y2 - scaled_y1)   


                if chosen_leg is None:
                    pose = result.pose_landmarks[0]
                    left_score = min(pose[23].visibility, pose[25].visibility, pose[27].visibility)
                    right_score = min(pose[24].visibility, pose[26].visibility, pose[28].visibility)
                    chosen_leg = "left" if left_score > right_score else "right"
                    print(f"Chosen leg: {chosen_leg}")


            else:
                print("Failed to find person.")
                

            if chosen_leg == "right" and h_r_k_vector and r_l_vector:
                right_knee_angle = calculate_angle(h_r_k_vector, r_l_vector)
                knee_stores.append(right_knee_angle)
                print(f"Right Knee Angle: {right_knee_angle:.2f} degrees")
            if chosen_leg == "left" and h_l_k_vector and l_l_vector:
                left_knee_angle = calculate_angle(h_l_k_vector, l_l_vector)
                knee_stores.append(left_knee_angle)
                print(f"Left Knee Angle: {left_knee_angle:.2f} degrees")

            if len(knee_stores):
                knee_avg = sum(knee_stores) / len(knee_stores) 
                lowest_knee_angle = min(lowest_knee_angle, knee_avg) if 'lowest_knee_angle' in locals() else knee_avg

                cv2.putText(mirrored_frame, f"Knee Angle: {knee_avg:.0f} degrees", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            
                # state changes based on knee angles
                prev_state = moving_down
                if knee_avg < shallow_threshold: 
                    moving_down = True
                elif knee_avg > up_threshold :
                    moving_down = False

                if prev_state == True and prev_state != moving_down:
                    rep += 1
                    if(lowest_knee_angle > down_threshold):
                        feedback = "Go deeper!"
                    else:
                        feedback = ""
                    lowest_knee_angle = up_threshold  # reset for next rep

            cv2.putText(mirrored_frame, f"Reps: {rep}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            if feedback:
                cv2.putText(mirrored_frame, feedback, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow('Mirrored Frame', mirrored_frame)
            
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break



capture.release()
cv2.destroyAllWindows()
print(fps)



