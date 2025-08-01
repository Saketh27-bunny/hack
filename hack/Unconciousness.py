import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, 
                    model_complexity=1, 
                    min_detection_confidence=0.5, 
                    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# --- Configuration ---
# This is the key parameter. A person is "Lying Down" if their pose's
# width is > ASPECT_RATIO_THRESHOLD * height.
# Tune this value based on your camera angle.
ASPECT_RATIO_THRESHOLD = 1.8 

# Video source (can be a file path or a camera index like 0)
VIDEO_SOURCE = "path/to/your_crowd_video.mp4" 

# --- Main Processing Loop ---
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"Error: Could not open video source at {VIDEO_SOURCE}")
    exit()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("End of video stream.")
        break

    # Convert the BGR image to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb.flags.writeable = False # Performance optimization

    # Process the frame and find poses
    results = pose.process(frame_rgb)
    
    frame.flags.writeable = True # Make frame writeable again to draw on it

    # Check if any poses were detected
    if results.pose_landmarks:
        # Loop through each detected person
        for landmarks in results.pose_world_landmarks:
            # We use pose_world_landmarks to get coordinates in meters,
            # which is more robust to camera distance than pixel coordinates.
            
            # Extract keypoints
            points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
            
            # Get the bounding box of the pose
            min_y, max_y = np.min(points[:, 1]), np.max(points[:, 1])
            min_x, max_x = np.min(points[:, 0]), np.max(points[:, 0])

            # Calculate height and width of the pose
            pose_height = max_y - min_y
            pose_width = max_x - min_x
            
            # Avoid division by zero
            if pose_height == 0:
                continue

            # --- The Core Detection Logic ---
            aspect_ratio = pose_width / pose_height
            
            status = "Normal"
            color = (0, 255, 0) # Green for normal

            if aspect_ratio > ASPECT_RATIO_THRESHOLD:
                status = "LYING DOWN"
                color = (0, 0, 255) # Red for alert

            # --- Visualization ---
            # Get bounding box in pixel coordinates for drawing
            h, w, _ = frame.shape
            bbox_pixels_min = (int(min_x * w), int(min_y * h))
            bbox_pixels_max = (int(max_x * w), int(max_y * h))

            cv2.rectangle(frame, bbox_pixels_min, bbox_pixels_max, color, 2)
            cv2.putText(frame, status, (bbox_pixels_min[0], bbox_pixels_min[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Display the resulting frame
    cv2.imshow('Unconsciousness Detection', frame)

    # Exit on 'q' key press
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()