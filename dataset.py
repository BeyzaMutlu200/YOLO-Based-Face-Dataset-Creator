import cv2
import face_recognition 
from time import time
 
############ Define const and variables ###############

CAP = cv2.VideoCapture(0) 
DS_PATH = r'path/to /your/path' # dataset where save
PADDING = 40
SAVE_INTERVAL = 1 

camWidth, camHeight = 640, 480
floatingPoint = 6 
img_id = 0  
class_id = 0  # 0 set for fake 1 set for real images 
last_save_time = 0

#########################################################

CAP.set(3, camWidth)
CAP.set(4, camHeight)

if not CAP.isOpened():
    print("Camera cannot be opened")
    exit()

while True:
    RET, FRAME = CAP.read()
    FRAME_COPY = FRAME.copy()  # save it without frame 

    if not RET:
        print("Failed to grab frame")
        exit()
    
    frame_locations = face_recognition.face_locations(FRAME)  
    listText = []  # Reset listText for each frame
    for (top, right, bottom, left) in frame_locations:
        # Calculate center, width, and height
        center_x = (left + right) // 2
        center_y = (top + bottom) // 2

        # Apply padding
        p_top = max(top - PADDING, 0)
        p_right = min(right + PADDING, FRAME.shape[1])
        p_bottom = min(bottom + PADDING, FRAME.shape[0])
        p_left = max(left - PADDING, 0)

        width = p_right - p_left
        height = p_bottom - p_top

        # Normalize coordinates
        ih, iw, _ = FRAME.shape

        xc_norm = round((center_x / iw), floatingPoint)
        yc_norm = round((center_y / ih), floatingPoint)
        w_norm = round((width / iw), floatingPoint)
        h_norm = round((height / ih), floatingPoint)

        # Ensure normalized values are not greater than 1
        xc_norm = min(xc_norm, 1)
        yc_norm = min(yc_norm, 1)

        # Append normalized coordinates to listText
        listText.append(f"{class_id} {xc_norm} {yc_norm} {w_norm} {h_norm}")
        
        # Draw rectangle and circle for each face
        cv2.rectangle(FRAME, (p_left, p_top), (p_right, p_bottom), (255, 0, 0), 2)
        cv2.circle(FRAME, (center_x, center_y), 7, (255, 255, 255), -1)

    # Save image and text file
    current_time = time()
    if current_time - last_save_time >= SAVE_INTERVAL and listText:
        last_save_time = current_time
        img_id += 1
        timer = str(int(current_time * 1000000))  # Use microseconds for unique filename
        file_path = f"{DS_PATH}//{timer}_{img_id}"

        cv2.imwrite(f"{file_path}.jpg", FRAME_COPY)
        
        with open(f"{file_path}.txt", 'w') as txt_file:
            txt_file.write("\n".join(listText))

    cv2.imshow('Face Detection', FRAME)

    if cv2.waitKey(1) == 27:
        break

CAP.release()
cv2.destroyAllWindows()
