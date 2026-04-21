# import cv2
# import imagezmq

# image_hub = imagezmq.ImageHub()

# while True:
#     # Receive the name and the frame
#     pi_name, frame = image_hub.recv_image()
    
#     # --- INSERT DETECTION CODE HERE ---
#     # Example: results = model(frame) 
    
#     cv2.imshow(pi_name, frame) # Display the video stream
    
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
    
#     # Acknowledge receipt (required by ImageZMQ)
#     image_hub.send_reply(b'OK')

# cv2.destroyAllWindows()

import cv2
import imagezmq
from ultralytics import YOLO
import time
import os

# Load YOLO model
print("[DEBUG] Loading YOLO Model...")
model = YOLO("yolov8n.pt")
print("[DEBUG] Model Loaded!")

save_folder = "detected_vehicles"
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

# Start ImageZMQ receiver
print("[DEBUG] Initializing ImageHub... (Listening on port 5555)")
image_hub = imagezmq.ImageHub()

count = 0
last_capture = 0
frame_count = 0

print("[WAITING] Waiting for Raspberry Pi stream... (Press 'q' in the window to quit)")

while True:
    # 1. Receive frame
    try:
        pi_name, frame = image_hub.recv_image()
        frame_count += 1
        
        # DEBUG: Print every 30th frame received to verify stream is alive
        if frame_count % 30 == 0:
            h, w = frame.shape[:2]
            print(f"[DEBUG] Received frame {frame_count} from {pi_name} | Res: {w}x{h}")
            
    except Exception as e:
        print(f"[ERROR] Failed to receive image: {e}")
        continue

    # 2. Run YOLO detection
    results = model(frame, verbose=False) # verbose=False keeps the console clean

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            # Detect vehicles
            if label in ["car", "truck", "bus", "motorcycle"]:
                # Get coordinates for both saving and drawing
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                # 3. Capture Logic (Timer-based)
                if time.time() - last_capture > 5:
                    crop = frame[y1:y2, x1:x2]
                    filename = f"{save_folder}/vehicle_{count}.jpg"
                    cv2.imwrite(filename, crop)
                    print(f"[INFO] Vehicle Captured: {filename} ({label} - {conf:.2f})")
                    
                    last_capture = time.time()
                    count += 1

                # 4. Preview Bounding Box (Visual Feedback)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 5. Show Preview Window
    cv2.imshow("Raspberry Pi Live Feed", frame)

    # Required for OpenCV window to refresh
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("[EXIT] User quit the stream.")
        break

    # 6. Acknowledge receipt
    image_hub.send_reply(b'OK')

cv2.destroyAllWindows()