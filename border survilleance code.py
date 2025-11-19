import cv2
import math
from ultralytics import YOLO

def main():
    # 1. Load the YOLOv8 Nano model (Lightweight, best for Drones/Raspberry Pi)
    # When you run this for the first time, it will automatically download 'yolov8n.pt'
    print("Loading YOLO Model...")
    model = YOLO('yolov8n.pt')  

    # 2. Initialize Video Capture
    # Use 0 for the default webcam, or replace with 'video.mp4' for testing
    cap = cv2.VideoCapture(0) 

    # Set camera resolution (Lower resolution = Higher FPS for drones)
    cap.set(3, 640)
    cap.set(4, 480)

    # COCO Dataset Class Names (We only care about 'person' which is index 0)
    classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
                  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                  "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
                  "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
                  "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
                  "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
                  "teddy bear", "hair drier", "toothbrush"]

    while True:
        success, img = cap.read()
        if not success:
            break

        # 3. Run Inference on the current frame
        # stream=True is more efficient for video loops
        results = model(img, stream=True, verbose=False)

        human_detected = False

        # 4. Process Detections
        for r in results:
            boxes = r.boxes
            
            for box in boxes:
                # Check Class ID (0 is Person)
                cls = int(box.cls[0])
                
                if classNames[cls] == "person":
                    human_detected = True
                    
                    # Get Bounding Box Coordinates
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Calculate Confidence
                    conf = math.ceil((box.conf[0] * 100)) / 100

                    if conf > 0.5: # Only show if confidence is > 50%
                        # Draw Red Bounding Box (BGR color format: 0, 0, 255)
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)

                        # Add Label
                        label = f'Intruder: {conf}'
                        t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]
                        c2 = x1 + t_size[0], y1 - t_size[1] - 3
                        cv2.rectangle(img, (x1, y1), c2, (0, 0, 255), -1, cv2.LINE_AA)  # Filled box for text
                        cv2.putText(img, label, (x1, y1 - 2), 0, 1, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

                        print(f"ALERT: Human detected at coordinates {x1},{y1} with confidence {conf}")
                        # TODO: Add code here to send signal to Pixhawk/Ground Station

        # 5. Display the output
        cv2.imshow('Drone Camera - Human Detection', img)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()