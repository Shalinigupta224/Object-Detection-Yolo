from ultralytics import YOLO
import cv2

# Load the YOLOv8 model (you can use yolov8n.pt, yolov8s.pt, etc.)
model = YOLO("yolov8n.pt")

# Open the webcam (0 = default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    # Read frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 detection
    results = model.predict(source=frame, conf=0.5, verbose=False)

    # Draw bounding boxes on the frame
    annotated_frame = results[0].plot()

    # Display the output frame
    cv2.imshow("YOLOv8 Webcam Detection", annotated_frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam and close windows
cap.release()
cv2.destroyAllWindows()