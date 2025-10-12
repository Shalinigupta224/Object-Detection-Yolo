from ultralytics import YOLO
import cv2
import os

img_path = r"C:\Users\shali\OneDrive\Desktop\New folder (2)\imagecar.jpg"

if not os.path.exists(img_path):
    raise FileNotFoundError(f"{img_path} not found. Please check the path.")

# Load model
model = YOLO('yolov8n.pt')

# Run prediction
results = model(img_path)

# Get annotated image
annotated_frame = results[0].plot()

# Resize for display (e.g., 50% size)
display_frame = cv2.resize(annotated_frame, (0, 0), fx=0.8, fy=0.7)

# Show using OpenCV
cv2.imshow("Detection", display_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()