import cv2
import numpy as np
from main import TeachableMachineClassifier

def run_webcam_classifier(camera_index=0, confidence_threshold=0.5):
    """
    Run real-time classification on webcam feed.
    
    Args:
        camera_index (int): Webcam index (0 for default, 1, 2 for multiple cameras)
        confidence_threshold (float): Only display predictions above this confidence
        
    Controls:
        q - Quit
        s - Save screenshot
    """
    
    print("Initializing Teachable Machine Classifier...")
    classifier = TeachableMachineClassifier()
    
    print("Initializing webcam...")
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"Error: Could not open webcam (index: {camera_index})")
        print("Try a different camera_index (e.g., 1 or 2)")
        return
    
    # Set resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    frame_count = 0
    prediction_interval = 3  # Make prediction every 3 frames
    current_prediction = None
    current_confidence = 0
    
    print("\nWebcam started!")
    print("Controls:")
    print("  q - Quit")
    print("  s - Save screenshot")
    print("\nPress any key to start...\n")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to read frame")
            break
        
        frame_count += 1
        
        # Make prediction every N frames
        if frame_count % prediction_interval == 0:
            # Save frame temporarily for classification
            temp_image_path = "_temp_webcam.jpg"
            cv2.imwrite(temp_image_path, frame)
            
            try:
                result = classifier.predict(temp_image_path)
                current_prediction = result['predicted_class']
                current_confidence = result['confidence']
                
                # Only update if above threshold
                if current_confidence < confidence_threshold:
                    current_prediction = "Uncertain"
                    current_confidence = 0
                    
            except Exception as e:
                print(f"Prediction error: {e}")
        
        # Add text overlay
        if current_prediction:
            text = f"{current_prediction}: {current_confidence:.1%}"
            color = (0, 255, 0) if current_confidence > 0.7 else (0, 165, 255)
            
            cv2.putText(frame, text, (10, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        
        # Add instruction text
        cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Display frame
        cv2.imshow("Teachable Machine - Real-time Classification", frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nQuitting...")
            break
        elif key == ord('s'):
            filename = f"screenshot_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    # Remove temporary file
    import os
    if os.path.exists("_temp_webcam.jpg"):
        os.remove("_temp_webcam.jpg")
    
    print("Webcam closed.")


if __name__ == "__main__":
    print("Teachable Machine - Real-time Webcam Classification")
    print("=" * 50)
    print()  
    
    # Try default camera
    try:
        run_webcam_classifier(camera_index=0)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"Error: {e}")
        print("\nTroubleshooting:")
        print("  - Make sure your webcam is connected")
        print("  - Try changing camera_index to 1 or 2")
        print("  - Check if another application is using the webcam")
