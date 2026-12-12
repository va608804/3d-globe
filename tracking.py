import cv2

def openCam():
    # Initialize webcam
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        raise SystemExit("Could not open camera")

    # Set resolution
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        # Capture frame by frame
        ok, frame = cam.read()
        if not ok:
            raise SystemExit("Camera opened but did not return a frame")

        # Mirror display for easier UX
        frame = cv2.flip(frame, 1)

        # Display resulting frame
        cv2.imshow('Camera', frame)

        # Check 'q' for Quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        

    # Release webcam and close window
    cam.release()
    cv2.destroyAllWindows() 

def main():
    # Open web camera
    openCam()

main()