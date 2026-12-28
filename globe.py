import os
import time 
import cv2

from tracking import (
    open_cam, read_cam, open_model,
    track_hands, draw_hands, on_result
)


def instructions():
    print("Keyboard Controls:")
    print("Q: Quit\n")


def main():
    # Initialize
    cam = model = None

    # Begin globe program
    try:
        cam = open_cam()
        start_time = cv2.getTickCount()
        model = open_model()
        instructions()
        while True:
            frame = read_cam(cam)
            timestamp_ms = int((cv2.getTickCount() - start_time) * 1000 / cv2.getTickFrequency()) 
            frame = track_hands(model, frame, timestamp_ms)

            # Display resulting frame
            cv2.imshow('Camera', frame)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27): # q, Q, esc
                break

        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if cam is not None:
            cam.release()
        if model is not None:
            model.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
