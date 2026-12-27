import os
import time 
import cv2

from tracking import (
    draw_hands, on_result, open_cam
)


def instructions():
    print("Keyboard Controls:\n")
    print("Q: Quit\n")


def main():
    # Initialize
    cam = None

    # Begin globe program
    try:
        cam = open_cam()
        instructions()
    except KeyboardInterrupt:
        return 0
    finally:
        if cam is not None:
            cam.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
