import os
import time 
import cv2
import numpy as np
import pyvista as pv
from tracking import (
    open_cam, read_cam, open_model,
    track_hands, draw_hands, on_result
)

def open_earth():
    # Pull image from file directory
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    IMG_PATH = os.path.join(BASE_DIR, "assets", "earth.jpg")
    
    # Map image to sphere
    mesh = pv.Sphere(radius=1.0, theta_resolution=120, phi_resolution=120)
    x, y, z = mesh.points[:,0], mesh.points[:,1], mesh.points[:,2]
    lon = np.arctan2(y, x)
    lat = np.arcsin(np.clip(z, -1.0, 1.0))
    u = (lon + np.pi) / (2 * np.pi)
    v = (lat + np.pi / 2) / np.pi
    mesh.active_texture_coordinates = np.column_stack((u, v))

    tex = pv.read_texture(IMG_PATH)

    pl = pv.Plotter()
    pl.add_mesh(mesh, texture=tex, smooth_shading=True)
    pl.camera_position = [(3, 0, 0), (0, 0, 0), (0, 0, 1)]
    pl.show(interactive_update=True)
    return pl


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
        earth = open_earth()

        instructions()
        while True:
            # Detect hands per frame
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
