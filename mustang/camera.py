"""Webcam capture on a background thread, always handing out the newest frame."""
import threading
import time

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, exposure=None):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if exposure is not None:
            # DirectShow exposure is log2 seconds: -7 is about 1/128 s. Short exposure
            # avoids motion blur; not every webcam honours a manual setting.
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self._frame, self._stamp = None, 0.0
        self._lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._stamp = frame, time.perf_counter()

    def read(self):
        """Return (frame, capture_time), or (None, 0.0) before the first frame."""
        with self._lock:
            return self._frame, self._stamp

    def close(self):
        self._running = False
        time.sleep(0.1)
        self.cap.release()
