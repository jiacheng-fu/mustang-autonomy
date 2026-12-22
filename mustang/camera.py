"""Webcam capture on a background thread, always handing out the newest frame."""
import sys
import threading
import time

import cv2


class Camera:
    def __init__(self, index=0, width=1280, height=720, fps=30, exposure=None):
        backend = {"win32": cv2.CAP_DSHOW, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_ANY)
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if exposure is not None:
            # On Windows exposure is log2 seconds: -7 is about 1/128 s. Short exposure
            # avoids motion blur. Not every webcam or OS honours a manual setting;
            # macOS generally ignores it.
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

    def settle(self, timeout=15.0, min_wait=2.0, window=1.5, tol=0.6):
        """Wait until auto-exposure has settled: mean brightness steady within `tol` for
        `window` seconds. A webcam opens dark and brightens for 2 to 10 s; a frame taken
        before that does not match later ones. Returns the seconds waited."""
        start, samples = time.perf_counter(), []
        while (now := time.perf_counter()) - start < timeout:
            frame, _ = self.read()
            if frame is not None:
                samples.append((now, float(frame[::8, ::8].mean())))
                recent = [b for t, b in samples if now - t <= window]
                if now - start >= min_wait and samples[0][0] <= now - window and \
                        max(recent) - min(recent) <= tol:
                    break
            time.sleep(0.1)
        return time.perf_counter() - start

    def close(self):
        self._running = False
        time.sleep(0.1)
        self.cap.release()
