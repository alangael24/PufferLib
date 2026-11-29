"""Screen capture and touch input for a MuMuPlayer Pro (macOS) Android device over ADB.

`adb screencap` costs ~1.3 s per frame at 1440x2560, far too slow for a 4 Hz policy, so
live frames come from `screenrecord` streamed as H.264 and decoded with PyAV (FrameStream).
"""
import json
import os
import shutil
import subprocess
import threading
import time

import numpy as np

MUMU_APP = "/Applications/MuMuPlayer Pro.app/Contents/MacOS"
MUMU_TOOL = os.path.join(MUMU_APP, "mumutool")
MUMU_ADB = os.path.join(MUMU_APP, "MuMu Android Device.app/Contents/MacOS/tools/adb")


def find_adb():
    if os.path.exists(MUMU_ADB):
        return MUMU_ADB
    adb = shutil.which("adb")
    if adb:
        return adb
    raise FileNotFoundError("adb not found (neither MuMu's bundled adb nor one on PATH)")


def mumu_adb_port(index=None):
    """ADB port of a running MuMu device (the first running one if index is None)."""
    out = subprocess.run([MUMU_TOOL, "info", "all"], capture_output=True, text=True,
                         check=True).stdout
    results = json.loads(out)["return"]["results"]
    running = [r for r in results if r.get("state") == "running"]
    if index is not None:
        running = [r for r in running if r["index"] == index]
    if not running:
        raise RuntimeError("no running MuMu Android device; open one in MuMuPlayer first")
    return running[0]["adb_port"]


class Device:
    def __init__(self, serial=None):
        self.adb = find_adb()
        if serial is None:
            serial = f"127.0.0.1:{mumu_adb_port()}"
        self.serial = serial
        subprocess.run([self.adb, "connect", serial], capture_output=True, check=True)
        # One persistent shell for input: spawning `adb shell` per tap costs ~50 ms.
        self._shell = subprocess.Popen([self.adb, "-s", serial, "shell"],
                                       stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.width, self.height = self._screen_size()

    def _run(self, *args, text=True):
        return subprocess.run([self.adb, "-s", self.serial, *args], capture_output=True,
                              text=text, check=True).stdout

    def _screen_size(self):
        out = self._run("shell", "wm", "size")
        # "Physical size: 1440x2560" and possibly "Override size: ..." (override wins).
        size = None
        for line in out.splitlines():
            if "size:" in line:
                size = line.split(":")[1].strip()
        w, h = size.split("x")
        return int(w), int(h)

    def screenshot(self):
        """Current screen as an (H, W, 3) uint8 BGR array (OpenCV order)."""
        raw = self._run("exec-out", "screencap", text=False)
        w, h = np.frombuffer(raw[:8], dtype="<u4")
        body = raw[len(raw) - int(w) * int(h) * 4:]  # header is 12 or 16 bytes by Android version
        rgba = np.frombuffer(body, dtype=np.uint8).reshape(int(h), int(w), 4)
        return np.ascontiguousarray(rgba[:, :, 2::-1])

    def _input(self, cmd):
        self._shell.stdin.write(cmd + "\n")
        self._shell.stdin.flush()

    def tap(self, x, y):
        self._input(f"input tap {int(x)} {int(y)}")

    def tap_play(self, x1, y1, x2, y2, delay_ms=90):
        """Play a card by tapping the hand slot, pausing briefly, then tapping the arena cell."""
        self.tap(x1, y1)
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        self.tap(x2, y2)

    def swipe(self, x1, y1, x2, y2, ms=220):
        self._input(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(ms)}")

    def stream(self, scale=0.5, bit_rate="8M"):
        """Start a live FrameStream at `scale` of the native resolution."""
        return FrameStream(self, scale=scale, bit_rate=bit_rate)

    def close(self):
        if self._shell.poll() is None:
            self._shell.stdin.close()
            self._shell.wait(timeout=2)


def find_ffmpeg():
    for cand in (shutil.which("ffmpeg"), os.path.expanduser("~/bin/ffmpeg"),
                 "/opt/homebrew/bin/ffmpeg"):
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError("ffmpeg not found")


class FrameStream:
    """Background H.264 screen stream; `latest()` returns the newest decoded frame.

    Pipeline: adb screenrecord (H.264) -> ffmpeg (decode) -> raw BGR frames on a pipe.
    ffmpeg runs out of process because PyAV and OpenCV each bundle libavdevice, and
    loading both in one process is unsafe on macOS.

    screenrecord stops after its time limit (180 s on most builds); the reader restarts
    it. Android only encodes frames when the screen changes and the decoder holds the
    last frame until the next one starts, so on a static screen `latest()` falls back
    to a (slow) adb screencap.
    """

    def __init__(self, device, scale=0.5, bit_rate="8M"):
        self.dev = device
        self.ffmpeg = find_ffmpeg()
        # Encoder sizes must be even; keep the device's natural orientation.
        self.w = int(device.width * scale) // 2 * 2
        self.h = int(device.height * scale) // 2 * 2
        self.bit_rate = bit_rate
        self.scale_x = device.width / self.w
        self.scale_y = device.height / self.h
        self._frame = None
        self._t = 0.0
        self.frames = 0
        self.fallbacks = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._procs = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # screenrecord stops after 180 s (Android 12 caps --time-limit at 180). A new recorder
    # starts every ROTATE s, so two overlap for a few seconds and the frames never stop:
    # a gap would fall back to adb screencap (~1.5 s per frame) for several policy steps.
    ROTATE = 170.0

    def _run(self):
        while not self._stop.is_set():
            threading.Thread(target=self._pipeline, daemon=True).start()
            self._stop.wait(self.ROTATE)

    def _pipeline(self):
        nbytes = self.w * self.h * 3
        rec = subprocess.Popen(
            [self.dev.adb, "-s", self.dev.serial, "exec-out", "screenrecord",
             "--output-format=h264", f"--size={self.w}x{self.h}",
             f"--bit-rate={self.bit_rate}", "--time-limit=180", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        dec = subprocess.Popen(
            # No -fflags nobuffer / -flags low_delay: with screenrecord's stream they
            # make ffmpeg emit zero frames. A small probe keeps start-up short.
            [self.ffmpeg, "-loglevel", "error", "-probesize", "65536",
             "-analyzeduration", "500000", "-f", "h264", "-i", "-",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            stdin=rec.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        rec.stdout.close()  # ffmpeg owns the read end now
        with self._lock:
            self._procs.extend([rec, dec])
        try:
            while not self._stop.is_set():
                buf = dec.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                img = np.frombuffer(buf, dtype=np.uint8).reshape(self.h, self.w, 3)
                t = time.time()
                with self._lock:
                    if t >= self._t:        # two recorders overlap: keep the newest frame
                        self._frame = img
                        self._t = t
                    self.frames += 1
        finally:
            for p in (rec, dec):
                if p.poll() is None:
                    p.kill()
            with self._lock:
                self._procs = [q for q in self._procs if q not in (rec, dec)]

    def latest(self, max_age=1.0):
        """(frame BGR at stream size, capture time).

        If the stream has no frame newer than `max_age` seconds (static screen or
        stream restarting), grab one with adb screencap instead (~1.5 s).
        """
        with self._lock:
            if self._frame is not None and time.time() - self._t <= max_age:
                return self._frame, self._t
        import cv2

        img = cv2.resize(self.dev.screenshot(), (self.w, self.h),
                         interpolation=cv2.INTER_AREA)
        t = time.time()
        with self._lock:
            if t > self._t:
                self._frame, self._t = img, t
            self.fallbacks += 1
        return img, t

    def to_device(self, x, y):
        """Map stream pixel coords to device touch coords."""
        return x * self.scale_x, y * self.scale_y

    def close(self):
        self._stop.set()
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            if p.poll() is None:
                p.kill()
        self._thread.join(timeout=2)


if __name__ == "__main__":
    import cv2

    dev = Device()
    print(f"connected {dev.serial} screen={dev.width}x{dev.height}")
    t = time.time()
    img = dev.screenshot()
    print(f"adb screencap {img.shape} in {(time.time() - t) * 1000:.0f} ms")

    st = dev.stream()
    time.sleep(5)
    print(f"stream {st.w}x{st.h}: decoded {st.frames} frames in 5 s "
          "(Android only sends frames when the screen changes)")
    frame, _ = st.latest()
    print(f"latest frame {frame.shape}, adb fallbacks used: {st.fallbacks}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "screen.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, frame)
    print(f"saved {out}")
    st.close()
    dev.close()
