#!/usr/bin/env python3
"""
Dab Tracker: real-time webcam dab and swipe detector with a HUD overlay.

What it does
  * Tracks your body (MediaPipe Pose) and hands (MediaPipe Hands).
  * Measures wrist speed in SHOULDERS/S (shoulder widths per second), so the
    number doesn't depend on how far you stand from the camera. It also prints a
    rough m/s estimate.
  * HALF: any fast wrist swipe counts as a half dab and pops a "HUSS".
  * DABS: a real dab pose counts as a full dab. That means one arm extended
    up and out, with the other wrist tucked by your face, held for a moment.
  * BEST: your fastest swipe so far.

Setup
  pip install opencv-python mediapipe numpy
  python dab_tracker.py

  On the first run it downloads two small model files (~10 MB) into ./models/.

Options
  --camera 0          which webcam to use
  --threshold 4.0     swipe speed threshold in shoulders/s
  --sound huss.wav    sound to play on each HUSS (wav/mp3, optional)

Keys
  Q / Esc  quit     R  reset counters     + / -  raise / lower threshold
"""

import argparse
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODELS = {
    "hand": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task",
    ),
    "pose": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
}

SHOULDER_M = 0.32          # approx. real distance between MediaPipe shoulder points
SPEED_WINDOW_S = 0.10      # time window used to measure wrist velocity
SWIPE_COOLDOWN_S = 0.25    # min time between two swipes of the same wrist
DAB_HOLD_S = 0.15          # how long the dab pose must be held to count
DAB_RELEASE_S = 0.35       # how long you must leave the pose before the next dab counts
POPUP_LIFE_S = 0.8
MIN_VIS = 0.5

# Pose landmark indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16

# Colors (BGR)
GREEN = (140, 255, 120)
PURPLE = (255, 120, 200)
YELLOW = (80, 220, 255)
WHITE = (235, 235, 235)
DARK = (22, 22, 22)
GREY = (90, 90, 90)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------------
# Model download
# ----------------------------------------------------------------------------
def ensure_model(key):
    name, url = MODELS[key]
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"Downloading {name} ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------
# Sound (optional, non-blocking, no extra dependencies)
# ----------------------------------------------------------------------------
class Sound:
    def __init__(self, path):
        self.path = path if path and os.path.exists(path) else None
        if path and not self.path:
            print(f"[sound] '{path}' not found, using the Mac's voice instead.")
        self.last = 0.0

    def play(self):
        if time.monotonic() - self.last < 0.12:
            return
        self.last = time.monotonic()
        system = platform.system()
        try:
            if not self.path:
                # No sound file: on a Mac, just say it out loud
                if system == "Darwin":
                    subprocess.Popen(["say", "-r", "260", "huss"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            if system == "Darwin":
                subprocess.Popen(["afplay", self.path],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif system == "Windows":
                import winsound
                if self.path.lower().endswith(".wav"):
                    winsound.PlaySound(self.path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                for cmd in (["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
                    if shutil.which(cmd[0]):
                        subprocess.Popen(cmd + [self.path],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        break
        except Exception as e:  # never crash the tracker over audio
            print(f"[sound] {e}")
            self.path = None


# ----------------------------------------------------------------------------
# Wrist speed + swipe detection
# ----------------------------------------------------------------------------
@dataclass
class Swipe:
    wrist: str        # "left" / "right" (your arm)
    direction: str    # "left" / "right" (on screen)
    speed: float      # peak, shoulders/s
    x: int
    y: int


class WristTracker:
    def __init__(self, name):
        self.name = name
        self.hist = deque()
        self.speed = 0.0
        self.active = False
        self.peak = 0.0
        self.peak_vx = 0.0
        self.peak_vy = 0.0
        self.cool_until = 0.0
        self.pos = (0, 0)

    def lost(self):
        self.hist.clear()
        self.speed *= 0.8
        self.active = False

    def update(self, t, x, y, shoulder_px, threshold):
        self.pos = (int(x), int(y))
        self.hist.append((t, x, y))
        while len(self.hist) > 2 and t - self.hist[0][0] > SPEED_WINDOW_S:
            self.hist.popleft()
        if len(self.hist) < 2 or shoulder_px < 10:
            return None
        t0, x0, y0 = self.hist[0]
        dt = t - t0
        if dt < 1e-3:
            return None
        vx = (x - x0) / dt / shoulder_px
        vy = (y - y0) / dt / shoulder_px
        raw = math.hypot(vx, vy)
        self.speed = 0.5 * self.speed + 0.5 * raw  # light smoothing

        if t < self.cool_until:
            return None
        if not self.active:
            if self.speed >= threshold:
                self.active = True
                self.peak, self.peak_vx, self.peak_vy = self.speed, vx, vy
            return None
        if self.speed > self.peak:
            self.peak, self.peak_vx, self.peak_vy = self.speed, vx, vy
        if self.speed < threshold * 0.6:  # swipe finished
            self.active = False
            self.cool_until = t + SWIPE_COOLDOWN_S
            if abs(self.peak_vx) >= 0.5 * abs(self.peak_vy):  # mostly sideways / diagonal
                direction = "right" if self.peak_vx > 0 else "left"
                return Swipe(self.name, direction, self.peak, *self.pos)
        return None


# ----------------------------------------------------------------------------
# Dab pose detection
# ----------------------------------------------------------------------------
def _vis(lm, i):
    v = getattr(lm[i], "visibility", None)
    return 1.0 if v is None else v


def _angle(a, b, c):
    """Angle ABC in degrees."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return math.degrees(math.acos(np.clip(cos, -1.0, 1.0)))


def detect_dab_pose(P, vis, sw):
    """Return the extended side ('left'/'right') if the body is in a dab, else None.
    P: dict idx -> np.array([x, y]) in pixels, vis: dict idx -> visibility, sw: shoulder width px."""
    needed = (NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR)
    if sw < 10 or any(vis[i] < MIN_VIS for i in needed):
        return None
    center_x = (P[L_SH][0] + P[R_SH][0]) / 2
    for side, (S, E, W, Wb) in {
        "left": (L_SH, L_EL, L_WR, R_WR),
        "right": (R_SH, R_EL, R_WR, L_WR),
    }.items():
        straight = _angle(P[S], P[E], P[W]) > 140
        reach = np.linalg.norm(P[W] - P[S]) > 1.1 * sw
        raised = P[W][1] < P[S][1] + 0.2 * sw            # wrist at/above shoulder height
        outward = (abs(P[W][0] - center_x) > abs(P[S][0] - center_x)
                   and (P[W][0] - center_x) * (P[S][0] - center_x) > 0)
        tucked = np.linalg.norm(P[Wb] - P[NOSE]) < 0.9 * sw  # other wrist by the face
        if straight and reach and raised and outward and tucked:
            return side
    return None


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def tag(img, text, org, color=GREEN, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - th - 12), (x + tw + 16, y + 4), DARK, -1)
    cv2.line(img, (x, y - th - 12), (x, y + 4), color, 3)
    cv2.putText(img, text, (x + 9, y - 4), FONT, scale, WHITE, 1, cv2.LINE_AA)


def corner_box(img, p1, p2, color, label=None):
    (x1, y1), (x2, y2) = p1, p2
    cv2.rectangle(img, p1, p2, color, 1, cv2.LINE_AA)
    L = max(10, min(x2 - x1, y2 - y1) // 6)
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * L, cy), color, 3, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * L), color, 3, cv2.LINE_AA)
    if label:
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 10, y1), DARK, -1)
        cv2.putText(img, label, (x1 + 5, y1 - 5), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


@dataclass
class Popup:
    text: str
    x: int
    y: int
    t0: float
    color: tuple
    scale: float


def draw_popups(img, popups, now):
    alive = []
    for p in popups:
        age = now - p.t0
        if age > POPUP_LIFE_S:
            continue
        alive.append(p)
        a = 1.0 - age / POPUP_LIFE_S
        scale = p.scale * (1.0 + 0.25 * age / POPUP_LIFE_S)
        thick = max(2, int(scale * 2.2))
        (tw, th), _ = cv2.getTextSize(p.text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        org = (int(p.x - tw / 2), int(p.y + th / 2 - 40 * age))
        overlay = img.copy()
        cv2.putText(overlay, p.text, org, cv2.FONT_HERSHEY_DUPLEX, scale, DARK, thick + 6, cv2.LINE_AA)
        cv2.putText(overlay, p.text, org, cv2.FONT_HERSHEY_DUPLEX, scale, p.color, thick, cv2.LINE_AA)
        cv2.addWeighted(overlay, a, img, 1 - a, 0, img)
    popups[:] = alive


def draw_meter(img, speed, threshold, org):
    x, y = org
    w, h = 230, 12
    tag(img, "WRIST SPEED", (x, y))
    by = y + 14
    cv2.rectangle(img, (x, by), (x + w, by + h), DARK, -1)
    full = threshold * 2.5
    fill = int(w * min(speed / full, 1.0))
    color = GREEN if speed < threshold else YELLOW
    cv2.rectangle(img, (x, by), (x + fill, by + h), color, -1)
    tx = x + int(w * threshold / full)
    cv2.line(img, (tx, by - 4), (tx, by + h + 4), WHITE, 2)
    cv2.putText(img, f"{speed:4.1f}", (x + w + 8, by + h - 1), FONT, 0.45, WHITE, 1, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Webcam dab tracker")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=4.0, help="swipe threshold, shoulders/s")
    ap.add_argument("--sound", default="huss.wav", help="optional sound file to play on HUSS")
    args = ap.parse_args()

    try:
        hand_model = ensure_model("hand")
        pose_model = ensure_model("pose")
    except Exception as e:
        sys.exit(f"Could not download models: {e}")

    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=hand_model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    ))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. Try --camera 1, and check camera permissions "
                 "for your terminal/IDE (macOS: System Settings > Privacy > Camera).")

    sound = Sound(args.sound)
    threshold = args.threshold
    wrists = {"left": WristTracker("left"), "right": WristTracker("right")}
    popups = []
    dabs = halves = 0
    best = 0.0
    dab_since = None
    dab_latched = False
    dab_gone_since = None
    last_ts = -1
    start = time.monotonic()

    win = "Dab Tracking"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("Ready. Q to exit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # selfie view
        h, w = frame.shape[:2]
        now = time.monotonic()
        ts = int((now - start) * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pose_res = pose.detect_for_video(mp_img, ts)
        hand_res = hands.detect_for_video(mp_img, ts)

        body = bool(pose_res.pose_landmarks)
        events = []
        if body:
            lm = pose_res.pose_landmarks[0]
            P = {i: np.array([lm[i].x * w, lm[i].y * h]) for i in (NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR)}
            V = {i: _vis(lm, i) for i in P}
            sw = float(np.linalg.norm(P[L_SH] - P[R_SH]))

            # faint arm skeleton
            for a, b in ((L_SH, R_SH), (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR)):
                if V[a] > MIN_VIS and V[b] > MIN_VIS:
                    cv2.line(frame, tuple(P[a].astype(int)), tuple(P[b].astype(int)), GREY, 2, cv2.LINE_AA)

            for name, idx in (("left", L_WR), ("right", R_WR)):
                if V[idx] > MIN_VIS and V[L_SH] > MIN_VIS and V[R_SH] > MIN_VIS:
                    ev = wrists[name].update(now, P[idx][0], P[idx][1], sw, threshold)
                    if ev:
                        events.append(ev)
                else:
                    wrists[name].lost()

            # full dab pose
            side = detect_dab_pose(P, V, sw)
            if side:
                dab_gone_since = None
                dab_since = dab_since or now
                if not dab_latched and now - dab_since >= DAB_HOLD_S:
                    dab_latched = True
                    dabs += 1
                    wx, wy = P[L_WR if side == "left" else R_WR]
                    popups.append(Popup("DAB!", int(wx), int(wy), now, YELLOW, 2.4))
                    sound.play()
                    print(f"DAB #{dabs}  ({side} arm extended)")
            else:
                dab_since = None
                if dab_latched:
                    dab_gone_since = dab_gone_since or now
                    if now - dab_gone_since > DAB_RELEASE_S:
                        dab_latched = False
        else:
            for t in wrists.values():
                t.lost()

        for ev in events:
            halves += 1
            best = max(best, ev.speed)
            color = GREEN if ev.wrist == "left" else PURPLE
            popups.append(Popup("HUSS", ev.x, ev.y, now, color, 1.8))
            sound.play()
            print(f"{ev.direction} swipe  /  {ev.speed:4.1f} shoulders/s  /  ~{ev.speed * SHOULDER_M:3.1f} m/s")

        # hand boxes
        for i, hl in enumerate(hand_res.hand_landmarks or []):
            xs = [p.x * w for p in hl]
            ys = [p.y * h for p in hl]
            pad = 25
            x1, y1 = int(max(min(xs) - pad, 0)), int(max(min(ys) - pad, 0))
            x2, y2 = int(min(max(xs) + pad, w - 1)), int(min(max(ys) + pad, h - 1))
            label = hand_res.handedness[i][0].category_name if hand_res.handedness else "Hand"
            corner_box(frame, (x1, y1), (x2, y2), GREEN if label == "Left" else PURPLE, label)

        draw_popups(frame, popups, now)

        # HUD
        tag(frame, "DAB TRACKING", (20, 40))
        tag(frame, f"DABS {dabs:02d}  /  HALF {halves:02d}  /  BEST {best:.1f} SHOULDERS/S", (20, 80), YELLOW)
        speed = max(t.speed for t in wrists.values())
        draw_meter(frame, speed, threshold, (20, h - 50))
        status = "READY  /  Q TO EXIT" if body else "STEP BACK - NO BODY  /  Q TO EXIT"
        tag(frame, status, (300, h - 25))
        tag(frame, f"THRESH {threshold:.1f}  (+/-)", (w - 210, h - 25), GREY)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            dabs = halves = 0
            best = 0.0
        if key in (ord("+"), ord("=")):
            threshold = min(threshold + 0.5, 15)
        if key in (ord("-"), ord("_")):
            threshold = max(threshold - 0.5, 1)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    pose.close()
    print(f"\nFinal: {dabs} dabs, {halves} half dabs, best {best:.1f} shoulders/s")


if __name__ == "__main__":
    main()
