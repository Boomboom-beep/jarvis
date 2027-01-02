"""Hand gestures for the pictures on the web page: zoom in, zoom out, next and previous.

You record each one with `python setup.py --gestures`; web.py then watches the camera while its Gestures box is ticked.
Only the positions of 21 points on your hand are kept. Camera pictures are never saved or sent anywhere.
"""
import json
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import jarvis
import preview

NAMES = {"zoom_in": "zoom in", "zoom_out": "zoom out", "next": "next picture", "previous": "previous (last) picture"}
CONFIG = Path.home() / ".config" / "jarvis" / "gestures.json"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
             "hand_landmarker.task")
MISSING = "Gestures need more packages. Run: pip install -r requirements-gestures.txt"
STEPS = 16                   # points in time a movement is compared at
STILL = 0.35                 # a recording that changes less than this is a held pose, not a movement
POSE = 0.5                   # seconds a held pose is watched for
LONGEST = 3.0                # seconds a movement may take
LOST = 0.3                   # seconds without a hand that end a movement
SAME_ONLY = 2.0              # after one gesture, the hand moving back is not taken for the opposite one


# ---------------------------------------------------------------- camera and hand

class Tracker:
    """The camera, and where the hand in front of it is."""

    def __init__(self):
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except (ImportError, OSError) as e:
            raise jarvis.JarvisError(f"{MISSING} ({e})") from None
        model = model_file()
        number = os.environ.get("JARVIS_CAMERA", "0")
        self.cv2, self.mp, self.last = cv2, mp, -1
        self.picture, self.found = None, None          # the latest camera picture and hand, for the preview window
        self.camera = cv2.VideoCapture(int(number) if number.isdigit() else number)
        if not self.camera.isOpened():
            self.camera.release()
            raise jarvis.JarvisError(f"Cannot open camera {number}. Is another program using it? "
                                     "JARVIS_CAMERA=1 picks another one.")
        try:
            self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO, num_hands=1))
        except Exception as e:
            self.camera.release()
            raise jarvis.JarvisError(f"Could not start hand tracking: {jarvis.one_line(e, 200)}") from None

    def read(self):
        """(time in seconds, 21 (x, y) points or None) for the next camera picture."""
        ok, picture = self.camera.read()
        if not ok:
            raise jarvis.JarvisError("The camera stopped giving pictures.")
        now = time.monotonic()
        self.last = max(self.last + 1, int(now * 1000))          # must always grow
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=self.cv2.cvtColor(picture, self.cv2.COLOR_BGR2RGB))
        found = self.hands.detect_for_video(image, self.last).hand_landmarks
        self.picture, self.found = picture, [(point.x, point.y) for point in found[0]] if found else None
        if not found:
            return now, None
        wide = picture.shape[1] / picture.shape[0]               # so a step sideways measures the same as one up
        return now, [(point.x * wide, point.y) for point in found[0]]

    def close(self):
        self.camera.release()
        self.hands.close()


def model_file():
    path = jarvis.VOICE_DIR / "hand_landmarker.task"
    if not path.is_file():
        print("Downloading the hand tracking model (8 MB, first time only)...")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        try:
            urllib.request.urlretrieve(MODEL_URL, part)
        except OSError as e:
            raise jarvis.JarvisError(f"Could not download the hand tracking model: {e}") from None
        part.replace(path)
    return str(path)


# ---------------------------------------------------------------- comparing movements

def describe(frames):
    """A movement as STEPS evenly spaced (hand shape, how far it has moved, how much nearer it came, how far apart
    thumb and first finger are), all measured in hand sizes, so that where you sit does not matter."""
    import numpy as np
    times = np.array([t for t, _ in frames])
    points = np.array([p for _, p in frames], dtype=float)                  # frame, point, x/y
    centre = points[:, [0, 5, 9, 13, 17]].mean(axis=1)
    size = np.linalg.norm(points[:, [5, 9, 17]] - points[:, :1], axis=2).mean(axis=1).clip(1e-3)
    shape = (points - centre[:, None]) / size[:, None, None]
    move = (centre - centre[0]) / np.median(size)
    near = np.log(size / size[0])
    gap = np.linalg.norm(points[:, 4] - points[:, 8], axis=1) / size       # a pinch moves little else
    values = np.concatenate([shape.reshape(len(frames), -1), move, near[:, None], gap[:, None]], axis=1)
    at = np.linspace(times[0], times[-1], STEPS)
    values = np.stack([np.interp(at, times, column) for column in values.T], axis=1)
    return values[:, :42].reshape(STEPS, 21, 2), values[:, 42:44], values[:, 44], values[:, 45]


def apart(a, b):
    import numpy as np
    (shape, move, near, gap), (shape2, move2, near2, gap2) = a, b
    return float(np.mean(np.linalg.norm(shape - shape2, axis=2).mean(axis=1) + 0.5 * np.abs(gap - gap2)
                         + 0.5 * np.linalg.norm(move - move2, axis=1) + np.abs(near - near2)))


def change(movement):
    """How much happens in it: the furthest it gets from how it began."""
    import numpy as np
    shape, move, near, gap = movement
    return float(np.max(np.linalg.norm(shape - shape[0], axis=2).mean(axis=1) + 0.5 * np.abs(gap - gap[0])
                        + 0.5 * np.linalg.norm(move, axis=1) + np.abs(near)))


def allowed(amount):
    """How far off a repeat may be. A held pose is easy to copy, and other poses are not far from it; a big movement is
    never repeated as exactly as a small one, and a small one must not be matched by a hand doing something else."""
    return 0.18 if amount < STILL else min(0.35 + 0.1 * min(amount, 3), max(0.18, 0.4 * amount))


def trim(frames):
    """The movement in a recording, without the waiting before and after; or the reason it cannot be used."""
    runs = [[]]
    for t, points in frames:
        if points is None:
            continue
        if runs[-1] and t - runs[-1][-1][0] > LOST:
            runs.append([])
        runs[-1].append((t, points))
    run = max(runs, key=len)
    if len(run) < 5 or run[-1][0] - run[0][0] < 0.3:
        return None, "I could not see your hand for long enough. Keep it in view, with some light on it."
    import numpy as np
    smooth = [(t, np.mean([p for s, p in run[max(i - 2, 0):i + 3] if abs(s - t) < 0.045], axis=0))    # steadies jitter
              for i, (t, _) in enumerate(run)]
    bursts, before = [], 0                           # [first, last] picture of each separate movement
    for index in range(1, len(run)):
        while run[index][0] - run[before][0] > 0.21:
            before += 1
        start = min(before, index - 1)
        took = run[index][0] - run[start][0]
        if took < 0.12:                              # pictures a moment apart differ by jitter alone
            continue
        if change(describe([smooth[start], smooth[index]])) / took > 1.0:
            if bursts and run[start][0] - run[bursts[-1][1]][0] <= 0.2:
                bursts[-1][1] = index
            else:
                bursts.append([start, index])
    # Coming into view and leaving it are movements too, but not the gesture.
    if run[0][0] - frames[0][0] > 0.2:
        bursts = [(first, last) for first, last in bursts if run[first][0] - run[0][0] > 0.2]
    if frames[-1][0] - run[-1][0] > 0.2:
        bursts = [(first, last) for first, last in bursts if run[-1][0] - run[last][0] > 0.2]
    parts = [[frame for frame in run if run[first][0] - 0.1 <= frame[0] <= run[last][0] + 0.1] for first, last in bursts]
    parts = [part for part in parts if change(describe(part)) >= STILL]
    if len(parts) > 1:
        return None, "I saw more than one movement. Hold still, do it once, then hold still."
    if parts:
        if parts[0][-1][0] - parts[0][0][0] > LONGEST:
            return None, "That took too long. Do one short movement."
        return parts[0], None
    middle = (run[0][0] + run[-1][0]) / 2
    part = [frame for frame in run if abs(frame[0] - middle) <= POSE / 2]
    if len(part) < 3 or change(describe(part)) >= STILL:
        return None, "I could not tell where the movement began and ended. Hold still before and after it."
    return part, None


def alike(frames, others):
    """The name of a recorded gesture too like this one to be told apart, or None."""
    new = describe(frames)
    for name, other in others.items():
        old = describe(other)
        if (change(new) < STILL) == (change(old) < STILL) and apart(new, old) < allowed(change(old)):
            return name
    return None


class Recognizer:
    """Is told where the hand is, picture by picture, and says when it has just made one of the recorded gestures."""

    def __init__(self, recorded):
        self.templates = []
        for name, frames in recorded.items():
            movement = describe(frames)
            self.templates.append((name, movement, change(movement), frames[-1][0] - frames[0][0]))
        self.seen = deque()
        self.armed, self.done, self.when, self.posed = True, None, -SAME_ONLY, None

    def feed(self, t, points):
        if points is None:
            if self.seen and t - self.seen[-1][0] > LOST:
                self.seen.clear()                               # hand lowered: ready for the next gesture
                self.armed = True
            return None
        self.seen.append((t, points))
        while t - self.seen[0][0] > LONGEST * 1.4 + 0.5:
            self.seen.popleft()
        if not self.armed:                  # or hand held still; after a pose, only once the hand has left the pose
            recent = [frame for frame in self.seen if t - frame[0] <= 0.4]
            if (len(recent) > 2 and t - self.when > 0.8 and change(describe(recent)) < STILL / 2
                    and (self.posed is None or apart(describe(recent), self.posed[0]) > 1.3 * allowed(self.posed[1]))):
                self.armed = True
                self.seen = deque(recent[-1:])
            return None
        best = None
        for name, movement, amount, length in self.templates:
            if name != self.done and t - self.when < SAME_ONLY:
                continue
            pose = amount < STILL
            for stretch in (1,) if pose else (0.7, 0.85, 1, 1.2, 1.4):
                length_now = POSE if pose else length * stretch
                start = t - length_now
                # The hand must have been there a moment before: coming into view is not a swipe.
                if self.seen[0][0] > start - 0.2:
                    continue
                window = [frame for frame in self.seen if frame[0] >= start]
                if len(window) < 3:
                    continue
                now = describe(window)
                moved = change(now)
                if (moved >= STILL) if pose else not 0.75 * amount <= moved <= 1.8 * amount:
                    continue
                score = apart(now, movement) / allowed(amount)
                if score < 1 and (best is None or score < best[0]):
                    best = score, name, (movement, amount) if pose else None
        if not best:
            return None
        self.armed, self.done, self.when, self.posed = False, best[1], t, best[2]
        return best[1]


# ---------------------------------------------------------------- recording and saving

def load():
    """{name: [(time, points), ...]}, empty when nothing is recorded."""
    try:
        saved = json.loads(CONFIG.read_text(encoding="utf-8"))
        return {name: [(float(t), [(float(x), float(y)) for x, y in points]) for t, points in saved[name]]
                for name in NAMES if name in saved}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError):
        raise jarvis.JarvisError(f"Cannot read {CONFIG}. Run: python setup.py --gestures") from None


def save(recorded):
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    part = CONFIG.with_name(CONFIG.name + ".part")
    part.write_text(json.dumps(recorded), encoding="utf-8")
    part.replace(CONFIG)


_typed = b""


def ask(prompt):
    """Like input(). With a window open in another thread input() cannot be used: it lets Tk run inside it, which ends
    the program."""
    global _typed
    print(prompt, end="", flush=True)
    while b"\n" not in _typed:
        more = os.read(sys.stdin.fileno(), 1024)
        if not more:
            raise EOFError
        _typed += more
    line, _typed = _typed.split(b"\n", 1)
    return line.decode(errors="replace").rstrip("\r")


def capture(feed):
    """Watch the hand until Enter is pressed."""
    feed.begin()
    try:
        ask("Recording. Do the gesture, hold your hand still, then press Enter.")
    finally:
        frames = feed.end()
    return frames


def watch():
    """Show the camera and the hand points until the window is closed."""
    root = preview.window()
    try:
        feed = preview.Feed(Tracker())
    except BaseException:
        root.destroy()
        raise
    print("Showing the camera. Close the window, or press Ctrl+C here, to stop.")
    try:
        preview.show(root, feed)
    finally:
        feed.close()


def record():
    """Ask for each gesture in turn and save them. What was saved before stays for the ones you skip."""
    try:
        recorded = load()
    except jarvis.JarvisError:
        recorded = {}
    print("Starting the camera...")
    try:
        root = preview.window()                      # shows what the camera sees while you record
    except jarvis.JarvisError as e:
        root = None
        print(f"(Recording without the camera window. {e})")
    try:
        feed = preview.Feed(Tracker())
    except BaseException:
        if root:
            root.destroy()
        raise
    try:
        if root:
            print("A window shows the camera and your hand. Click back on this terminal before pressing Enter.")
            new = preview.show(root, feed, lambda: ask_each(feed, recorded))
        else:
            new = ask_each(feed, recorded)
    finally:
        feed.close()
    save(new)
    print(f"\nSaved {len(new)} gestures. In web.py's page, tick Gestures. Run this again to change them."
          if new else "\nNo gestures saved.")


def ask_each(feed, recorded):
    print("\nSit as you normally would, with your gesture hand in view of the camera, and use your other hand for Enter.\n"
          "A gesture can be a short movement (a swipe, a pinch opening) or a pose you hold.")
    new = {}
    for number, (name, label) in enumerate(NAMES.items(), 1):
        while True:
            kept = " (keeps the old one)" if name in recorded else ""
            answer = ask(f"\n{number}/{len(NAMES)} {label.upper()}: press Enter to start, "
                           f"or type s to skip{kept}. ").strip().lower()
            if answer == "s":
                if name in recorded:
                    twin = alike(recorded[name], new)
                    if twin:
                        print(f"Not kept: the old one is too like your new {NAMES[twin]} gesture.")
                    else:
                        new[name] = recorded[name]
                break
            frames, problem = trim(capture(feed))
            if not problem:
                twin = alike(frames, new)
                problem = twin and f"That is too like your {NAMES[twin]} gesture. Make them more different."
            if problem:
                print(problem)
                continue
            start = frames[0][0]
            new[name] = [(t - start, points) for t, points in frames]
            print("Got it.")
            break
    return new


# ---------------------------------------------------------------- watching, for web.py

class Watcher:
    """Runs the camera in the background and calls `hit(name)` for each gesture, until stopped."""

    def __init__(self, hit, failed, wanted):
        recorded = load()
        if not recorded:
            raise jarvis.JarvisError("No gestures are recorded yet. Run: python setup.py --gestures")
        self.recognizer = Recognizer(recorded)
        self.tracker = Tracker()
        self.hit, self.failed, self.wanted = hit, failed, wanted
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.stopped.is_set() and self.wanted():
                name = self.recognizer.feed(*self.tracker.read())
                if name:
                    self.hit(name)
        except Exception as e:
            self.failed(f"Gestures stopped: {jarvis.one_line(e, 200)}")
        finally:
            self.tracker.close()

    def running(self):
        return self.thread.is_alive() and not self.stopped.is_set()

    def stop(self):
        self.stopped.set()
        self.thread.join(5)
