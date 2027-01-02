"""A window with the webcam and what MediaPipe sees: the 21 points of your hand and their coordinates."""
import gc
import signal
import threading
import time

import jarvis

WIDTH = 640                  # the picture is shown no wider than this
NAMES = ["wrist"] + [f"{finger} {joint}" for finger, joints in (
    ("thumb", ("base", "knuckle", "joint", "tip")), ("index", ("knuckle", "middle", "end", "tip")),
    ("middle", ("knuckle", "middle", "end", "tip")), ("ring", ("knuckle", "middle", "end", "tip")),
    ("little", ("knuckle", "middle", "end", "tip"))) for joint in joints]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


class Feed:
    """Reads the camera the whole time, so the window stays live and a recording is a stretch of what it reads."""

    def __init__(self, tracker):
        self.tracker, self.latest, self.frames, self.problem = tracker, None, None, None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.stopped.is_set():
                frame = self.tracker.read()
                self.latest = self.tracker.picture, self.tracker.found, time.monotonic()
                frames = self.frames
                if frames is not None:
                    frames.append(frame)
        except Exception as e:
            self.problem = e

    def check(self):
        if self.problem:
            raise jarvis.JarvisError(str(self.problem))

    def begin(self):
        self.check()
        self.frames = []

    def end(self):
        frames, self.frames = self.frames, None
        self.check()
        return frames

    def close(self):
        self.stopped.set()
        self.thread.join(5)
        self.tracker.close()


def window():
    """A new Tk window, or an error saying why there can be none."""
    try:
        import tkinter
    except ImportError:
        raise jarvis.JarvisError("No tkinter. Arch/CachyOS: sudo pacman -S tk. Debian/Ubuntu: sudo apt install "
                                 "python3-tk.") from None
    try:
        return tkinter.Tk()
    except tkinter.TclError as e:
        raise jarvis.JarvisError(f"Cannot open a window: {e}") from None


def show(root, feed, work=None):
    """Keep the window up to date until it is closed or Ctrl+C is pressed. With `work`, a function that talks to you in
    the terminal, run that meanwhile, close when it is done and return what it returned."""
    result, interrupted = {}, []

    def run():
        try:
            result["value"] = work()
        except BaseException as e:
            result["error"] = e
    worker = threading.Thread(target=run, daemon=True) if work else None
    # Tk would only print a Ctrl+C raised inside it, so note it and leave the loop ourselves.
    old = signal.signal(signal.SIGINT, lambda number, frame: interrupted.append(True))
    try:
        view = View(root, feed)
        if worker:
            worker.start()

        def tick():
            if interrupted or (worker and not worker.is_alive()):
                return root.destroy()
            view.update()
            root.after(30, tick)
        tick()
        root.mainloop()
        view = tick = root = None
        gc.collect()                              # Tk's things must be freed here, not by the other thread
        while worker and worker.is_alive() and not interrupted:      # window closed: carry on in the terminal
            worker.join(0.2)
    finally:
        signal.signal(signal.SIGINT, old)
    if interrupted:
        raise KeyboardInterrupt
    if "error" in result:
        raise result["error"]
    return result.get("value")


class View:
    """The picture, mirrored like a mirror, with the points drawn where MediaPipe puts them, and the list of them."""

    def __init__(self, root, feed):
        import tkinter
        self.tk, self.root, self.feed = tkinter, root, feed
        self.shown, self.photo, self.times = None, None, []
        root.title("Jarvis camera")
        self.canvas = tkinter.Canvas(root, width=WIDTH, height=WIDTH * 3 // 4, highlightthickness=0, bg="black")
        self.canvas.pack(side="left")
        side = tkinter.Frame(root, padx=10, pady=8)
        side.pack(side="left", fill="y")
        self.status = tkinter.Label(side, justify="left", anchor="w", width=30, text="Starting the camera...")
        self.status.pack(anchor="w")
        self.table = tkinter.Label(side, justify="left", anchor="nw", font="TkFixedFont")
        self.table.pack(anchor="w")

    def update(self):
        if self.feed.problem:
            self.status.config(text=f"Camera stopped: {self.feed.problem}", wraplength=240)
            return
        latest = self.feed.latest
        if latest is None or latest[2] == self.shown:
            return
        picture, found, self.shown = latest
        import cv2
        height, width = picture.shape[:2]
        if width > WIDTH:
            width, height = WIDTH, round(height * WIDTH / width)
        image = cv2.cvtColor(cv2.flip(cv2.resize(picture, (width, height)), 1), cv2.COLOR_BGR2RGB)
        self.photo = self.tk.PhotoImage(master=self.root, format="PPM",
                                        data=b"P6 %d %d 255\n" % (width, height) + image.tobytes())
        self.canvas.config(width=width, height=height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        # Pixels of the picture as shown: 0, 0 is its top left corner.
        points = [(round((1 - x) * width), round(y * height)) for x, y in found] if found else []
        for a, b in BONES if points else []:
            self.canvas.create_line(*points[a], *points[b], fill="#00e676", width=2)
        for number, (x, y) in enumerate(points):
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#ff5252", outline="white")
            self.canvas.create_text(x + 6, y - 7, text=str(number), fill="yellow", anchor="w")
        if self.feed.frames is not None:
            self.canvas.create_text(10, 10, text="RECORDING", fill="#ff5252", anchor="nw",
                                    font=("TkDefaultFont", 16, "bold"))
        self.times = [t for t in self.times if self.shown - t < 1] + [self.shown]
        self.status.config(text=f"{'Hand seen' if points else 'NO HAND SEEN'}\n{width} x {height} pixels, "
                                f"{len(self.times)} a second\n")
        self.table.config(text="\n".join(
            [f"{'':2} {'point':14} {'x':>4} {'y':>4}"]
            + [f"{n:2} {name:14} {points[n][0]:4} {points[n][1]:4}" if points else f"{n:2} {name:14}    -    -"
               for n, name in enumerate(NAMES)]))
