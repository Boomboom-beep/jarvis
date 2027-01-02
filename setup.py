#!/usr/bin/env python3
"""Saves the command that starts llama-server, so that jarvis.py and web.py can start and stop it for you.

    python setup.py            set or change the command
    python setup.py --remove   forget it; you start llama-server yourself again
    python setup.py --gestures record the hand gestures for pictures on the web page
    python setup.py --remove-gestures
    python setup.py --camera   show the webcam with the hand points MediaPipe finds, and their coordinates
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import gestures
import launcher


def read_command():
    """One command, which may be pasted over several lines ending in \\ (or ^ on Windows)."""
    mark = "^" if os.name == "nt" else "\\"
    parts = [input("> ").strip()]
    while parts[0].startswith("#"):              # a comment pasted along with the command
        parts = [input("> ").strip()]
    while parts[-1].endswith(mark):
        parts[-1] = parts[-1][:-1].strip()
        parts.append(input("  ").strip())
    return " ".join(filter(None, parts)).rstrip("& ")


def ask(saved):
    print("Paste the command that starts llama-server (the one you would type in a terminal).")
    if saved:
        print(f"Press Enter to keep: {saved['command']}")
    while True:
        command = read_command() or (saved or {}).get("command", "")
        if re.search(r"(jarvis|web)\.py|jarvis-local", command):
            print("That starts Jarvis too, so it would start itself again. Give only the llama-server command.")
        elif re.fullmatch(r"cd [^;&|]+", command):
            print("That only changes folder. Paste the llama-server command; the folder is asked next.")
        elif command:
            break
    usual = (saved or {}).get("folder") or os.getcwd()
    print("Which folder should it run in? (the one you normally run it from)")
    while True:
        folder = Path(os.path.expanduser(input(f"[{usual}] > ").strip().strip("'\"") or usual)).resolve()
        if folder.is_dir():
            return {"command": command, "folder": str(folder)}
        print("There is no such folder.")


def record_gestures():
    try:
        gestures.record()
    except (KeyboardInterrupt, EOFError):
        print("\nGestures unchanged.")
        return 130
    except launcher.jarvis.JarvisError as e:
        print(f"Error: {e}")
        return 1
    return 0


def show_camera():
    try:
        gestures.watch()
    except KeyboardInterrupt:
        print()
    except launcher.jarvis.JarvisError as e:
        print(f"Error: {e}")
        return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Let Jarvis start llama-server for you.")
    ap.add_argument("--remove", action="store_true", help="forget the saved command")
    ap.add_argument("--gestures", action="store_true", help="only record hand gestures")
    ap.add_argument("--remove-gestures", action="store_true", help="forget the recorded gestures")
    ap.add_argument("--camera", action="store_true", help="show what the camera and hand tracking see")
    args = ap.parse_args(argv)
    if args.camera:
        return show_camera()
    if args.gestures:
        return record_gestures()
    if args.remove_gestures:
        gestures.CONFIG.unlink(missing_ok=True)
        print("Gestures forgotten.")
        return 0
    if args.remove:
        launcher.CONFIG.unlink(missing_ok=True)
        print("Removed. Start llama-server yourself before Jarvis.")
        return 0
    try:
        try:
            saved = launcher.load()
        except launcher.jarvis.JarvisError:
            saved = None                                     # a damaged file is simply replaced
        new = ask(saved)
    except (KeyboardInterrupt, EOFError):
        print("\nNothing changed.")
        return 130
    launcher.CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(launcher.CONFIG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=2)
    print(f"Saved to {launcher.CONFIG}. jarvis.py and web.py now start llama-server and stop it when you quit.")
    try:
        answer = input("\nRecord hand gestures for the pictures now? [y/N] ")
    except (KeyboardInterrupt, EOFError):
        print()
        return 0
    if answer.strip().lower() in ("y", "yes"):
        return record_gestures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
