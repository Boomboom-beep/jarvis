"""Lets Jarvis see: Florence-2 turns a picture into text, which the language model then answers from.

It runs on this computer. The model downloads once, on first use.
"""
import io
import os

import jarvis

MODEL = os.environ.get("JARVIS_VISION_MODEL", "florence-community/Florence-2-base-ft")
# The processor by default: llama-server usually needs the whole graphics card. JARVIS_VISION_DEVICE=cuda uses it.
DEVICE = os.environ.get("JARVIS_VISION_DEVICE", "cpu")
MAX_TEXT = 4000                  # characters of writing read from one picture
_loaded = None


def load():
    global _loaded
    try:
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
    except ImportError:
        raise jarvis.JarvisError("Looking at pictures is not set up. Run: pip install -r requirements-vision.txt") from None
    if _loaded is None:
        jarvis.say(f"Loading the vision model '{MODEL}'...")
        try:
            processor = AutoProcessor.from_pretrained(MODEL)
            model = Florence2ForConditionalGeneration.from_pretrained(
                MODEL, dtype=torch.float16 if DEVICE.startswith("cuda") else torch.float32).to(DEVICE).eval()
        except Exception as e:
            raise jarvis.JarvisError(f"Could not load the vision model: {jarvis.one_line(e, 200)}") from None
        _loaded = processor, model
    return _loaded


def open_picture(source):
    """`source` is a file name or the bytes of a file. Turned the right way up, with see-through parts made white."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise jarvis.JarvisError("Looking at pictures is not set up. Run: pip install -r requirements-vision.txt") from None
    try:
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(source) if isinstance(source, bytes) else source))
        if picture.mode.startswith("I"):                    # 16-bit scans would otherwise come out blank
            picture = picture.convert("I").point(lambda v: v / 256).convert("L")
        picture = picture.convert("RGBA")
        picture.thumbnail((3000, 3000))                     # the model looks at 768 by 768; this saves memory
        return Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    except Exception as e:
        raise jarvis.JarvisError(f"Could not open that picture: {jarvis.one_line(e, 200)}") from None


def run(task, picture):
    import torch
    processor, model = load()
    inputs = processor(text=task, images=picture, return_tensors="pt").to(model.device, model.dtype)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=1024, num_beams=3)
    text = processor.batch_decode(ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(text, task=task, image_size=picture.size)[task].strip()


def describe(source):
    """What is in the picture, and any writing in it."""
    picture = open_picture(source)
    load()
    try:
        description = run("<MORE_DETAILED_CAPTION>", picture)
        writing = run("<OCR>", picture)
    except Exception as e:
        raise jarvis.JarvisError(f"Could not look at that picture: {jarvis.one_line(e, 200)}") from None
    return f"Description: {description}\nWriting in the picture: {writing[:MAX_TEXT] or '(none found)'}"
