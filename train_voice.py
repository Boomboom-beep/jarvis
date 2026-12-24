"""Teach Jarvis's speech recognition your voice. Everything stays on this computer.

    python train_voice.py record     read sentences aloud (you can stop and carry on later)
    python train_voice.py train      fine-tune the speech model on them (pip install -r requirements-train.txt)
    python train_voice.py forget     go back to the ordinary speech model

The trained model is only used if it makes fewer mistakes than the ordinary one on recordings it did not learn from.
"""
import argparse
import random
import re
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import jarvis

CLIPS = jarvis.VOICE_DIR / "voice-clips"
ENOUGH = 20                      # fewer recordings than this teach nothing worth having
SENTENCES = """Hey Jarvis, what time is it?
Hey Jarvis, what's the weather gonna be like tomorrow?
I wanna know what's in my downloads folder.
Lemme see the files in this folder.
I gotta check how much disk space is left.
Can you search the web for the latest news?
Show me how much memory is being used.
I'm kinda curious what's running right now.
Dunno, maybe try that again.
No thanks, that's all.
Stop listening.
Never mind, I'll do it myself.
What did you just say?
Could you explain that a bit more?
Make a new folder called projects.
Find every Python file in my home directory.
Which version of Python have I got installed?
Look up today's football results.
Open the readme and tell me what it says.
How long has this computer been switched on?
Y'know, I ain't sure that's right.
Whatcha reckon we should do next?
Gimme a quick summary of that.
We're gonna need a bigger hard drive.
I shoulda saved that before closing it.
Tell me a joke about computers.
What's the date a week from Friday?
Count the lines in the log file.
Is the server still running on port eight thousand?
Read me the first three results.
Kill the process that's using all the memory.
Update the list of packages, then tell me what changed.
What's my IP address?
Play it again, a little slower.
Yeah, go ahead and run it.
Nah, don't bother with that one.
Set a reminder to water the plants.
The quick brown fox jumps over the lazy dog.
She sells seashells by the seashore.
Thanks a lot, that's everything for today."""


def saved_clips():
    """(recording, what was said) for every finished recording."""
    return [(path, path.with_suffix(".txt").read_text(encoding="utf-8").strip())
            for path in sorted(CLIPS.glob("*.wav")) if path.with_suffix(".txt").is_file()]


def write_wav(path, audio):
    import numpy as np
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(jarvis.SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def read_wav(path):
    import numpy as np
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768


def record(args):
    sentences = SENTENCES.splitlines()
    if args.sentences:          # your own lines: names, places and words it keeps getting wrong
        sentences = [line.strip() for line in Path(args.sentences).read_text(encoding="utf-8").splitlines()
                     if line.strip()]
    CLIPS.mkdir(parents=True, exist_ok=True)
    done = {said for _, said in saved_clips()}
    todo = [s for s in sentences if s not in done]
    number = max((int(p.stem) for p in CLIPS.glob("*.wav") if p.stem.isdigit()), default=0)
    print(f"{len(todo)} sentences to read. Say them the way you normally talk. {ENOUGH} are enough to start, "
          "more is better.")
    for index, sentence in enumerate(todo, 1):
        while True:
            print(f"\n[{index}/{len(todo)}]  {sentence}")
            choice = input("Press Enter and read it (s skips, q quits): ").strip().lower()
            if choice in ("s", "q"):
                break
            audio = jarvis.record()
            seconds = len(audio) / jarvis.SAMPLE_RATE
            if not 0.5 <= seconds <= 29 or abs(audio).max() < 0.01:
                print("That was silent, too short or too long. Try again.")
                continue
            if input("Press Enter to keep it, r to redo: ").strip().lower() == "r":
                continue
            number += 1
            write_wav(CLIPS / f"{number:04}.wav", audio)
            (CLIPS / f"{number:04}.txt").write_text(sentence, encoding="utf-8")
            break
        if choice == "q":
            break
    print(f"\n{len(saved_clips())} recordings are in {CLIPS}")


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))


def mistakes(folder, clips):
    """How many words a model (a name or a folder) gets wrong, listening the way Jarvis does."""
    from faster_whisper import WhisperModel
    model = WhisperModel(folder, device="cpu", compute_type="int8")
    wrong = 0
    for path, said in clips:
        segments, _ = model.transcribe(read_wav(path), vad_filter=True, initial_prompt=jarvis.speech_hint())
        want, got = words(said), words(" ".join(s.text for s in segments))
        row = list(range(len(got) + 1))              # edit distance, in words
        for i, a in enumerate(want, 1):
            previous, row[0] = row[0], i
            for j, b in enumerate(got, 1):
                previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (a != b))
        wrong += row[-1]
    return wrong


def fine_tune(name, clips, epochs, device, folder):
    """Train on the recordings and save the result in `folder`, in the usual Hugging Face layout."""
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(name)
    model = WhisperForConditionalGeneration.from_pretrained(name).to(device)
    if not name.endswith(".en"):
        processor.tokenizer.set_prefix_tokens(language="english", task="transcribe")
    data = []
    for path, said in clips:
        tokens = processor.tokenizer(said).input_ids
        if tokens[0] == model.config.decoder_start_token_id:
            tokens = tokens[1:]                      # the model adds it itself
        data.append((read_wav(path), tokens))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.01)
    model.train()
    noise = np.random.default_rng(0)
    for epoch in range(epochs):
        random.Random(epoch).shuffle(data)
        total, batches = 0.0, 0
        for start in range(0, len(data), 4):
            batch = data[start:start + 4]
            # A little change in volume and some hiss each time, so it learns the voice, not the recording.
            audio = [a * noise.uniform(0.7, 1.3) + noise.normal(0, 0.003, len(a)) for a, _ in batch]
            features = processor.feature_extractor(audio, sampling_rate=jarvis.SAMPLE_RATE,
                                                   return_tensors="pt").input_features.to(device)
            longest = max(len(t) for _, t in batch)
            labels = torch.tensor([t + [-100] * (longest - len(t)) for _, t in batch], device=device)
            loss = model(input_features=features, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            total, batches = total + loss.item(), batches + 1
        print(f"  pass {epoch + 1} of {epochs}: loss {total / batches:.3f}")
    model.cpu().save_pretrained(folder)
    processor.tokenizer.save_pretrained(folder)
    processor.feature_extractor.save_pretrained(folder)


def spare(suffix):
    return jarvis.MY_VOICE.with_name(f"my-voice.{suffix}")


def install(model):
    """Put a newly trained model in place. The one in use is only removed once the new one is complete."""
    new, old = spare("new"), spare("old")
    shutil.rmtree(new, ignore_errors=True)
    shutil.move(model, new)                  # may be a slow copy, so nothing else is touched yet
    if jarvis.MY_VOICE.exists():
        shutil.rmtree(old, ignore_errors=True)
        jarvis.MY_VOICE.rename(old)
    new.rename(jarvis.MY_VOICE)
    shutil.rmtree(old, ignore_errors=True)


def train(args):
    name = jarvis.WHISPER_MODEL
    if not re.fullmatch(r"(tiny|base|small|medium)(\.en)?", name):
        return f"Training works with tiny, base, small or medium, not JARVIS_WHISPER_MODEL={name}."
    clips = saved_clips()
    if len(clips) < ENOUGH:
        return f"There are {len(clips)} recordings and {ENOUGH} are needed. Run: python train_voice.py record"
    try:
        import torch
        import transformers  # noqa: F401
        from ctranslate2.converters import TransformersConverter
    except ImportError as e:
        return f"Training needs more packages: {e}. Run: pip install -r requirements-train.txt"
    test = clips[4::5]                                # never trained on
    learn = [clip for clip in clips if clip not in test]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device.replace("auto", "cpu")
    print(f"Training {name} on {len(learn)} recordings ({len(test)} kept back to test it), using the {device}.")
    with tempfile.TemporaryDirectory() as temp:
        trained, converted = str(Path(temp) / "trained"), str(Path(temp) / "converted")
        try:
            fine_tune(f"openai/whisper-{name}", learn, args.epochs, device, trained)
        except torch.cuda.OutOfMemoryError:
            return "The graphics card is full. Stop llama-server first, or add --device cpu."
        copy = [f for f in ("tokenizer.json", "preprocessor_config.json") if (Path(trained) / f).is_file()]
        TransformersConverter(trained, copy_files=copy).convert(converted, quantization="int8")
        print("Testing...")
        before, after = mistakes(name, test), mistakes(converted, test)
        total = sum(len(words(said)) for _, said in test)
        print(f"Wrong words on the recordings kept back, out of {total}: {before} before, {after} after.")
        if after >= before:
            return "No better than before, so nothing was changed. More recordings may help."
        install(converted)
    print("Done. Jarvis uses your voice model from the next start.")


def forget(args):
    for folder in (jarvis.MY_VOICE, spare("new"), spare("old")):
        shutil.rmtree(folder, ignore_errors=True)
    print(f"Using the ordinary speech model again. Your recordings are still in {CLIPS}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Teach Jarvis's speech recognition your voice.")
    commands = ap.add_subparsers(required=True)
    sub = commands.add_parser("record", help="read sentences aloud")
    sub.add_argument("--sentences", help="a text file with your own sentences, one per line")
    sub.set_defaults(run=record)
    sub = commands.add_parser("train", help="fine-tune the speech model on your recordings")
    sub.add_argument("--epochs", type=int, default=4, help="passes over the recordings (default 4)")
    sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sub.set_defaults(run=train)
    commands.add_parser("forget", help="go back to the ordinary speech model").set_defaults(run=forget)
    args = ap.parse_args(argv)
    try:
        return args.run(args)
    except jarvis.JarvisError as e:
        return f"Error: {e}"
    except (KeyboardInterrupt, EOFError):
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
