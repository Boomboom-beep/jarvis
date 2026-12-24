"""Teach Jarvis's speech recognition your voice. Everything stays on this computer.

    python train_voice.py record     read sentences aloud (you can stop and carry on later)
    python train_voice.py train      fine-tune the speech model on them (pip install -r requirements-train.txt)
    python train_voice.py forget     go back to the ordinary speech model

`train --dataset` also learns from a downloaded set of recordings, for example of British English.

The trained model is only used if it makes fewer mistakes than the ordinary one on recordings it did not learn from.
"""
import argparse
import csv
import random
import re
import shutil
import sys
import tarfile
import tempfile
import wave
import zipfile
import zlib
from pathlib import Path

import jarvis

CLIPS = jarvis.VOICE_DIR / "voice-clips"
ENOUGH = 20                      # fewer recordings than this teach nothing worth having
AUDIO = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus")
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


def load(path):
    """A recording in any usual format, as the speech model takes it."""
    from faster_whisper.audio import decode_audio
    return decode_audio(str(path), sampling_rate=jarvis.SAMPLE_RATE)


def unpack(archive, folder):
    try:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)                   # zipfile keeps every file inside the folder
        elif tarfile.is_tarfile(archive):
            with tarfile.open(archive) as t:
                t.extractall(folder, filter="data")    # refuses files that would land outside it
        else:
            raise jarvis.JarvisError(f"{archive} is not a folder, a .zip or a .tar.gz, or is not fully downloaded.")
    except (EOFError, OSError, RuntimeError, zipfile.BadZipFile, tarfile.TarError, zlib.error) as e:
        # EOFError, a half-downloaded .tar.gz, would otherwise look like Ctrl+D and end without a word
        raise jarvis.JarvisError(f"Cannot unpack {archive.name}: {e}") from None


def dataset_clips(folder):
    """(recording, what is said) for a downloaded dataset: listed in .tsv or .csv tables (Mozilla Common Voice,
    OpenSLR and the like), or with a .txt of the same name next to each recording."""
    recordings = [p for p in folder.rglob("*") if p.suffix.lower() in AUDIO]
    names = {}
    for path in recordings:
        for key in (path.name, path.stem):
            names[key] = None if key in names else path        # None: more than one file is called this
    found = {}                                 # recording -> (whether a text column named it, the text or None)
    tables = [p for p in folder.rglob("*") if p.suffix.lower() in (".tsv", ".csv")]
    checked = {p.parent for p in tables if p.name == "validated.tsv"}       # Common Voice: skip the unchecked lists
    for table in sorted(tables):
        if table.parent in checked and table.name != "validated.tsv":
            continue
        try:
            for path, named, said in table_rows(table, names):
                old = found.get(path)
                if old is None or named > old[0]:
                    found[path] = named, said
                elif named == old[0] and said != old[1]:
                    found[path] = named, None          # the tables disagree: leave it out rather than guess
        except csv.Error as e:
            raise jarvis.JarvisError(f"Cannot read {table.name}: {e}") from None
    found = {path: said for path, (_, said) in found.items() if said is not None}
    for path in recordings:
        if path not in found and path.with_suffix(".txt").is_file():
            found[path] = path.with_suffix(".txt").read_text(encoding="utf-8-sig", errors="replace")
    clips = []
    for path, said in sorted(found.items()):
        said = " ".join(said.split())
        if said:
            clips.append((path, said.capitalize() if said.isupper() else said))    # or it learns to SHOUT
    return clips


def table_rows(table, names):
    """(recording, whether the text came from a column named for it, text) for each row that has both."""
    with open(table, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = (csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if table.suffix.lower() == ".tsv"
                else csv.reader(f, skipinitialspace=True))
        column = file = None
        for number, row in enumerate(rows):
            if number == 0:
                heads = [cell.strip().lower() for cell in row]
                column = next((heads.index(h) for h in ("sentence", "text", "transcript", "transcription")
                               if h in heads), None)
                file = next((heads.index(h) for h in ("path", "file", "filename", "file_name", "audio", "wav")
                             if h in heads), None)
                if column is not None or file is not None:
                    continue
            # The column named for files, or else cells with an audio ending first: a number in another column
            # must not be taken for a recording called that.
            cells = ([file] if file is not None and file < len(row) else
                     sorted(range(len(row)), key=lambda i: Path(row[i].strip()).suffix.lower() not in AUDIO))
            for index in cells:
                path = find_recording(table.parent, row[index].strip(), names)
                if path:
                    named = column is not None and column < len(row)
                    others = [c for i, c in enumerate(row) if i != index and " " in c.strip()]
                    said = row[column] if named else max(others, key=len, default="")
                    if said.strip() and "\n" not in said.strip():    # a line break: a stray quote took in more rows
                        yield path, named, said
                    break


def find_recording(folder, cell, names):
    """The recording a table cell names, with or without its ending, or None."""
    cell = cell.replace("\\", "/")
    if not cell or len(cell.encode()) > 200 or "\0" in cell:
        return None
    inside = not Path(cell).anchor and ".." not in Path(cell).parts     # a table must not name files elsewhere
    for place in (folder, folder / "clips", folder / "wavs") if inside else ():
        for ending in ("",) + AUDIO:
            path = place / (cell + ending)
            if path.suffix.lower() in AUDIO and path.is_file():
                return path
    return names.get(Path(cell).name)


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
        segments, _ = model.transcribe(load(path), vad_filter=True, initial_prompt=jarvis.speech_hint())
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
        if len(tokens) <= model.config.max_target_positions:
            data.append((path, tokens))
    unusable = set()                                 # damaged, silent or longer than the model hears at once
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.01)
    model.train()
    noise = np.random.default_rng(0)
    for epoch in range(epochs):
        random.Random(epoch).shuffle(data)
        total, batches = 0.0, 0
        for start in range(0, len(data), 4):
            batch, audio = [], []                    # read as needed: a dataset may not fit in memory
            for path, tokens in data[start:start + 4]:
                try:
                    a = load(path)
                except Exception:
                    a = []
                if not 0 < len(a) <= 30 * jarvis.SAMPLE_RATE:
                    unusable.add(path)
                    continue
                batch.append((path, tokens))
                # A little change in volume and some hiss each time, so it learns the voice, not the recording.
                audio.append(a * noise.uniform(0.7, 1.3) + noise.normal(0, 0.003, len(a)))
            if not batch:
                continue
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
        print(f"  pass {epoch + 1} of {epochs}: loss {total / max(batches, 1):.3f}")
    if unusable:
        print(f"Left out {len(unusable)} recordings that could not be read or are over 30 seconds.")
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
    try:
        load(clips[0][0])                             # or every recording would be silently left out
    except Exception as e:
        return f"Cannot read your recordings: {e}. Run: pip install -r requirements.txt"
    test = clips[4::5]                                # never trained on
    learn = [clip for clip in clips if clip not in test]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device.replace("auto", "cpu")
    # Next to the model, not in /tmp, which is often too small for a dataset.
    with tempfile.TemporaryDirectory(dir=jarvis.VOICE_DIR) as temp:
        trained, converted = str(Path(temp) / "trained"), str(Path(temp) / "converted")
        extra = []
        if args.dataset:
            source = Path(args.dataset).expanduser()
            if source.is_file():
                print(f"Unpacking {source.name}...")
                unpack(source, Path(temp) / "dataset")
                source = Path(temp) / "dataset"
            elif not source.is_dir():
                return f"There is no {source}."
            extra = dataset_clips(source)
            if not extra:
                return "Found no recordings with their text in that dataset (see README.md for what it may look like)."
            print(f"Found {len(extra)} recordings in the dataset; using {min(len(extra), args.limit)} of them.")
            random.Random(0).shuffle(extra)
            extra = extra[:args.limit]
        if device == "cpu" and len(learn) + len(extra) > 100:
            print("On the processor this will take hours. A smaller --limit is quicker.")
        print(f"Training {name} on {len(learn)} of your recordings" + (f" and {len(extra)} from the dataset" if extra else "")
              + f", using the {device}. {len(test)} more of yours are kept back to test it.")
        if extra:
            learn = learn * max(1, len(extra) // (3 * len(learn))) + extra      # so yours are not drowned out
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


def positive(text):
    if int(text) < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return int(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Teach Jarvis's speech recognition your voice.")
    commands = ap.add_subparsers(required=True)
    sub = commands.add_parser("record", help="read sentences aloud")
    sub.add_argument("--sentences", help="a text file with your own sentences, one per line")
    sub.set_defaults(run=record)
    sub = commands.add_parser("train", help="fine-tune the speech model on your recordings")
    sub.add_argument("--epochs", type=int, default=4, help="passes over the recordings (default 4)")
    sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    sub.add_argument("--dataset", help="also learn from a downloaded dataset: a folder, .zip or .tar.gz")
    sub.add_argument("--limit", type=positive, default=500, help="how many dataset recordings to use (default 500)")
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
