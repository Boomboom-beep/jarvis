# Jarvis

A terminal assistant you can type or talk to. The model runs on your computer: **Ternary Bonsai 2.5 27B (PTQ1_0)** served
by `llama-server` from [PrismML's fork of llama.cpp](https://github.com/PrismML-Eng/llama.cpp), so there is no
subscription. The model has one function (tool calling); web search needs none (see below):

| Function | What it does |
| --- | --- |
| `run_command` | Proposes a command as a string. You see it, and it runs only if you type `yes` (human in the loop). |

## Setup

1. **llama-server and the model.** You need PrismML's fork: the model card says standard
   llama.cpp rejects PTQ1_0 (support there was still incomplete in December 2026).

   **Get the fork**, either way:

   - Ready-made: download the file for your system from the
     [releases page](https://github.com/PrismML-Eng/llama.cpp/releases) and unpack it. For an NVIDIA card take a
     `cuda` one (on Windows also the matching `cudart` zip, unpacked into the same folder).
   - Build it (NVIDIA; use `-DGGML_VULKAN=ON` for other cards, neither on macOS):

     ```bash
     git clone https://github.com/PrismML-Eng/llama.cpp
     cd llama.cpp
     cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
     cmake --build build --config Release -j      # llama-server ends up in build/bin
     ```

   **Download the model** (about 6 GB; `hf` comes with `pip install huggingface_hub`):

   ```bash
   hf download prism-ml/Ternary-Bonsai-2.5-27B-gguf Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --local-dir .
   ```

   **Start the server** and leave it running (in the folder with the model; on Windows use `llama-server.exe` and put it
   all on one line):

   ```bash
   llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
     --host 127.0.0.1 --port 8080 \
     --jinja --reasoning-format deepseek \
     -ngl 99 -fa on -c 16384 -np 1 \
     --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0
   ```

   | Flag | What it does |
   | --- | --- |
   | `--jinja` | Uses the model's chat template; needed for `run_command`. |
   | `--reasoning-format deepseek` | Keeps any thinking apart from the answer. |
   | `-ngl 99` | Puts the model on the graphics card. Use `-ngl 0` for CPU only (slow). |
   | `-fa on` | Flash attention: less memory, faster. |
   | `-c 16384` | How much conversation fits. Lower it to `8192` if you run out of memory. |
   | `-np 1` | One user at a time, which saves graphics memory. |
   | `--temp` to `--min-p` | The model card's settings for use without thinking. |

   The model card also suggests `--presence-penalty 1.5`; it is left out here because commands repeat names and flags.
   Expect to need roughly 8 GB of graphics memory at this context size. On Apple Silicon the model card recommends the
   PQ2_0 file instead of PTQ1_0.

2. **Jarvis** (in this folder). The voice needs Python 3.10 to 3.13, **not 3.14**. If `python3 --version` says 3.14,
   use [uv](https://docs.astral.sh/uv/) instead of the three commands below:
   `uv venv --python 3.13 && source .venv/bin/activate && uv pip install -r requirements.txt`

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
   pip install -r requirements.txt
   ```

   Linux also needs the audio libraries: `sudo pacman -S portaudio` (Arch, CachyOS) or
   `sudo apt install libportaudio2` (Debian, Ubuntu).

3. **Let Jarvis start the server for you** (optional).

   ```bash
   python setup.py
   ```

   Paste your `llama-server` command and the folder you run it from. From then on `jarvis.py` and `web.py` start it,
   wait for the model to load, and shut it down when you quit (Ctrl+C, closing the terminal, or `kill`). If a server
   is already running they use it and leave it alone. Its messages go to `~/.cache/jarvis/llama-server.log`.
   `python setup.py` changes the command, `python setup.py --remove` forgets it. The command is saved in
   `~/.config/jarvis/llama.json` and run as you typed it. If Jarvis is force-closed (`kill -9`) or crashes, the server is
   ended at once. A command that detaches the server (`setsid`, `docker run -d`, `systemctl`) is out of reach.

4. **Try it.**

   ```bash
   python jarvis.py "say hello"
   ```

## Web page

With `llama-server` running, start this instead of `jarvis.py`:

```bash
python web.py                     # opens the page in your browser
python web.py --no-open           # only print the address
python web.py --port 9000         # default is 8765 (llama-server's own page is on 8080)
```

Type in the box, or press **Mic**, talk, and press it again. Tick **Read aloud** for the Lewis voice. Each command is
shown with **Run** and **Refuse** buttons (and **Stop all** when there are several steps); nothing runs until you click
**Run**, and speech cannot click it. **Stop command** ends a command that is running. Close with Ctrl+C in the terminal.

- The page only answers on this computer, and only with the secret key in the address that `web.py` prints (new each
  start). Do not share that address or put the page behind a public proxy: whoever has it can run commands as you.
- Commands cannot be typed into, so ones that ask for a password or a "y/n" fail or stop. Use the terminal for those.
- One conversation at a time. **New chat** forgets it.

## Terminal

```bash
python jarvis.py                  # type, or press Enter on an empty line to talk
python jarvis.py --speak          # answers are read aloud
python jarvis.py --wake           # hands-free: say "hey Jarvis"
python jarvis.py "my question"    # ask once and exit
```

| Setting | Default | What it does |
| --- | --- | --- |
| `JARVIS_SERVER` | `http://127.0.0.1:8080` | Where `llama-server` listens. |
| `JARVIS_SEARCH` | on | `off` turns web search off. |
| `JARVIS_PAGES` | on | `off` stops Jarvis opening web pages. |
| `JARVIS_THINK` | off | `1` lets the model think before commands and chat: slower, possibly more accurate. |
| `JARVIS_VOICE` | `bm_lewis` | Another Kokoro voice, such as `bm_george` or `af_heart`. |
| `JARVIS_WHISPER_MODEL` | `small.en` | Speech recognition; `base.en` is faster but gets more words wrong, `small` handles other languages. |
| `JARVIS_SLANG` | on | `off` writes "gonna" as "going to". |

## Wake word

Tick **Wake word** in the page, or type `/wake` in the terminal (or start with `--wake`). Then say "Hey Jarvis, what
time is it?" in one go, or say "Hey Jarvis", wait for **Listening...**, and ask within 8 seconds. Answers are read
aloud. Untick the box, or press **Esc** in the terminal, to turn it off.

After an answer, Jarvis keeps listening for a follow-up, with no "Hey Jarvis" needed. It stops when you say something
like "no thanks", "that's all", "never mind", "stop" or "goodbye", or say nothing for 8 seconds.

- The sound stays on this computer: faster-whisper checks what it hears and forgets anything not said to Jarvis.
- Jarvis does not listen while it is thinking or talking.
- Commands are never approved by voice. You still click **Run** or type `yes`.
- A television or another person saying "hey Jarvis" also counts, and web searches need no approval.

When answers are read aloud, the voice starts as soon as the first 5 words have arrived, and continues sentence by
sentence. The text appears word by word in time with the voice (the timing is estimated). **Esc** stops the voice
and shows the rest at once.

## Your voice and your slang

Jarvis writes down casual speech as you say it ("gonna", "wanna", "kinda", "lemme", "dunno"). Set `JARVIS_SLANG=off`
to get "going to" and "want to" instead.

To make it recognise **your** voice better, train the speech model on recordings of you:

```
python train_voice.py record                  # read sentences aloud; 20 or more
pip install -r requirements-train.txt         # large: PyTorch and Transformers, only needed for training
python train_voice.py train
```

- Restart Jarvis afterwards. The trained model is only kept if it gets fewer words wrong than the ordinary one on
  recordings it did not learn from. With few recordings the gain may be small or none.
- `python train_voice.py record --sentences mine.txt` records your own lines, for names and words it gets wrong.
- Recordings and the model stay in `~/.cache/jarvis`; nothing is uploaded. Training downloads the starting model once.
- `python train_voice.py train --dataset british.zip` also learns from a downloaded dataset (folder, `.zip` or
  `.tar.gz`), such as British English recordings. It needs `.tsv`/`.csv` tables listing each recording and its text
  (Mozilla Common Voice and the OpenSLR 83 British dialects set are laid out this way), or a `.txt` of the same name beside each recording. It
  uses 500 of them unless you set `--limit`. You still need your own 20 recordings, and only those decide whether the
  new model is kept. Common Voice mixes accents, and Jarvis does not filter it by accent.
- It uses an NVIDIA card if PyTorch finds one (stop llama-server first if it is full), otherwise the processor. On a slow
  processor it can take an hour or more.
- `python train_voice.py forget` goes back to the ordinary model.

Answers are read by Kokoro's Lewis voice. The first one downloads it (about 350 MB), and the first spoken question
downloads the speech recognition model (about 500 MB). Esc stops the voice; Ctrl+C quits Jarvis. Jarvis remembers the conversation until you close it.

Thinking is switched off in each request unless `JARVIS_THINK=1`. Any `<think>` text that still arrives is removed
before Jarvis reads commands, steps or answers. The model is whatever `llama-server` loaded.

## Pictures

Jarvis can look at a picture: [Florence-2](https://huggingface.co/florence-community/Florence-2-base-ft) describes it and
reads any writing in it, and the language model answers from that text.

```bash
pip install -r requirements-vision.txt        # large: PyTorch and Transformers
```

- Terminal: `/look photo.jpg what is this?`, or drag a picture into the terminal and press Enter.
- Web page: press **Picture**, drag a file onto the page, or paste a screenshot, type a question and press **Send**.
- The first picture downloads the model. It runs on this computer; the picture is not sent anywhere else.
- Follow-up questions work from the latest picture's description, so detail it left out is lost. Florence-2 can be wrong,
  especially with small writing. It reads English best.
- Writing in a picture could try to give orders, so it is only shown to requests that cannot run commands.
- `JARVIS_VISION_DEVICE=cuda` uses the graphics card (usually full with llama-server running).
  `JARVIS_VISION_MODEL=florence-community/Florence-2-large-ft` is more accurate and slower.

## Formatting

Answers can use Markdown. The web page shows bold, italics, lists, headings, code and links; the terminal shows bold,
italics and code (set `NO_COLOR=1` for plain text). The voice does not read the marks out.

## Pictures with answers

When it helps, Jarvis shows a picture with its answer:

- You ask about something you can see, such as a named person, place, animal or object ("who is Ada Lovelace?",
  "what is an axolotl?", "I'm going to Kyoto"):
  the picture from the matching Wikipedia article. No match, no picture, so it does not guess with someone else's face.
- News, or a link to an article: the article's own main picture.

The web page shows it in the chat; the terminal saves it in `~/.cache/jarvis` (latest only) and prints where. The name
you ask about is sent to Wikipedia, and pictures are downloaded from the site that has them (local and private
addresses are refused). `JARVIS_IMAGES=off` turns this off; `JARVIS_SEARCH=off` turns off the Wikipedia ones. Article pictures need Playwright (see below).

## Hand gestures for pictures

On the web page you can zoom in and out and move to the next or previous picture with your hand in front of the camera.

```bash
pip install -r requirements-gestures.txt
python setup.py --gestures
```

For each of the four, press Enter, do your gesture, hold still, and press Enter again. Keep your gesture hand in view
and use the other for the keyboard. A gesture can be a short movement (a swipe, a pinch opening) or a pose you hold.
Then tick **Gestures** on the page; the camera is on only while it is ticked and the page is open.

- A gesture opens the latest picture full size. Zooming out of the whole picture closes it. The buttons, arrow keys and
  `+` / `-` do the same.
- After a gesture, lower your hand or hold it still before the next. For two seconds only the same one counts again, so
  that moving your hand back is not taken for the opposite.
- Only the positions of points on your hand are saved (`~/.config/jarvis/gestures.json`), never camera pictures.
- `python setup.py --camera` opens a window with the webcam, the 21 points MediaPipe finds on your hand and their
  pixel coordinates (0, 0 is the top left; the picture is mirrored). The same window is shown while you record. It needs
  tkinter (`sudo pacman -S tk` on CachyOS). Close web.py's Gestures box first: one program can use the camera.
- `JARVIS_CAMERA=1` uses a second camera. `python setup.py --remove-gestures` forgets the gestures.

## Chat or command

Jarvis first asks the model whether your message needs a command. If not, it just talks. This adds a short delay, and it
is sometimes wrong: refuse the command, or say "run a command to ..." to force one.

A vague request ("sort it out") should get a question back, not a command. Jarvis is given the current date and time,
and the list of commands run or refused, so it does not have to guess them.

## Web search

Ask something that needs the web ("search for ...", today's news, the weather in a town) and Jarvis searches with
[ddgs](https://pypi.org/project/ddgs/), a free library that asks public search engines, with no key. Jarvis
uses all of them except Bing itself.
DuckDuckGo and Yahoo are used, although much of what they return comes from Bing. It works in the
terminal and on the web page. Run `pip install -r requirements.txt` again to install it.

- It searches without asking first, and shows the words it searched for and up to three sources. **The search words go to
  outside search engines**, so set `JARVIS_SEARCH=off` if you do not want that. They are written from your messages only,
  not from files or command output.
- Jarvis reads the first two results in full (see below) and uses short snippets for the rest.
- The free engines sometimes refuse or return nothing. Jarvis retries once.

## Reading web pages

Paste a link ("summarise https://...") and Jarvis opens it in a hidden Chromium with
[Playwright](https://playwright.dev/python/) and answers from the page. After installing the requirements, download the
browser once (about 150 MB or more):

```bash
playwright install chromium
```

On Debian or Ubuntu, `sudo playwright install-deps chromium` adds any missing system libraries. Playwright does not
officially support Arch or CachyOS; if the browser will not start there, install the libraries it names with `pacman`.

- It only reads: it never clicks, types, logs in or downloads. Page text goes to a request that cannot run commands.
- Addresses on this computer and private network addresses are refused, including through redirects: the hidden browser
  connects through a small filter inside Jarvis (so it ignores a system proxy). A device on your network that has a
  public IPv6 address is not caught.
- If the browser's sandbox cannot start on your system, pages are read without it and Jarvis warns you. Set
  `JARVIS_PAGES=off` if you would rather not.
- The web page's **Stop command** button does not stop a page being read.
- Opening a page shows your IP address to that site and runs its scripts in the hidden browser, as visiting it would.
  `JARVIS_PAGES=off` turns this off.
- A request to do something with a link ("download", "save it to a file") is treated as a command request instead.
  Only the first two links are read.
- Long pages are cut, and sites that block automated browsers or need a login cannot be read.

## Commands and searches together

Ask for both in one request, in either order, and Jarvis lists the steps and works through them:

- "run uname -r and then search for news about that kernel": the command's output is used to write the search. Because
  that could put something private into it, **you see the search and approve it** before it is sent.
- "search for the latest Node version and save it to version.txt": one short value is taken from the search answer, shown
  to you, and given to the command. It is not carried into later
  requests. If a search is skipped or fails, the command after it is still offered, with a warning that nothing was
  looked up.

**Be careful with the second kind.** A web page can lie, and could try to slip something harmful into that value. The
value is cut to one short line and the command is marked as using web text, but your approval is the real protection.

You do not need to run `date` first: Jarvis already puts today's date and time into searches. A follow-up in a later
message still cannot build a command from earlier output, and links are not chained this way.

## Several commands in a row

Ask for more than one thing ("make a folder called work, go into it and list it") and Jarvis lists the steps, then
asks you about each command. Type `yes` to run it, `stop` to cancel the rest, or anything else to skip just that one.
A `cd` carries over to the next command (not in PowerShell). The summary at the end comes from the real exit codes.

## Safety

- A local model makes mistakes. Read each command before you type `yes`.
- Every command is approved separately. A refused command is never run, and the model is told so. For a single
  request it then answers in words; with several steps it moves on to the next one.
- Commands with hidden characters are refused. Speech never counts as `yes`.
- **Text in files and command output is not obeyed** (prompt injection). The model that can run commands never sees
  command output. A second request, with no function, turns the output into the spoken answer, so a file saying "ignore
  your instructions" cannot lead to a command. That answer can still be wrong or misled, so trust the output on screen.
- The one exception is a single request that asks for a search and then a command (see "Commands and searches together").
- The price: Jarvis cannot build a new command from what an earlier one printed ("do what notes.txt says", "delete
  the biggest file you just listed"), or retry by itself after an error. Name the file or command yourself.
