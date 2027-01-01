"""Fetches a picture to go with an answer, only when it helps: of someone or something you asked about (from Wikipedia),
or the main picture of a news article Jarvis read. JARVIS_IMAGES=off turns it off.
"""
import json
import re
import socketserver
import string
import threading
import urllib.parse
import urllib.request

import jarvis

MAX_BYTES = 8_000_000
DEADLINE = 20                    # seconds for one download, however slowly it trickles in
AGENT = {"User-Agent": "Jarvis/1.0 (personal assistant on the user's computer)"}
# Only messages like these are worth asking the model about.
MAYBE = re.compile(r"\b((?:who|what|where)(?:['\u2019]s|['\u2019]re| is| was| are| were)|(?:tell me|what|how) about|pictures?|photos?"
                   r"|images?|look(?:s|ed)? like|show me|describe|heard of|do you know|(?:info|information|facts?) (?:on|about)"
                   r"|history of|visit(?:ing)?|(?:going|trip) to)\b", re.I)
ASKED = re.compile(r"\b(pictures?|photos?|images?|look(?:s|ed)? like)\b", re.I)          # you asked to see it
SUBJECT = """Decide whether a photo would help with the user's latest message. It usually does when the message is about
something you can see: a particular named person, a place or landmark, an animal or plant, a building, vehicle, gadget,
food, artwork or other physical thing, whether they ask what or who it is, ask about it, or plan to visit it.
Reply with only its name, as an encyclopedia would title it, using earlier messages to work out "he", "she" or "it".
Otherwise (files, commands, sums, word meanings, ideas, advice, weather, their own things, private people such as
friends or family) reply NONE."""
EXAMPLES = [("who is Marie Curie?", "Marie Curie"), ("show me the files here", "NONE"),
            ("what does a red panda look like?", "Red panda"), ("who is my sister's boss?", "NONE"),
            ("tell me about the Eiffel Tower", "Eiffel Tower"), ("tell me about recursion", "NONE"),
            ("what is an axolotl?", "Axolotl"), ("what is 12 times 8?", "NONE"),
            ("I'm going to Kyoto next week", "Kyoto"), ("what's the weather in Leeds?", "NONE"),
            ("do you know about the Concorde?", "Concorde"), ("what is my IP address?", "NONE")]


def subject(text, earlier):
    """What a picture should show for this message, or None."""
    if not MAYBE.search(text):
        return None
    messages = [{"role": "system", "content": SUBJECT}]
    for example, name in EXAMPLES:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": name}]
    ask = "".join(f"Earlier message: {jarvis.one_line(line, 300)}\n" for line in earlier[-3:]) + text
    reply = jarvis.chat_request(messages + [{"role": "user", "content": ask}], think=False, temperature=0, max_tokens=20)
    name = jarvis.one_line(reply.get("content", "").strip().strip("\"'."), 100)
    return None if not name or name.upper().startswith("NONE") else name


class Public(urllib.request.BaseHandler):
    """Sends every request, redirects included, through jarvis.Gate, which refuses local and private addresses."""
    handler_order = 50

    def __init__(self, gate):
        self.gate = gate

    def http_open(self, request):
        request.set_proxy(self.gate, "http")          # and on to the usual handler, which opens it

    https_open = http_open


class WebOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, address):
        if not address.lower().startswith(("http://", "https://")):
            return None
        return super().redirect_request(request, fp, code, message, headers, address)


def fetch(address):
    got = {}

    def work():
        try:
            got["data"] = download(address)
        except Exception as e:
            got["error"] = e
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(DEADLINE)
    if "data" in got:
        return got["data"]
    raise got.get("error") or ValueError("took too long")


def download(address):
    if not address.lower().startswith(("http://", "https://")):
        raise ValueError("not a web address")
    address = urllib.parse.quote(address, safe=string.punctuation)      # sites leave spaces and accents in; urllib refuses
    gate = socketserver.ThreadingTCPServer(("127.0.0.1", 0), jarvis.Gate)
    gate.daemon_threads = True
    gate.handle_error = lambda *_: None
    threading.Thread(target=gate.serve_forever, daemon=True).start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), WebOnly(),
                                             Public(f"127.0.0.1:{gate.server_address[1]}"))
        with opener.open(urllib.request.Request(address, headers=AGENT), timeout=10) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("too large")
        return data
    finally:
        gate.shutdown()
        gate.server_close()


def kind(data):
    """The picture's type from its first bytes, or None. What the site calls it is not trusted."""
    for start, name in ((b"\xff\xd8\xff", "jpeg"), (b"\x89PNG\r\n\x1a\n", "png"), (b"GIF8", "gif")):
        if data.startswith(start):
            return name
    return "webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else None


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - {"the", "a", "an", "of"}


def wikipedia(name):
    """(picture address, article title, article address) for the article about `name`, or None."""
    query = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrsearch": name, "gsrlimit": 1,
        "prop": "pageimages|info", "piprop": "thumbnail", "pithumbsize": 640, "inprop": "url"})
    found = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + query))
    for page in found.get("query", {}).get("pages", {}).values():
        # The closest article must be about what was asked for, not merely mention it.
        if words(name) and words(name) <= words(page.get("title", "")) and page.get("thumbnail"):
            return page["thumbnail"]["source"], page["title"], page["fullurl"]
    return None


def show(address, title, source):
    data = fetch(address)
    name = kind(data)
    if not name:
        return False
    jarvis.show_picture(data, name, jarvis.one_line(title, 150), source)
    return True


def illustrate(text, earlier, article, recent=None):
    """Show one picture for the answer just given, if one helps. `article` is (picture, title, address, is_article) from
    a page that was read, or None. `recent` is the latest messages when the answer came from the web. A picture is a
    bonus: nothing here may spoil the answer."""
    if not jarvis.IMAGES:
        return
    try:
        if article and (article[3] or ASKED.search(text)):          # a front page's picture is only a logo
            if show(*article[:3]):
                return
        if not jarvis.SEARCH:                  # nothing you ask about leaves this computer
            return
        name = subject(text, earlier)
        # The model names the subject from memory, which may not be who the web answer is about.
        if not name or (recent is not None and not words(name) <= words(" ".join([text, *recent]))):
            return
        found = wikipedia(name)
        if not (found and show(*found)) and ASKED.search(text):
            jarvis.say(f"(No picture of {name} found on Wikipedia.)")
    except Exception as e:
        if ASKED.search(text):
            jarvis.say(f"(Could not fetch a picture: {jarvis.one_line(e, 150)})")
