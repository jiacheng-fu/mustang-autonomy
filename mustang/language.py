"""From a typed instruction to places on the floor.

Two models, both run locally. A small language model turns "go to the mug, then park by the
shoe" into an ordered list of things to visit. An open-vocabulary detector then finds each
thing in a camera frame from its name alone, with no training on these objects.

Both come from the `transformers` package, which is not in requirements.txt: only command.py
needs it. `pip install transformers scipy`; the models download on first use (about 7 GB).
"""
import json
import re

import cv2
import numpy as np

# On 30 test instructions (tests/commands.json): this model gets 27, the 1.5B one 25, the 0.5B one
# 20, and split() below, which uses no model, 11.
PARSER = "Qwen/Qwen2.5-3B-Instruct"
DETECTOR = "google/owlv2-base-patch16-ensemble"

SYSTEM = """You turn an instruction for a small toy car into the list of objects it must drive to.
Reply with a JSON array of short object names, in the order the car should visit them, and nothing else.
Rules:
- Use a plain name a camera could recognise. "the thing you drink coffee from" becomes "coffee mug".
- Keep colours and other distinguishing words: "the red box" stays "red box".
- Drop articles and verbs. Never include the car itself.
- If an object is visited twice, list it twice.
- If the instruction names no object, reply [].

Instruction: go to the mug, then the shoe
["mug", "shoe"]
Instruction: Drive over to the blue bottle. After that visit the tennis ball and come back to the bottle.
["blue bottle", "tennis ball", "blue bottle"]
Instruction: before you go to the book, stop at the banana
["banana", "book"]
Instruction: do a little dance
[]"""


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split(text):
    """The fallback parser: no model, just the order things are mentioned in.

    It handles "go to the mug, then the shoe". It does not understand "before", "the thing you
    drink from" or anything else that needs the sentence understood.
    """
    text = re.sub(r"[.!?]", ",", text.lower())
    parts = re.split(r",|\bthen\b|\band\b|\bafter that\b|\bnext\b|\bfinally\b", text)
    out = []
    for part in parts:
        part = re.sub(r"\b(please|go|drive|head|move|roll|over|to|towards|toward|visit|stop|park|at|by|"
                      r"next|near|the|a|an|come|back|return|first|now)\b", " ", part)
        part = " ".join(part.split())
        if part:
            out.append(part)
    return out


class Parser:
    """A small instruction-following language model that lists the objects to visit."""

    def __init__(self, model=PARSER, dev=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.dev = torch, dev or device()
        self.tok = AutoTokenizer.from_pretrained(model)
        half = self.dev != "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.float16 if half else torch.float32).to(self.dev).eval()

    def __call__(self, text):
        """Ordered object names; none if the model replied with something other than a list."""
        chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Instruction: {text}"}]
        ids = self.tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.dev)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=80, do_sample=False)
        reply = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return read_list(reply)


def read_list(reply):
    """The names in a reply. A reply with no list of names in it (the model chatting back to a
    question, say) means there is nothing to drive to."""
    found = re.search(r"\[.*?\]", reply, re.S)
    try:
        items = json.loads(found.group(0)) if found else []
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        return []
    return [" ".join(i.lower().split()) for i in items if i.strip()]


def brighten(frame, level=110.0):
    """The camera exposes for the window, so the floor comes out nearly black. Lift it for the detector."""
    gain = min(8.0, level / max(float(frame.mean()), 1.0))
    return np.clip(frame.astype(np.float32) * max(gain, 1.0), 0, 255).astype(np.uint8)


class Finder:
    """Open-vocabulary object detection: boxes for things named in words."""

    def __init__(self, model=DETECTOR, dev=None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch, self.dev = torch, dev or device()
        self.proc = Owlv2Processor.from_pretrained(model)
        self.model = Owlv2ForObjectDetection.from_pretrained(model).to(self.dev).eval()

    def boxes(self, frame, names, threshold=0.05):
        """Every box over the threshold: (name, score, x0, y0, x1, y1) in frame pixels, best first."""
        from PIL import Image
        h, w = frame.shape[:2]
        image = Image.fromarray(cv2.cvtColor(brighten(frame), cv2.COLOR_BGR2RGB))
        names = list(dict.fromkeys(names))
        inputs = self.proc(text=[[f"a photo of a {n}" for n in names]], images=image, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.model(**inputs)
        # The image is padded to a square before the network sees it, and boxes come back as
        # fractions of that square.
        side = max(h, w)
        scores = out.logits[0].sigmoid()                      # [boxes, names]
        cx, cy, bw, bh = (out.pred_boxes[0] * side).unbind(1)
        found = []
        for k, name in enumerate(names):
            for i in (scores[:, k] > threshold).nonzero()[:, 0].tolist():
                x0, y0 = float(cx[i] - bw[i] / 2), float(cy[i] - bh[i] / 2)
                x1, y1 = float(cx[i] + bw[i] / 2), float(cy[i] + bh[i] / 2)
                found.append((name, float(scores[i, k]), max(x0, 0.0), max(y0, 0.0), min(x1, w - 1.0), min(y1, h - 1.0)))
        return sorted(found, key=lambda f: -f[1])

    def find(self, frame, names, car=None, car_len=75.0, largest=0.25, threshold=0.05):
        """The best box for each name: {name: (x, y, radius, score)} in frame pixels.

        car: (x, y) of the car, whose own box is never an answer. Boxes over `largest` of the
        frame are dropped: the detector likes to call the whole floor one object. A name with
        nothing over the threshold is left out.
        """
        h, w = frame.shape[:2]
        best = {}
        for name, score, x0, y0, x1, y1 in self.boxes(frame, names, threshold):
            if name in best or (x1 - x0) * (y1 - y0) > largest * w * h:
                continue
            if car is not None and x0 - car_len / 2 < car[0] < x1 + car_len / 2 and \
                    y0 - car_len / 2 < car[1] < y1 + car_len / 2:
                continue
            best[name] = ((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2, score)
        return best


def draw(frame, found, order=()):
    """The frame, brightened, with each found object circled and numbered in visiting order."""
    img = brighten(frame)
    for name, (x, y, r, score) in found.items():
        steps = [str(i + 1) for i, n in enumerate(order) if n == name]
        label = f"{'/'.join(steps) + '. ' if steps else ''}{name} {score:.2f}"
        cv2.circle(img, (int(x), int(y)), int(r), (0, 255, 255), 2)
        at = (max(int(x - r), 5), max(int(y - r - 8), 22))   # keep the label on the picture
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img
