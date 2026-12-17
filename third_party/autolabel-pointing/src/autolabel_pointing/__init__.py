"""Gemini pointing at a subtask's target the way a deployed high-level policy would: the three cameras at one
instant, the target named by class ("the plastic bottle"), a point and box per camera back.

With a reference frame, the same three cameras later (the object in the gripper for a pick, in the container for a
place) are shown too, so that among several like objects Gemini picks the one the demonstration uses; the answer is
still a point and box in the first three images. The key is GEMINI_API_KEY.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

MODEL = "gemini-3.8-flash"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MIN_INTERVAL_S = 6.0  # between requests: well inside a free-tier per-minute limit
MAX_RETRIES = 5


class Gemini:
    def __init__(self, model: str = MODEL):
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise SystemExit("GEMINI_API_KEY is not set: put a Gemini API key in it, in the shell or in .env")
        self.model, self._last = model, 0.0
        self.last_usage = {}

    def ask(self, image: np.ndarray | list[np.ndarray | str], prompt: str, schema: dict | None = None,
            timeout: float = 120, config: dict | None = None, temperature: float = 0.0,
            max_retries: int = MAX_RETRIES):
        """One request; a list may mix images and caption strings, sent in order before the prompt."""
        parts = []
        for im in image if isinstance(image, list) else [image]:
            if isinstance(im, str):
                parts.append(dict(text=im))
                continue
            ok, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            parts.append(dict(inline_data=dict(mime_type="image/jpeg", data=base64.b64encode(jpg.tobytes()).decode())))
        body = json.dumps(dict(
            contents=[dict(parts=parts + [dict(text=prompt)])],
            generationConfig=dict(responseMimeType="application/json", temperature=temperature,
                                  **({"responseSchema": schema} if schema else {}), **(config or {})),
        )).encode()
        last = None
        for attempt in range(max_retries):
            wait = MIN_INTERVAL_S - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            req = urllib.request.Request(API.format(model=self.model), data=body, method="POST",
                                         headers={"x-goog-api-key": self.key, "Content-Type": "application/json"})
            try:
                resp = json.load(urllib.request.urlopen(req, timeout=timeout))
                self.last_usage = resp.get("usageMetadata", {})
                text = "".join(p.get("text", "") for p in resp["candidates"][0]["content"]["parts"])
                return json.loads(text)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503):  # rate limit / overload: back off and retry
                    last = f"{e.code} {json.loads(e.read() or b'{}').get('error', {}).get('status')}"
                    time.sleep(min(120, 15 * 2 ** attempt))
                    continue
                raise RuntimeError(f"Gemini {e.code}: {e.read()[:300]!r}")
            except (KeyError, json.JSONDecodeError) as e:
                last = f"unparseable response ({e}): {locals().get('text', '')[:300]!r}"
                if attempt == max_retries - 1:
                    raise RuntimeError(f"Gemini {self.model}: {last}")
        raise RuntimeError(f"Gemini {self.model}: retries exhausted (last: {last})")


CAMS = ("image_0", "image_2", "image_1")  # bench_annotate's EXT + (WRIST,), the order Gemini sees them in
NAMES = {"image_0": "right base camera", "image_2": "left base camera", "image_1": "wrist camera"}

PROMPT = """The images above are three synchronised views from a mobile robot with one arm: its right and left base
cameras, which look forward across the floor, and the camera on its wrist, which looks down past the gripper.
The robot is about to {command}. In each image, point to {what}.
For each image give "visible" (whether {what} can be seen in that image), and when it is visible a "point" [y, x] on
it and its "box_2d" [ymin, xmin, ymax, xmax], both normalised to 0-1000 over that image (empty lists when it is
not visible)."""
REF_PROMPT = """Images 1-3 are three synchronised views from a mobile robot with one arm, at one instant: its right and
left base cameras, which look forward across the floor, and the camera on its wrist, which looks down past the gripper.
Images 4-6 are the same three cameras a little later, {later}.
The robot is about to {command}. In each of images 1-3, point to {what}: the one that {which} in images 4-6.
For each of images 1-3 give "visible" (whether it can be seen in that image), and when it is visible a "point" [y, x] on
it and its "box_2d" [ymin, xmin, ymax, xmax], both normalised to 0-1000 over that image (empty lists when it is
not visible)."""
REF_WORDS = {"pick": ("after the gripper has picked the object up", "the gripper holds"),
             "place": ("just after the gripper has let the object go", "the object goes into")}
SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "image": {"type": "INTEGER"}, "visible": {"type": "BOOLEAN"},
    "point": {"type": "ARRAY", "items": {"type": "NUMBER"}},
    "box_2d": {"type": "ARRAY", "items": {"type": "NUMBER"}}}, "required": ["image", "visible", "point", "box_2d"]}}


def ask_frames(frames: dict, command: str, what: str, subtask: str = "pick", later: dict | None = None,
               thinking: bool = True) -> tuple[dict, dict]:
    """Gemini's answer per camera for one synchronised BGR frame per camera (keyed as CAMS): {"point": [x, y], "box":
    [x0, y0, x1, y1]} as fractions of the image (x across, y down), or None where it says the target is not visible.
    With `later`, the same cameras after the subtask, to pick out the demonstration's object. Also the token usage."""
    parts = [p for i, c in enumerate(CAMS) for p in (f"Image {i + 1}: {NAMES[c]}", frames[c])]
    prompt = PROMPT.format(command=command, what=what)
    if later is not None:
        parts += [p for i, c in enumerate(CAMS) for p in (f"Image {i + 4}: {NAMES[c]}, later", later[c])]
        when, which = REF_WORDS[subtask]
        prompt = REF_PROMPT.format(later=when, command=command, what=what, which=which)
    gem = Gemini(MODEL)
    by_img = {r.get("image"): r for r in gem.ask(parts, prompt, SCHEMA, timeout=300,
                                              config=None if thinking else {"thinkingConfig": {"thinkingBudget": 0}})}
    out = {}
    for i, c in enumerate(CAMS):
        r = by_img.get(i + 1) or {}
        p, b = r.get("point") or [], r.get("box_2d") or []
        out[c] = dict(point=[p[1] / 1000, p[0] / 1000], box=[b[1] / 1000, b[0] / 1000, b[3] / 1000, b[2] / 1000]) \
            if r.get("visible") and len(p) == 2 and len(b) == 4 else None
    return out, gem.last_usage


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def draw(rgb: np.ndarray, answer: dict | None, label: str) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    if answer is not None:
        x0, y0, x1, y1 = (round(v * s) for v, s in zip(answer["box"], (w, h, w, h)))
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (255, 0, 255), 3)
        cv2.circle(bgr, (round(answer["point"][0] * w), round(answer["point"][1] * h)), 6, (0, 255, 0), -1)
    cv2.putText(bgr, label if answer else f"{label}: not visible", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)
    return bgr


def sheet(frames: dict[str, np.ndarray], answer: dict) -> np.ndarray:
    """The RGB frames side by side (right, left, wrist) as BGR, each camera's box and point drawn."""
    views = [draw(frames[c], answer[c], NAMES[c]) for c in ("image_0", "image_2", "image_1")]
    height = max(v.shape[0] for v in views)
    return np.hstack([cv2.copyMakeBorder(v, 0, height - v.shape[0], 0, 0, cv2.BORDER_CONSTANT) for v in views])
