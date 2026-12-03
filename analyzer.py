"""
Offline video analyzer that suggests the best frames for a YouTube thumbnail.

Pipeline:
  1. Learn a "style profile" from the example thumbnails in ./references
     (how many people, how big the faces are, where they sit, lighting, color).
  2. Sample frames across the whole video, split over several CPU cores.
  3. Score each frame: match to your style, faces, eyes open, face sharpness,
     overall sharpness, lighting, contrast, color, composition.
  4. Reject bad frames (blurry, too dark/bright, fades and transitions).
  5. Pick the top N frames from different moments of the video.
  6. Refine each pick (sharpest frame nearby) and export it as a 1280x720 JPG.

Add or remove images in ./references to change the style it looks for.
"""

import glob
import math
import multiprocessing as mp
import os
import queue as queue_mod
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

ANALYSIS_WIDTH = 480          # frames are downscaled to this width for scoring
MAX_SAMPLES = 600             # upper bound on frames we score
MIN_STEP_SEC = 0.5            # never sample more often than this
OUT_W, OUT_H = 1280, 720      # YouTube thumbnail size
MAX_WORKERS = 12              # CPU processes used for scanning
FACE_SCALE = 1.15             # detector scale step (bigger = faster, tested on references)
FACE_NEIGHBORS = 5
FACE_MIN_FRAC = 0.10          # ignore faces smaller than 10% of frame height (useless in thumbnails)
PARALLEL_MIN_SAMPLES = 60     # below this, scanning in one process is faster
DECODE_THREADS_PER_WORKER = 2
PREVIEW_EVERY = 5            # send a live preview frame every N samples per worker
PREVIEW_KEEP = 16             # how many live previews the UI can show

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "references")
REF_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# Rule-of-thirds intersections plus the centre (normalised x, y)
_ANCHORS = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3), (0.5, 0.4)]

_local = threading.local()


def _cascade(name):
    """Per-thread detector: OpenCV cascades are not safe to share between threads."""
    cache = getattr(_local, "cascades", None)
    if cache is None:
        cache = _local.cascades = {}
    c = cache.get(name)
    if c is None:
        c = cache[name] = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return c


# --------------------------------------------------------------------------- #
# Per-frame measurements
# --------------------------------------------------------------------------- #
def _resize(frame, width=ANALYSIS_WIDTH):
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def _sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _colorfulness(bgr):
    b, g, r = cv2.split(bgr.astype(np.float32))
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def _boxes(found):
    return [tuple(int(v) for v in f) for f in found] if len(found) else []


def _overlap(a, b):
    """Intersection over the smaller box (catches a box nested in another)."""
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / float(min(aw * ah, bw * bh))


def _detect_faces(eq):
    """Frontal + side-view faces (both directions). Returns (x, y, w, h, kind)."""
    h, w = eq.shape[:2]
    side = max(20, int(min(h, w) * FACE_MIN_FRAC))
    opts = dict(scaleFactor=FACE_SCALE, minNeighbors=FACE_NEIGHBORS, minSize=(side, side))
    found = [f + ("front",) for f in _boxes(_cascade("haarcascade_frontalface_default.xml")
                                            .detectMultiScale(eq, **opts))]
    prof = _cascade("haarcascade_profileface.xml")
    found += [f + ("side",) for f in _boxes(prof.detectMultiScale(eq, **opts))]
    for x, y, fw, fh in _boxes(prof.detectMultiScale(cv2.flip(eq, 1), **opts)):
        found.append((w - x - fw, y, fw, fh, "side"))
    # Prefer frontal detections, then bigger faces; drop duplicates of the same face
    found.sort(key=lambda f: (f[4] != "front", -f[2] * f[3]))
    kept = []
    for f in found:
        if all(_overlap(f, k) < 0.3 for k in kept):
            kept.append(f)
    return kept


def _eyes_score(eq, face):
    """1.0 = both eyes found, 0.65 = one, 0.3 = none (possible blink). None for side faces."""
    x, y, fw, fh, kind = face
    if kind != "front":
        return None
    roi = eq[y + fh // 8: y + fh * 5 // 8, x: x + fw]
    m = max(8, fw // 8)
    n = len(_cascade("haarcascade_eye_tree_eyeglasses.xml").detectMultiScale(roi, 1.1, 4, minSize=(m, m)))
    return 1.0 if n >= 2 else (0.65 if n == 1 else 0.3)


def _subject_point(gray, faces):
    """Where the main subject is: centre of the faces, else the centre of edge energy."""
    h, w = gray.shape[:2]
    if faces:
        x0 = min(f[0] for f in faces)
        x1 = max(f[0] + f[2] for f in faces)
        x, y, fw, fh = faces[0][:4]
        return (x0 + x1) / 2 / w, (y + fh / 2) / h
    edges = cv2.Canny(gray, 80, 160).astype(np.float32)
    total = edges.sum()
    if total < 1:
        return 0.5, 0.5
    ys, xs = np.indices(edges.shape)
    return float((xs * edges).sum() / total / w), float((ys * edges).sum() / total / h)


def _composition(px, py):
    d = min(math.hypot(px - ax, py - ay) for ax, ay in _ANCHORS)
    return max(0.0, 1.0 - d / 0.35)


def _histogram(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def measure_frame(frame):
    small = _resize(frame)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    h, w = gray.shape[:2]
    faces = _detect_faces(eq)
    main = max(faces, key=lambda f: f[2] * f[3]) if faces else None
    if main:
        x, y, fw, fh = main[:4]
        pad = fw // 10
        face_roi = gray[max(0, y - pad): y + fh + pad, max(0, x - pad): x + fw + pad]
        face_sharp = math.log1p(_sharpness(face_roi))
        eyes = _eyes_score(eq, main)
        face_cx, face_cy = (x + fw / 2) / w, (y + fh / 2) / h
    else:
        face_sharp, eyes = 0.0, None
    px, py = _subject_point(gray, faces)
    if not main:
        face_cx, face_cy = px, py
    return {
        "sharpness": _sharpness(gray),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "colorfulness": _colorfulness(small),
        "faces": len(faces),
        "face_area": (main[2] * main[3]) / float(w * h) if main else 0.0,
        "face_cx": face_cx,
        "face_cy": face_cy,
        "face_sharp": face_sharp,
        "eyes": eyes,
        "subject": (px, py),
        "composition": _composition(px, py),
        "hist": _histogram(small),
        "tiny": _tiny(gray),
    }


def _tiny(gray):
    """32x18 normalised thumbnail used to tell poses/shots apart."""
    v = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


# --------------------------------------------------------------------------- #
# Style profile learned from ./references
# --------------------------------------------------------------------------- #
# Minimum spread per feature, so a handful of references doesn't make the match too strict
_REF_FLOOR = np.array([0.20, 0.04, 0.12, 0.08, 0.08, 0.08, 0.12])
_ref_cache = {"key": None, "profile": None}


def _feature_vec(m):
    return np.array([
        min(m["faces"], 3) / 3.0,
        math.sqrt(m["face_area"]),
        m["face_cx"],
        m["face_cy"],
        m["brightness"] / 255.0,
        m["contrast"] / 128.0,
        min(m["colorfulness"], 120.0) / 120.0,
    ])


def reference_paths(ref_dir=REF_DIR):
    if not os.path.isdir(ref_dir):
        return []
    return sorted(p for p in glob.glob(os.path.join(ref_dir, "*"))
                  if os.path.splitext(p)[1].lower() in REF_EXTS)


def load_style_profile(ref_dir=REF_DIR):
    """Measure every reference image once (cached until the folder changes)."""
    paths = reference_paths(ref_dir)
    key = tuple((p, os.path.getmtime(p)) for p in paths)
    if key == _ref_cache["key"]:
        return _ref_cache["profile"]
    vecs, areas = [], []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        m = measure_frame(img)
        vecs.append(_feature_vec(m))
        if m["face_area"] > 0:
            areas.append(m["face_area"])
    profile = None
    if vecs:
        v = np.array(vecs)
        profile = {
            "vecs": v,
            "std": np.maximum(v.std(axis=0), _REF_FLOOR),
            "count": len(vecs),
            "ideal_face_area": float(np.median(areas)) if areas else 0.035,
        }
    _ref_cache.update(key=key, profile=profile)
    return profile


def _style_match(m, profile):
    d = (profile["vecs"] - _feature_vec(m)) / profile["std"]
    dist = np.sqrt((d ** 2).mean(axis=1)).min()   # distance to the closest reference
    return float(math.exp(-0.5 * dist * dist))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
BASE_WEIGHTS = {
    "style": 0.22,        # looks like your reference thumbnails
    "face": 0.16,         # people visible, face size close to your style
    "face_sharp": 0.14,   # the face itself is crisp (no motion blur)
    "eyes": 0.10,         # eyes open, not mid-blink
    "sharpness": 0.10,
    "exposure": 0.08,
    "contrast": 0.06,
    "color": 0.07,
    "composition": 0.07,
}


def _rank_normalise(values):
    """Map values to 0..1 by their rank inside this video (robust to outliers)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        return np.ones_like(arr)
    return arr.argsort().argsort() / (len(arr) - 1)


def _exposure_score(brightness):
    return float(max(0.0, 1.0 - abs(brightness - 125) / 110))


def _face_score(m, ideal_area):
    if m["faces"] == 0:
        return 0.0
    r = math.log(max(m["face_area"], 1e-4) / ideal_area)
    size = math.exp(-r * r / (2 * 0.7 ** 2))
    crowd_penalty = 0.15 if m["faces"] > 4 else 0.0
    return max(0.0, 0.4 + 0.6 * size - crowd_penalty)


def score_samples(samples, profile):
    sharp_n = _rank_normalise([math.log1p(s["sharpness"]) for s in samples])
    color_n = _rank_normalise([s["colorfulness"] for s in samples])
    face_idx = [i for i, s in enumerate(samples) if s["faces"]]
    face_sharp_n = np.zeros(len(samples))
    if face_idx:
        face_sharp_n[face_idx] = _rank_normalise([samples[i]["face_sharp"] for i in face_idx])
    sharp_vals = [s["sharpness"] for s in samples]
    # Blur cut-off: well below what this video normally looks like. Frames with a
    # face are judged on the face itself, so a plain wall behind a sharp face
    # doesn't count as blur.
    sharp_floor = max(np.percentile(sharp_vals, 20) * 0.6, np.median(sharp_vals) * 0.3)
    face_floor = 0.0
    if face_idx:
        face_raw = [math.expm1(samples[i]["face_sharp"]) for i in face_idx]
        face_floor = math.log1p(np.median(face_raw) * 0.3)

    weights = dict(BASE_WEIGHTS)
    if not face_idx:  # screen recording, gameplay, b-roll: don't score on faces
        for k in ("face", "face_sharp", "eyes"):
            weights.pop(k)
    if profile is None:
        weights.pop("style")
    total_w = sum(weights.values())
    ideal_area = profile["ideal_face_area"] if profile else 0.035

    for i, s in enumerate(samples):
        parts = {
            "style": _style_match(s, profile) if profile else 0.0,
            "face": _face_score(s, ideal_area),
            "face_sharp": float(face_sharp_n[i]),
            "eyes": (s["eyes"] if s["eyes"] is not None else 0.6) if s["faces"] else 0.0,
            "sharpness": float(sharp_n[i]),
            "exposure": _exposure_score(s["brightness"]),
            "contrast": min(s["contrast"] / 65.0, 1.0),
            "color": float(color_n[i]),
            "composition": s["composition"],
        }
        s["parts"] = {k: v for k, v in parts.items() if k in weights}
        s["score"] = sum(weights[k] * parts[k] for k in weights) / total_w
        # Hard rejects: fades, black/white frames, flat transitions, heavy blur
        s["rejected"] = (
            s["brightness"] < 30
            or s["brightness"] > 230
            or s["contrast"] < 18
            or (s["face_sharp"] < face_floor if s["faces"] else s["sharpness"] < sharp_floor)
        )
    return samples


def _reasons(s):
    p, out = s["parts"], []
    if p.get("style", 0) > 0.6:
        out.append("Matches your style")
    if s["faces"] >= 2:
        out.append(f"{s['faces']} people")
    elif s["faces"]:
        out.append("Face visible")
    if s["eyes"] is not None and s["eyes"] >= 1.0:
        out.append("Eyes open")
    if p.get("face_sharp", 0) > 0.75:
        out.append("Sharp face")
    elif p["sharpness"] > 0.75:
        out.append("Very sharp")
    if p["exposure"] > 0.85:
        out.append("Well lit")
    if p["color"] > 0.8:
        out.append("Vibrant colors")
    if p["composition"] > 0.75:
        out.append("Good composition")
    return out or ["Clean frame"]


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
SIMILARITY_PENALTY = 0.30   # how strongly a near-duplicate of an earlier pick is pushed down


def _similarity(a, b):
    """0..1: colours (histogram) and layout/pose (tiny grayscale image) combined."""
    hist = max(0.0, cv2.compareHist(a["hist"], b["hist"], cv2.HISTCMP_CORREL))
    layout = max(0.0, float(np.dot(a["tiny"], b["tiny"])))
    return 0.4 * hist + 0.6 * layout


def select_diverse(samples, top_k, duration):
    """Greedy pick: best score, minus a penalty for looking like an earlier pick.

    Exact repeats are pushed far down; the same set with a different pose or
    gesture only a little, so talking-head videos still give 5 real options.
    """
    pool = [s for s in samples if not s["rejected"]]
    if len(pool) < top_k:  # very short / dark video: allow rejected frames as fallback
        pool = list(samples)

    chosen = []
    for min_gap in (max(2.0, duration / 40), 0.5, 0.0):
        while len(chosen) < top_k:
            best, best_val = None, -1e9
            for s in pool:
                if any(s is c or abs(s["t"] - c["t"]) < min_gap for c in chosen):
                    continue
                sim = max((_similarity(s, c) for c in chosen), default=0.0)
                val = s["score"] - SIMILARITY_PENALTY * max(0.0, (sim - 0.6) / 0.4)
                if val > best_val:
                    best, best_val = s, val
            if best is None:
                break        # nothing left at this spacing: relax it
            chosen.append(best)
        if len(chosen) == top_k:
            break
    return chosen


# --------------------------------------------------------------------------- #
# Scanning (runs in worker processes)
# --------------------------------------------------------------------------- #
def _open_capture(path, threads=0):
    """Open a video; threads>0 caps the decoder's own thread pool. Without the cap,
    every worker's decoder starts one thread per CPU and they all fight each other."""
    if threads > 0:
        try:
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
            if cap.isOpened():
                return cap
        except (cv2.error, AttributeError, TypeError):
            pass
    return cv2.VideoCapture(path)


def _read_at(cap, t_sec):
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


def _preview_jpeg(frame):
    small = _resize(frame, 320)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return buf.tobytes() if ok else None


def _scan_segment(video_path, seg, q, worker_id):
    """Measure the samples in one slice of the video. Reports progress through q."""
    cv2.setNumThreads(1)  # we already run one process per core
    cap = _open_capture(video_path, DECODE_THREADS_PER_WORKER)
    fps = seg["fps"]
    out, pending = [], 0

    def emit(frame, t):
        nonlocal pending
        m = measure_frame(frame)
        m["t"] = t
        out.append(m)
        pending += 1
        if len(out) % PREVIEW_EVERY == 1:
            q.put(("preview", worker_id, t, _preview_jpeg(frame)))
        if pending >= 4:
            q.put(("tick", pending))
            pending = 0

    if seg["mode"] == "sequential":
        step, idx, end = seg["step_frames"], seg["start_frame"], seg["end_frame"]
        if idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        while idx < end:
            if not cap.grab():
                break
            if (idx - seg["start_frame"]) % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    emit(frame, idx / fps)
            idx += 1
    else:
        for t in seg["times"]:
            frame = _read_at(cap, t)
            if frame is not None:
                emit(frame, t)
    if pending:
        q.put(("tick", pending))
    cap.release()
    return out


def _ffmpeg_exe():
    """System ffmpeg if installed, else the copy bundled with the imageio-ffmpeg package."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


_SHOWINFO = re.compile(r"pts_time:\s*([-\d.eE+]+).*?\bs:(\d+)x(\d+)")


def _keyframes(video_path, width=ANALYSIS_WIDTH):
    """Yield (time_sec, bgr_frame) for every keyframe, already scaled to `width`.

    ffmpeg skips decoding all other frames, which is many times faster than
    seeking: a seek has to rebuild every frame since the previous keyframe.
    """
    exe = _ffmpeg_exe()
    if not exe:
        return
    cmd = [exe, "-hide_banner", "-nostats", "-loglevel", "info", "-skip_frame", "nokey",
           "-i", video_path, "-an", "-sn", "-dn", "-vf", f"scale={width}:-2,showinfo",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, creationflags=flags)
    infos = queue_mod.Queue()

    def read_log():  # frame times + sizes come from ffmpeg's showinfo log lines
        for raw in proc.stderr:
            if b"showinfo" in raw and b"pts_time:" in raw:
                m = _SHOWINFO.search(raw.decode("utf-8", "replace"))
                if m:
                    infos.put((float(m.group(1)), int(m.group(2)), int(m.group(3))))
        infos.put(None)

    threading.Thread(target=read_log, daemon=True).start()
    try:
        while True:
            info = infos.get()
            if info is None:
                break
            t, w, h = info
            buf = _read_exact(proc.stdout, w * h * 3)
            if buf is None:
                break
            yield t, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def _scan_keyframes(video_path, duration, handle):
    """Fast path: decode keyframes with ffmpeg, score them on several threads.

    Returns the samples, or None if ffmpeg is missing or keyframes are too sparse
    to cover the video well (then the caller falls back to seeking with OpenCV).
    """
    if not _ffmpeg_exe():
        return None
    step = max(MIN_STEP_SEC, duration / MAX_SAMPLES)
    target = max(1, int(duration / step))
    n_threads = max(2, min(8, (os.cpu_count() or 2) - 2))
    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # parallelism comes from our threads instead
    samples, pending, last_t = [], deque(), -1e9

    def finish_one():
        t, frame, fut = pending.popleft()
        m = fut.result()
        m["t"] = t
        samples.append(m)
        handle(("tick", 1, t))
        if len(samples) % PREVIEW_EVERY == 1:
            handle(("preview", 0, t, _preview_jpeg(frame)))

    try:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            for t, frame in _keyframes(video_path):
                if t - last_t < step * 0.9:   # keyframes closer than our step: thin them out
                    continue
                last_t = t
                pending.append((t, frame, pool.submit(measure_frame, frame)))
                while len(pending) > n_threads * 3 or (pending and pending[0][2].done()):
                    finish_one()
            while pending:
                finish_one()
    finally:
        cv2.setNumThreads(prev_threads)

    # Sparse keyframes (common in short clips) would leave big gaps: use the slow path
    if len(samples) < max(8, min(150, target // 2)):
        return None
    return samples


class _DirectQueue:
    """Queue stand-in for single-process scanning: handles events immediately."""

    def __init__(self, handler):
        self.handler = handler

    def put(self, item):
        self.handler(item)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def _region_sharpness(frame, subject):
    small = _resize(frame)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = int(subject[0] * w), int(subject[1] * h)
    rw, rh = int(w * 0.18), int(h * 0.22)
    roi = gray[max(0, cy - rh): cy + rh, max(0, cx - rw): cx + rw]
    return _sharpness(roi if roi.size else gray)


def _refine(cap, t, window, duration, subject):
    """Look at a few frames around t and keep the one where the subject is sharpest."""
    best_t, best_frame, best_sharp = t, None, -1.0
    for off in np.linspace(-window, window, 5):
        tt = min(max(0.0, t + off), max(0.0, duration - 0.05))
        frame = _read_at(cap, tt)
        if frame is None:
            continue
        sharp = _region_sharpness(frame, subject)
        if sharp > best_sharp:
            best_t, best_frame, best_sharp = tt, frame, sharp
    return best_t, best_frame


def _crop_16x9(frame, subject):
    h, w = frame.shape[:2]
    target = 16 / 9
    if abs(w / h - target) < 0.01:
        crop = frame
    elif w / h > target:   # too wide: crop width around subject
        cw = int(h * target)
        x0 = int(min(max(subject[0] * w - cw / 2, 0), w - cw))
        crop = frame[:, x0:x0 + cw]
    else:                  # too tall (e.g. vertical video): crop height around subject
        ch = int(w / target)
        y0 = int(min(max(subject[1] * h - ch / 2, 0), h - ch))
        crop = frame[y0:y0 + ch, :]
    interp = cv2.INTER_AREA if crop.shape[1] > OUT_W else cv2.INTER_CUBIC
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=interp)


def _fmt_time(t):
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def _plan_segments(n_frames, fps, duration, n_workers):
    step_sec = max(MIN_STEP_SEC, duration / MAX_SAMPLES)
    step_frames = max(1, int(round(step_sec * fps)))
    total = max(1, n_frames // step_frames)
    bounds = np.linspace(0, total, n_workers + 1).astype(int)
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        if step_frames <= 12:   # short gaps: decoding sequentially is cheaper than seeking
            segs.append({"mode": "sequential", "fps": fps, "step_frames": step_frames,
                         "start_frame": int(a * step_frames), "end_frame": int(b * step_frames)})
        else:                   # long gaps: jump straight to each sample
            segs.append({"mode": "seek", "fps": fps,
                         "times": [k * step_frames / fps for k in range(a, b)]})
    return segs, total, step_frames / fps


def analyze(video_path, out_dir, top_k=5, progress=None):
    """Analyze a video and write the top_k thumbnail suggestions into out_dir.

    progress(fraction_0_to_1, message, **extra) is called as work advances;
    extra may hold frames_done, frames_total, workers, stage and previews.
    Returns a dict with video info and the list of suggestions.
    """
    report = progress or (lambda f, m, **kw: None)
    started = time.time()
    os.makedirs(out_dir, exist_ok=True)
    preview_dir = os.path.join(out_dir, "previews")
    os.makedirs(preview_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open this video. Try MP4 (H.264), MOV, MKV or WEBM.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n_frames / fps if n_frames > 0 else 0.0
    if duration <= 0:
        cap.release()
        raise ValueError("Could not read the video length.")

    report(0.0, "Learning your thumbnail style…", stage="style")
    profile = load_style_profile()

    # ---- scan ------------------------------------------------------------ #
    _, total_est, _ = _plan_segments(n_frames, fps, duration, 1)
    state = {"done": 0, "previews": [], "n": 0, "pos": 0.0, "total": total_est, "workers": 1,
             "mode": "keyframes"}

    def handle(item):
        if item[0] == "tick":
            state["done"] += item[1]
            if len(item) > 2:
                state["pos"] = item[2]
        elif item[0] == "preview" and item[3]:
            name = f"p{state['n']}.jpg"
            state["n"] += 1
            with open(os.path.join(preview_dir, name), "wb") as fh:
                fh.write(item[3])
            state["previews"] = (state["previews"] + [{"file": name, "time": _fmt_time(item[2])}])[-PREVIEW_KEEP:]
        if state["mode"] == "keyframes":   # progress by position in the video
            frac = min(1.0, state["pos"] / duration)
            msg = f"Scanning video… {_fmt_time(state['pos'])} of {_fmt_time(duration)}"
        else:
            frac = min(1.0, state["done"] / state["total"])
            msg = f"Scanning frames… {min(state['done'], state['total'])}/{state['total']}"
        report(0.85 * frac, msg, stage="scan", frames_done=state["done"],
               frames_total=state["total"], workers=state["workers"], previews=state["previews"])

    report(0.0, "Scanning video…", stage="scan", frames_done=0, frames_total=total_est, workers=1)

    # Fast path: keyframes decoded by ffmpeg
    samples = _scan_keyframes(video_path, duration, handle)
    step_sec = max(MIN_STEP_SEC, duration / MAX_SAMPLES)
    if samples is not None:
        segs = [None]
        if len(samples) > 1:
            step_sec = duration / len(samples)
    else:
        # Slow path: seek with OpenCV, split across CPU cores
        n_workers = 1
        if total_est >= PARALLEL_MIN_SAMPLES:
            n_workers = max(1, min(MAX_WORKERS, (os.cpu_count() or 2) - 1, total_est // 20))
        segs, total, step_sec = _plan_segments(n_frames, fps, duration, n_workers)
        state.update(done=0, total=total, workers=len(segs), mode="frames")
        samples = []
    if segs == [None]:
        pass
    elif len(segs) == 1:
        samples = _scan_segment(video_path, segs[0], _DirectQueue(handle), 0)
    else:
        manager = mp.get_context("spawn").Manager()
        try:
            q = manager.Queue()
            with ProcessPoolExecutor(max_workers=len(segs), mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(_scan_segment, video_path, seg, q, i) for i, seg in enumerate(segs)]
                while True:
                    finished = all(f.done() for f in futures)
                    try:
                        handle(q.get(timeout=0.15))
                        while True:
                            handle(q.get_nowait())
                    except queue_mod.Empty:
                        pass
                    if finished:
                        break
                for f in futures:
                    samples.extend(f.result())
        finally:
            manager.shutdown()
    samples.sort(key=lambda s: s["t"])

    if not samples:
        cap.release()
        raise ValueError("No frames could be decoded from this video.")

    # ---- score + choose --------------------------------------------------- #
    report(0.87, "Choosing the best moments…", stage="pick", frames_done=len(samples),
           frames_total=len(samples), previews=state["previews"])
    score_samples(samples, profile)
    chosen = select_diverse(samples, top_k, duration)
    chosen.sort(key=lambda s: s["score"], reverse=True)

    # ---- refine + export --------------------------------------------------- #
    results = []
    for rank, s in enumerate(chosen, start=1):
        report(0.9 + 0.1 * (rank - 1) / max(1, len(chosen)), f"Polishing thumbnail {rank}/{len(chosen)}…",
               stage="export", previews=state["previews"])
        t, frame = _refine(cap, s["t"], min(0.4, step_sec / 2), duration, s["subject"])
        if frame is None:
            continue
        thumb = _crop_16x9(frame, s["subject"])
        name = f"thumb_{rank}_{_fmt_time(t).replace(':', '-')}.jpg"
        cv2.imwrite(os.path.join(out_dir, name), thumb, [cv2.IMWRITE_JPEG_QUALITY, 95])
        results.append({
            "rank": rank,
            "file": name,
            "time": round(t, 2),
            "time_label": _fmt_time(t),
            "score": round(100 * s["score"]),
            "faces": s["faces"],
            "reasons": _reasons(s),
            "parts": {k: round(100 * v) for k, v in s["parts"].items()},
        })

    cap.release()
    elapsed = time.time() - started
    report(1.0, "Done", stage="done")
    return {
        "video": {"duration": round(duration, 2), "duration_label": _fmt_time(duration),
                  "fps": round(fps, 2), "width": width, "height": height,
                  "frames_scored": len(samples)},
        "style_refs": profile["count"] if profile else 0,
        "scan_mode": state["mode"],
        "workers": state["workers"],
        "elapsed": round(elapsed, 1),
        "results": results,
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python analyzer.py <video> [out_dir]")
        sys.exit(1)
    last = {"msg": None}

    def _print(f, m, **kw):
        if m != last["msg"] and (kw.get("frames_done", 0) % 50 == 0 or "Scanning" not in m):
            print(f"[{f * 100:5.1f}%] {m}")
        last["msg"] = m

    out = analyze(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "thumbnails", progress=_print)
    print(json.dumps(out, indent=2))
