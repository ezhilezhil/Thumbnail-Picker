"""
Thumbnail Picker - local web app.

Run:  python app.py   then open http://127.0.0.1:5000
Everything runs on this computer; videos are never uploaded anywhere else.
"""

import errno
import os
import re
import shutil
import threading
import uuid
import webbrowser
from urllib.parse import unquote

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from analyzer import analyze, reference_paths

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "data", "uploads")
RESULTS = os.path.join(BASE, "data", "results")
ALLOWED = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg"}
JOB_ID = re.compile(r"^[0-9a-f]{32}$")

CHUNK = 4 * 1024 * 1024           # write uploads to disk 4 MB at a time
DISK_MARGIN = 300 * 1024 * 1024  # keep this much space free after saving a video


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

app = Flask(__name__)
# No fixed size cap: the free-disk-space check in upload() is the real limit.
app.config["MAX_CONTENT_LENGTH"] = None

jobs = {}
jobs_lock = threading.Lock()


def _update(job_id, **fields):
    with jobs_lock:
        jobs[job_id].update(fields)


def _run(job_id, video_path, top_k):
    try:
        out = analyze(
            video_path,
            os.path.join(RESULTS, job_id),
            top_k=top_k,
            progress=lambda f, m, **kw: _update(job_id, progress=round(f, 3), message=m, **kw),
        )
        _update(job_id, state="done", progress=1.0, message="Done", previews=[], **out)
    except Exception as exc:  # report any failure to the UI
        _update(job_id, state="error", message=str(exc))
    finally:
        _remove(video_path)  # keep only the thumbnails
        shutil.rmtree(os.path.join(RESULTS, job_id, "previews"), ignore_errors=True)


@app.get("/")
def index():
    return render_template("index.html")


def _gb(n):
    return f"{n / 1024 ** 3:.1f} GB"


def _space_error(size):
    free = shutil.disk_usage(UPLOADS).free
    if size + DISK_MARGIN <= free:
        return None
    return (f"Not enough disk space: this video is {_gb(size)} but only {_gb(free)} is free "
            f"on the drive where the app is stored. Free up at least "
            f"{_gb(size + DISK_MARGIN - free)} and try again.")


@app.get("/api/check")
def check():
    """Called by the page before uploading, so a too-big file fails instantly."""
    try:
        size = int(request.args.get("size", 0))
    except ValueError:
        size = 0
    err = _space_error(size)
    return (jsonify(error=err), 507) if err else jsonify(ok=True)


@app.post("/api/upload")
def upload():
    # The browser sends the raw video bytes as the request body (not multipart),
    # so we can stream it straight to disk. Multipart would make Flask spool the
    # whole file to a temp file first and then copy it: 2x the disk space.
    filename = unquote(request.headers.get("X-Filename", ""))
    if not filename:
        return jsonify(error="No video file received."), 400
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED:
        return jsonify(error=f"Unsupported file type '{ext}'. Use MP4, MOV, MKV, AVI or WEBM."), 400

    size = request.content_length or 0
    if size <= 0:
        return jsonify(error="The video file is empty."), 400
    err = _space_error(size)
    if err:
        return jsonify(error=err), 507

    try:
        top_k = min(max(int(request.headers.get("X-Count", 5)), 1), 12)
    except ValueError:
        top_k = 5

    job_id = uuid.uuid4().hex
    path = os.path.join(UPLOADS, job_id + ext)
    written = 0
    try:
        with open(path, "wb") as dst:
            while True:
                chunk = request.stream.read(CHUNK)
                if not chunk:
                    break
                dst.write(chunk)
                written += len(chunk)
    except OSError as exc:
        _remove(path)
        if getattr(exc, "errno", None) == errno.ENOSPC:
            return jsonify(error="The disk ran out of space while saving the video. "
                                 "Free up some space and try again."), 507
        return jsonify(error=f"Could not save the video: {exc}"), 500
    except Exception:
        _remove(path)  # e.g. the browser tab was closed mid-upload
        raise
    if written < size:
        _remove(path)
        return jsonify(error="The upload was interrupted. Please try again."), 400

    with jobs_lock:
        jobs[job_id] = {"state": "running", "progress": 0.0, "message": "Starting…",
                        "filename": secure_filename(filename) or "video"}
    threading.Thread(target=_run, args=(job_id, path, top_k), daemon=True).start()
    return jsonify(job_id=job_id)


@app.get("/api/status/<job_id>")
def status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify(error="Unknown job."), 404
        return jsonify(job)


@app.get("/results/<job_id>/<path:name>")
def result_file(job_id, name):
    if not JOB_ID.match(job_id):
        abort(404)
    return send_from_directory(os.path.join(RESULTS, job_id), name,
                               as_attachment=request.args.get("download") == "1")


@app.errorhandler(500)
def server_error(exc):
    original = getattr(exc, "original_exception", None)
    msg = str(original) if original else "Something went wrong on the server."
    return jsonify(error=msg), 500


@app.get("/api/info")
def info():
    return jsonify(style_refs=len(reference_paths()))


if __name__ == "__main__":
    # Videos are deleted after analysis; anything left here is from a crash or an
    # interrupted upload. (Kept inside the main guard: worker processes re-import
    # this file on Windows and must not delete a video that is being scanned.)
    for _name in os.listdir(UPLOADS):
        _remove(os.path.join(UPLOADS, _name))
    url = "http://127.0.0.1:5000"
    print(f"\n  Thumbnail Picker running at {url}\n  Press Ctrl+C to stop.\n")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
