#!/usr/bin/env python3
"""
OpenCode Opus Clipper Pro Pipeline (v2)
- Downloads video via yt-dlp (supports optional cookies)
- Transcribes with word-level timestamps via faster-whisper
- Uses OpenCode AI agent (`auto-free` default: no API key needed; prefers DeepSeek free)
  with strict JSON retry to select viral clips, hooks, scores, and hashtags
- Auto silence removal (fast jump cuts) with exact word-timestamp remapping
- Smart Reframing:
    * auto_smart: dynamic smooth face-tracking (EMA + deadzone), auto 2-speaker split-screen,
      or blurred-background fit fallback when no faces are found (great for screen recordings!)
    * face_track / split_screen / blur_fit / center
- Opus Pro Captions (ASS):
    * Pop-in scale bounce animation on active word
    * Semantic keyword color pops (money/numbers/urgency/power words)
    * Montserrat ExtraBold / Anton / Noto Nastaliq Urdu font auto-selection
    * First 3.5s Top Hook Headline Banner (optional)
    * Top Retention Progress Bar (optional)
- Exports polished H.264/AAC MP4 (+faststart, loudnorm), thumbnails, clips.json, and summary.md
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

WORKDIR = Path("work")
OUTDIR = Path("output")

ASPECT_TARGETS = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}

DURATION_BOUNDS = {
    "15-30s": (15, 30),
    "30-60s": (30, 60),
    "60-90s": (60, 90),
    "auto": (20, 75),
}

# Semantic keyword highlights (ASS BGR hex)
MONEY_WORDS = {
    "money", "cash", "dollar", "dollars", "million", "billion", "thousand",
    "revenue", "profit", "income", "rich", "wealth", "free", "cost", "price",
    "paise", "paisa", "rupees", "lakh", "crore",
}
ALERT_WORDS = {
    "stop", "never", "mistake", "mistakes", "warning", "wrong", "fail", "failed",
    "danger", "secret", "truth", "hack", "viral", "biggest", "worst", "best",
    "crazy", "insane", "shocking", "scam", "lie", "lies", "myth",
}
RTL_LANGS = {"ur", "ar", "fa", "ps", "he"}


def env_bool(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def run_cmd(
    cmd: list[str],
    check: bool = True,
    capture: bool = False,
    timeout: int = 600,
) -> subprocess.CompletedProcess:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )


def slugify(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (cleaned[:max_len].strip("-")) or "clip"


def fmt_mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def choose_font(detected_lang: str, style_name: str) -> str:
    if (detected_lang or "").lower() in RTL_LANGS:
        return "Noto Nastaliq Urdu" if detected_lang.lower() == "ur" else "Noto Sans Arabic"
    if style_name == "opus_pro":
        # Prefer Anton / Montserrat ExtraBold if installed via fc-list, else DejaVu Sans
        try:
            res = subprocess.run(["fc-list", ":", "family"], text=True, capture_output=True, timeout=10)
            installed = res.stdout.lower()
            if "montserrat" in installed:
                return "Montserrat"
            if "anton" in installed:
                return "Anton"
        except Exception:
            pass
    return "DejaVu Sans"


def resolve_opencode_model(opencode_bin: str, requested: str) -> str:
    requested = (requested or "auto-free").strip()
    if requested.lower() not in {"auto", "auto-free", "free", ""}:
        return requested

    try:
        res = subprocess.run(
            [opencode_bin, "models", "opencode"],
            text=True,
            capture_output=True,
            timeout=30,
        )
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    except Exception as exc:
        print(f"[OPENCODE] Could not list models ({exc}); falling back to opencode/big-pickle", flush=True)
        return "opencode/big-pickle"

    model_ids: list[str] = []
    for ln in lines:
        token = ln.split()[0]
        if "/" in token:
            model_ids.append(token)
        elif token.endswith("-free") or token == "big-pickle":
            model_ids.append(f"opencode/{token}")

    free_models = [m for m in model_ids if "free" in m.lower() or m.endswith("big-pickle")]
    deepseek_free = [m for m in free_models if "deepseek" in m.lower()]
    chosen = deepseek_free[0] if deepseek_free else (free_models[0] if free_models else "opencode/big-pickle")
    print(f"[OPENCODE] auto-free resolved to: {chosen} ({len(free_models)} free candidates)", flush=True)
    return chosen


def get_video_info(video_path: Path) -> tuple[int, int, float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    duration = frames / fps if fps > 0 else 0.0
    if duration <= 0:
        res = run_cmd(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture=True,
        )
        duration = float(res.stdout.strip())
    return width, height, duration, fps


def download_video(url: str) -> tuple[Path, dict[str, Any]]:
    WORKDIR.mkdir(parents=True, exist_ok=True)
    video_tpl = str(WORKDIR / "source.%(ext)s")

    base_args = [
        "yt-dlp",
        "--no-playlist",
        "--remote-components", "ejs:github",
        "--write-info-json",
        "-o", video_tpl,
    ]
    deno_bin = shutil.which("deno")
    node_bin = shutil.which("node")
    if deno_bin:
        base_args.extend(["--js-runtimes", f"deno:{deno_bin}"])
    elif node_bin:
        base_args.extend(["--js-runtimes", f"node:{node_bin}"])

    cookies_file = Path("/tmp/cookies.txt")
    if cookies_file.exists() and cookies_file.stat().st_size > 0:
        base_args.extend(["--cookies", str(cookies_file)])

    attempts = [
        base_args + [
            "--merge-output-format", "mp4",
            "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/best",
            url,
        ],
        base_args + [
            "-t", "mp4",
            "--extractor-args", "youtube:player_client=default,-tv_downgraded",
            url,
        ],
    ]

    last_err: Exception | None = None
    for i, cmd in enumerate(attempts, 1):
        try:
            print(f"[YTDLP] Download attempt {i}/{len(attempts)}", flush=True)
            run_cmd(cmd)
            last_err = None
            break
        except subprocess.CalledProcessError as exc:
            last_err = exc
            print(f"[YTDLP] Attempt {i} failed (exit {exc.returncode}); trying fallback...", flush=True)
    if last_err is not None:
        raise last_err

    video_path = WORKDIR / "source.mp4"
    if not video_path.exists():
        matches = list(WORKDIR.glob("source.*"))
        media = [m for m in matches if m.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
        if not media:
            raise FileNotFoundError("yt-dlp did not produce a video file.")
        video_path = media[0]

    info_path = WORKDIR / "source.info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    return video_path, info


def transcribe_video(video_path: Path, model_size: str, language: str) -> tuple[list[dict[str, Any]], str]:
    from faster_whisper import WhisperModel

    audio_wav = WORKDIR / "audio_16k.wav"
    print("[AUDIO] Extracting lightweight 16kHz mono WAV for fast transcription...", flush=True)
    run_cmd([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(audio_wav),
    ], timeout=300)

    threads = os.cpu_count() or 4
    print(f"[WHISPER] Loading model={model_size}, language={language}, threads={threads}", flush=True)
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=threads)

    lang_arg = None if language.lower() == "auto" else language.lower()
    segments_gen, info = model.transcribe(
        str(audio_wav),
        language=lang_arg,
        word_timestamps=True,
        vad_filter=True,
        beam_size=1,
    )

    segments: list[dict[str, Any]] = []
    prompt_lines: list[str] = []
    for idx, seg in enumerate(segments_gen, 1):
        if idx == 1 or idx % 15 == 0:
            print(f"[WHISPER] Progress: seg {idx} @ {fmt_mmss(seg.end)}", flush=True)
        words = []
        if seg.words:
            for w in seg.words:
                words.append({
                    "word": w.word.strip(),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                })
        segments.append({
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "text": seg.text.strip(),
            "words": words,
        })
        prompt_lines.append(f"[{seg.start:.2f} - {seg.end:.2f}] {seg.text.strip()}")

    (WORKDIR / "transcript.json").write_text(
        json.dumps({"language": info.language, "segments": segments}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (WORKDIR / "transcript_prompt.txt").write_text("\n".join(prompt_lines), encoding="utf-8")
    print(f"[WHISPER] Detected language={info.language}, segments={len(segments)}", flush=True)
    return segments, str(info.language or "en")


def extract_json_payload(raw_text: str) -> dict[str, Any] | None:
    candidates = [raw_text.strip()]
    candidates.extend(re.findall(r"```(?:json)?\s*([\s\S]*?)```", raw_text))
    sb, eb = raw_text.find("{"), raw_text.rfind("}")
    if sb != -1 and eb > sb:
        candidates.append(raw_text[sb : eb + 1])

    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            data = json.loads(cand)
            if isinstance(data, dict) and "clips" in data:
                return data
            if isinstance(data, list):
                return {"clips": data}
        except json.JSONDecodeError:
            continue
    return None


def pick_clips_with_opencode(
    prompt_path: Path,
    video_title: str,
    total_duration: float,
    num_clips: int,
    min_dur: int,
    max_dur: int,
    model: str,
    custom_prompt: str,
) -> list[dict[str, Any]]:
    opencode_bin = shutil.which("opencode") or str(Path.home() / ".opencode" / "bin" / "opencode")
    if not Path(opencode_bin).exists() and shutil.which("opencode") is None:
        raise RuntimeError("OpenCode CLI not found. Ensure installation step succeeded.")

    resolved_model = resolve_opencode_model(opencode_bin, model)
    focus_line = f"Extra focus instructions from user: {custom_prompt}\n" if custom_prompt.strip() else ""

    base_instruction = (
        "You are an expert short-form viral video editor (Opus Clip level). "
        f"Analyze the attached timestamped transcript and select the best {num_clips} viral, self-contained clips.\n"
        f"Video title: {video_title}\n"
        f"Total duration (seconds): {total_duration:.2f}\n"
        f"Each clip duration MUST be between {min_dur} and {max_dur} seconds (or shorter if video is shorter).\n"
        "Clips must NOT overlap, must open with an attention-grabbing hook, and must end on a complete sentence.\n"
        f"{focus_line}"
        "Do NOT edit files or run shell commands. Output ONLY valid JSON matching:\n"
        '{"clips":[{"title":"Punchy 4-6 word hook","start":12.5,"end":54.0,"viral_score":92,'
        '"hook":"Opening hook line","reason":"Why it retains viewers","hashtags":["#shorts","#viral"]}]}'
    )

    parsed = None
    all_raw = []
    for attempt in range(2):
        inst = base_instruction if attempt == 0 else (
            base_instruction + "\nCRITICAL: Your previous output was not valid JSON. Return ONLY raw JSON, no markdown or explanation."
        )
        cmd = [opencode_bin, "run", "--standalone", "--model", resolved_model, "--file", str(prompt_path), inst]
        print(f"[OPENCODE] Attempt {attempt + 1}/2 using model={resolved_model}", flush=True)
        try:
            res = subprocess.run(
                cmd,
                text=True,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=180,
            )
            rc = res.returncode
            chunk = (res.stdout or "") + "\n" + (res.stderr or "")
            stdout_txt = res.stdout or ""
        except subprocess.TimeoutExpired:
            print(f"[OPENCODE] Attempt {attempt + 1} timed out after 180s!", flush=True)
            rc = -1
            chunk = "TIMEOUT after 180s"
            stdout_txt = ""
        all_raw.append(f"--- ATTEMPT {attempt + 1} (rc={rc}) ---\n{chunk}")
        parsed = extract_json_payload(stdout_txt) or extract_json_payload(chunk)
        if parsed and isinstance(parsed.get("clips"), list) and len(parsed["clips"]) > 0:
            break

    (WORKDIR / "opencode_raw.txt").write_text("\n\n".join(all_raw), encoding="utf-8")

    clips: list[dict[str, Any]] = []
    if parsed and isinstance(parsed.get("clips"), list):
        for rc in parsed["clips"]:
            try:
                start = max(0.0, float(rc["start"]))
                end = min(total_duration, float(rc["end"]))
                if end - start < 5.0:
                    continue
                clips.append({
                    "title": str(rc.get("title") or "Viral Clip").strip(),
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "viral_score": max(1, min(100, int(rc.get("viral_score", 75)))),
                    "hook": str(rc.get("hook") or "").strip(),
                    "reason": str(rc.get("reason") or "").strip(),
                    "hashtags": rc.get("hashtags") if isinstance(rc.get("hashtags"), list) else ["#shorts"],
                })
            except (KeyError, TypeError, ValueError):
                continue

    if not clips:
        print("[OPENCODE] Fallback: evenly spaced clips (check work/opencode_raw.txt).", flush=True)
        seg_len = min(float(max_dur), max(float(min_dur), total_duration / max(num_clips, 1)))
        step = max(seg_len, total_duration / max(num_clips, 1))
        for i in range(num_clips):
            s = min(i * step, max(0.0, total_duration - seg_len))
            e = min(total_duration, s + seg_len)
            if e - s < 5.0:
                continue
            clips.append({
                "title": f"Highlight Clip {i + 1}",
                "start": round(s, 2),
                "end": round(e, 2),
                "viral_score": 70,
                "hook": "Auto-selected highlight segment",
                "reason": "Fallback segment (verify free model availability/rate limit in work/opencode_raw.txt).",
                "hashtags": ["#shorts", "#clips"],
            })

    return sorted(clips, key=lambda c: c["viral_score"], reverse=True)[:num_clips]


def detect_keep_intervals(
    clip_path: Path,
    duration: float,
    noise_db: str = "-32dB",
    min_silence: float = 0.65,
    pad: float = 0.10,
) -> list[tuple[float, float]]:
    """Use ffmpeg silencedetect to return non-silent intervals [(start, end), ...]."""
    cmd = [
        "ffmpeg", "-i", str(clip_path),
        "-af", f"silencedetect=noise={noise_db}:d={min_silence}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=180)
    log = res.stderr or ""

    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in log.splitlines():
        m_s = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_s:
            cur_start = float(m_s.group(1))
            continue
        m_e = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_e and cur_start is not None:
            silences.append((cur_start, float(m_e.group(1))))
            cur_start = None
    if cur_start is not None:
        silences.append((cur_start, duration))

    if not silences:
        return [(0.0, duration)]

    keep: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in silences:
        ks = cursor
        ke = min(duration, s_start + pad)
        if ke - ks > 0.15:
            keep.append((round(ks, 3), round(ke, 3)))
        cursor = max(cursor, s_end - pad)
    if duration - cursor > 0.15:
        keep.append((round(cursor, 3), round(duration, 3)))

    # Merge any tiny overlapping intervals
    merged: list[tuple[float, float]] = []
    for a, b in keep:
        if not merged or a > merged[-1][1]:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))

    kept_total = sum(b - a for a, b in merged)
    # Safety guard: if silence detection was overly aggressive, skip trimming
    if kept_total < max(4.0, duration * 0.45):
        return [(0.0, duration)]
    return merged


def remap_words_to_keep_intervals(
    words: list[dict[str, Any]],
    keep_intervals: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Remap clip-relative word timestamps after silence removal so captions stay 100% synced."""
    offsets: list[tuple[float, float, float]] = []
    acc = 0.0
    for a, b in keep_intervals:
        offsets.append((a, b, acc))
        acc += (b - a)

    remapped: list[dict[str, Any]] = []
    for w in words:
        ws, we = w["start"], w["end"]
        for a, b, out_base in offsets:
            if we <= a or ws >= b:
                continue
            ns = out_base + max(0.0, ws - a)
            ne = out_base + min(b - a, we - a)
            if ne - ns >= 0.03:
                remapped.append({"word": w["word"], "start": round(ns, 3), "end": round(ne, 3)})
                break
    return remapped


def remove_silences_ffmpeg(
    src_clip: Path,
    dst_clip: Path,
    keep_intervals: list[tuple[float, float]],
) -> None:
    if len(keep_intervals) == 1:
        shutil.copy2(src_clip, dst_clip)
        return

    parts = []
    labels = []
    for i, (a, b) in enumerate(keep_intervals):
        parts.append(f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    fc = ";".join(parts) + f";{''.join(labels)}concat=n={len(keep_intervals)}:v=1:a=1[vout][aout]"
    run_cmd([
        "ffmpeg", "-y", "-i", str(src_clip),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        str(dst_clip),
    ])


def analyze_faces(video_path: Path, sample_step_sec: float = 0.5) -> dict[str, Any]:
    """Scan clip for single vs two-speaker faces and return smoothed per-frame X centers."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    step = max(1, int(round(fps * sample_step_sec)))

    samples: list[tuple[int, list[tuple[int, int, int, int]]]] = []
    dual_face_hits = 0
    single_face_hits = 0
    left_xs: list[float] = []
    right_xs: list[float] = []

    f_idx = 0
    while True:
        if not cap.grab():
            break
        if f_idx % step != 0:
            f_idx += 1
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            f_idx += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_face = max(36, int(min(w, h) * 0.08))
        faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_face, min_face))
        boxes = sorted([(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in faces], key=lambda b: b[2] * b[3], reverse=True)
        if len(boxes) >= 2:
            b1, b2 = sorted(boxes[:2], key=lambda b: b[0])
            sep = abs((b2[0] + b2[2] / 2) - (b1[0] + b1[2] / 2))
            if sep > w * 0.25:
                dual_face_hits += 1
                left_xs.append(b1[0] + b1[2] / 2.0)
                right_xs.append(b2[0] + b2[2] / 2.0)
            else:
                single_face_hits += 1
        elif len(boxes) == 1:
            single_face_hits += 1
        samples.append((f_idx, boxes))
        f_idx += 1
    cap.release()

    total_samples = max(1, len(samples))
    face_ratio = (single_face_hits + dual_face_hits) / total_samples
    dual_ratio = dual_face_hits / total_samples

    return {
        "width": w,
        "height": h,
        "fps": fps,
        "total_frames": total_frames,
        "samples": samples,
        "face_ratio": face_ratio,
        "dual_ratio": dual_ratio,
        "left_cx": float(np.median(left_xs)) if left_xs else w * 0.28,
        "right_cx": float(np.median(right_xs)) if right_xs else w * 0.72,
    }


def render_dynamic_face_track(src_clip: Path, dst_video_only: Path, analysis: dict[str, Any], out_w: int, out_h: int) -> None:
    """EMA-smoothed horizontal camera pan that follows the speaker without jitter."""
    src_w, src_h, fps = analysis["width"], analysis["height"], analysis["fps"]
    target_ratio = out_w / out_h
    crop_w = int(round(src_h * target_ratio))
    crop_w = min(src_w, crop_w - (crop_w % 2))
    half_crop = crop_w / 2.0

    # Build sparse anchor centers
    anchors_t: list[int] = []
    anchors_x: list[float] = []
    for f_idx, boxes in analysis["samples"]:
        if boxes:
            x, y, fw, fh = boxes[0]
            anchors_t.append(f_idx)
            anchors_x.append(x + fw / 2.0)

    if not anchors_t:
        anchors_t = [0, max(1, analysis["total_frames"] - 1)]
        anchors_x = [src_w / 2.0, src_w / 2.0]

    cap = cv2.VideoCapture(str(src_clip))
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{fps:.4f}",
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        str(dst_video_only),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    smooth_cx = float(anchors_x[0])
    deadzone = src_w * 0.035
    alpha = 0.09
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        target_cx = float(np.interp(f_idx, anchors_t, anchors_x))
        if abs(target_cx - smooth_cx) > deadzone:
            smooth_cx = smooth_cx * (1.0 - alpha) + target_cx * alpha
        x0 = int(round(smooth_cx - half_crop))
        x0 = max(0, min(src_w - crop_w, x0))
        cropped = frame[:, x0 : x0 + crop_w]
        resized = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)
        proc.stdin.write(resized.tobytes())
        f_idx += 1

    cap.release()
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("Dynamic face-tracking ffmpeg pipe failed.")


def build_reframed_video_filter(
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    mode: str,
    analysis: dict[str, Any],
) -> tuple[str, bool]:
    """Return (ffmpeg filtergraph string using [0:v] -> [vbase], is_complex)."""
    if mode == "split_screen" and out_h >= out_w:
        half_h = out_h // 2
        panel_ratio = out_w / half_h
        pw = int(round(src_h * panel_ratio))
        pw = min(src_w, pw - (pw % 2))
        lx = max(0, min(src_w - pw, int(round(analysis["left_cx"] - pw / 2.0))))
        rx = max(0, min(src_w - pw, int(round(analysis["right_cx"] - pw / 2.0))))
        fc = (
            f"[0:v]split=2[sl][sr];"
            f"[sl]crop={pw}:{src_h}:{lx}:0,scale={out_w}:{half_h}[top];"
            f"[sr]crop={pw}:{src_h}:{rx}:0,scale={out_w}:{half_h}[bot];"
            f"[top][bot]vstack=inputs=2,drawbox=x=0:y={half_h-3}:w={out_w}:h=6:color=black@0.85:t=fill[vbase]"
        )
        return fc, True

    if mode == "blur_fit":
        fc = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},gblur=sigma=28,eq=brightness=-0.12[bg_blur];"
            f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[fg_fit];"
            f"[bg_blur][fg_fit]overlay=(W-w)/2:(H-h)/2[vbase]"
        )
        return fc, True

    # Center crop fallback
    target_ratio = out_w / out_h
    if src_w / src_h > target_ratio * 1.02:
        dw = int(round(src_h * target_ratio))
        dw = dw - (dw % 2)
        cx = (src_w - dw) // 2
        return f"[0:v]crop={dw}:{src_h}:{cx}:0,scale={out_w}:{out_h}[vbase]", True
    elif src_w / src_h < target_ratio * 0.98:
        dh = int(round(src_w / target_ratio))
        dh = dh - (dh % 2)
        cy = max(0, (src_h - dh) // 2)
        return f"[0:v]crop={src_w}:{dh}:0:{cy},scale={out_w}:{out_h}[vbase]", True
    return f"[0:v]scale={out_w}:{out_h}[vbase]", True


def colorize_word(word_raw: str, is_active: bool, style_name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9$%]+", "", word_raw).lower()
    if style_name != "opus_pro":
        return word_raw

    has_num = any(ch.isdigit() for ch in clean) or ("$" in word_raw) or ("%" in word_raw)
    if clean in MONEY_WORDS or has_num:
        kw_color = "&H005CFF5C"  # Neon green
    elif clean in ALERT_WORDS:
        kw_color = "&H004848FF"  # Vibrant coral-red
    else:
        kw_color = "&H0000F2FF"  # Punchy yellow

    if is_active:
        return (
            f"{{\\c{kw_color}\\t(0,75,\\fscx116\\fscy116)\\t(75,160,\\fscx100\\fscy100)}}"
            f"{word_raw}{{\\c&H00FFFFFF}}"
        )
    if clean in MONEY_WORDS or clean in ALERT_WORDS:
        return f"{{\\c{kw_color}}}{word_raw}{{\\c&H00FFFFFF}}"
    return word_raw


def build_ass_subtitles(
    words_in_clip: list[dict[str, Any]],
    ass_path: Path,
    play_res_x: int,
    play_res_y: int,
    style_name: str,
    detected_lang: str,
    hook_title: str,
    show_hook_banner: bool,
) -> bool:
    if style_name == "none" and not show_hook_banner:
        return False

    font_name = choose_font(detected_lang, style_name)
    is_rtl = (detected_lang or "").lower() in RTL_LANGS

    if style_name == "opus_pro":
        font_size = max(50, int(play_res_y * 0.044))
        outline = 6
        margin_v = int(play_res_y * 0.17)
        uppercase = not is_rtl
        chunk_size = 3
    else:
        font_size = max(34, int(play_res_y * 0.028))
        outline = 2
        margin_v = int(play_res_y * 0.10)
        uppercase = False
        chunk_size = 6

    banner_size = max(34, int(play_res_y * 0.027))
    banner_margin_v = int(play_res_y * 0.07)

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00000000,"
        f"&H90000000,-1,0,0,0,100,100,1,0,1,{outline},3,2,60,60,{margin_v},1\n"
        f"Style: HookBanner,{font_name},{banner_size},&H00000000,&H000000FF,&H0000F2FF,"
        f"&H0000F2FF,-1,0,0,0,100,100,0,0,3,14,0,8,70,70,{banner_margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines: list[str] = [header]

    if show_hook_banner and hook_title.strip():
        safe_title = hook_title.replace("{", "").replace("}", "").strip()
        if not is_rtl:
            safe_title = safe_title.upper()
        lines.append(
            f"Dialogue: 2,0:00:00.00,0:00:03.50,HookBanner,,0,0,0,,"
            f"{{\\fad(120,280)}}{safe_title}\n"
        )

    if style_name != "none" and words_in_clip:
        for i in range(0, len(words_in_clip), chunk_size):
            chunk = words_in_clip[i : i + chunk_size]
            for active_idx, active_word in enumerate(chunk):
                st = fmt_ass_time(active_word["start"])
                et = fmt_ass_time(max(active_word["start"] + 0.08, active_word["end"]))
                parts = []
                for j, w in enumerate(chunk):
                    txt = w["word"].replace("{", "").replace("}", "")
                    if uppercase:
                        txt = txt.upper()
                    parts.append(colorize_word(txt, j == active_idx, style_name))
                lines.append(f"Dialogue: 1,{st},{et},Default,,0,0,0,,{' '.join(parts)}\n")

    ass_path.write_text("".join(lines), encoding="utf-8")
    return True


def collect_clip_words(segments: list[dict[str, Any]], clip_start: float, clip_end: float) -> list[dict[str, Any]]:
    words_in_clip: list[dict[str, Any]] = []
    for seg in segments:
        if seg["end"] < clip_start or seg["start"] > clip_end:
            continue
        if seg.get("words"):
            for w in seg["words"]:
                if w["end"] > clip_start and w["start"] < clip_end and w["word"]:
                    words_in_clip.append({
                        "word": w["word"],
                        "start": max(0.0, w["start"] - clip_start),
                        "end": min(clip_end - clip_start, w["end"] - clip_start),
                    })
        elif seg.get("text"):
            words_in_clip.append({
                "word": seg["text"],
                "start": max(0.0, seg["start"] - clip_start),
                "end": min(clip_end - clip_start, seg["end"] - clip_start),
            })
    return words_in_clip


def render_clip(
    video_path: Path,
    segments: list[dict[str, Any]],
    clip: dict[str, Any],
    idx: int,
    aspect_ratio: str,
    caption_style: str,
    reframe_mode: str,
    detected_lang: str,
    remove_silence: bool,
    hook_banner: bool,
    progress_bar: bool,
) -> dict[str, Any]:
    out_w, out_h = ASPECT_TARGETS[aspect_ratio]
    start, end = clip["start"], clip["end"]
    raw_duration = end - start

    slug = slugify(clip["title"])
    raw_clip = WORKDIR / f"clip_{idx:02d}_raw.mp4"
    trimmed_clip = WORKDIR / f"clip_{idx:02d}_trim.mp4"
    tracked_v = WORKDIR / f"clip_{idx:02d}_tracked.mp4"
    ass_path = WORKDIR / f"clip_{idx:02d}.ass"
    mp4_name = f"clip_{idx:02d}_{slug}.mp4"
    thumb_name = f"clip_{idx:02d}_{slug}.jpg"
    mp4_path = OUTDIR / mp4_name
    thumb_path = OUTDIR / thumb_name

    # 1. Extract raw clip segment
    run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-i", str(video_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        str(raw_clip),
    ])

    words_in_clip = collect_clip_words(segments, start, end)
    silences_cut = 0.0

    # 2. Optional silence removal + synced word remapping
    if remove_silence:
        keep_intervals = detect_keep_intervals(raw_clip, raw_duration)
        if len(keep_intervals) > 1:
            remove_silences_ffmpeg(raw_clip, trimmed_clip, keep_intervals)
            words_in_clip = remap_words_to_keep_intervals(words_in_clip, keep_intervals)
            new_dur = sum(b - a for a, b in keep_intervals)
            silences_cut = round(max(0.0, raw_duration - new_dur), 2)
            active_clip = trimmed_clip
            print(f"[JUMP CUT] Removed {silences_cut:.2f}s of dead pauses ({len(keep_intervals)} active parts)", flush=True)
        else:
            active_clip = raw_clip
    else:
        active_clip = raw_clip

    clip_w, clip_h, final_dur, _ = get_video_info(active_clip)

    # 3. Analyze faces and select framing strategy
    analysis = analyze_faces(active_clip)
    chosen_mode = reframe_mode
    if reframe_mode == "auto_smart":
        if aspect_ratio == "16:9":
            chosen_mode = "center"
        elif analysis["dual_ratio"] >= 0.25 and out_h >= out_w:
            chosen_mode = "split_screen"
        elif analysis["face_ratio"] >= 0.30:
            chosen_mode = "face_track"
        else:
            chosen_mode = "blur_fit"

    print(
        f"[REFRAME] mode={chosen_mode} (face_ratio={analysis['face_ratio']:.2f}, dual_ratio={analysis['dual_ratio']:.2f})",
        flush=True,
    )

    # 4. Generate ASS subtitles + hook banner
    has_subs = build_ass_subtitles(
        words_in_clip=words_in_clip,
        ass_path=ass_path,
        play_res_x=out_w,
        play_res_y=out_h,
        style_name=caption_style,
        detected_lang=detected_lang,
        hook_title=clip["title"],
        show_hook_banner=hook_banner,
    )

    post_filters = []
    if has_subs:
        escaped_ass = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")
        post_filters.append(f"ass='{escaped_ass}'")
    if progress_bar and final_dur > 0.5:
        bar_h = max(8, int(out_h * 0.006))
        post_filters.append(f"drawbox=x=0:y=0:w=iw:h={bar_h}:color=black@0.35:t=fill")
        post_filters.append(f"drawbox=x=0:y=0:w='iw*min(1,t/{final_dur:.3f})':h={bar_h}:color=#FFE600@0.95:t=fill")

    # 5. Final composite & export
    if chosen_mode == "face_track":
        render_dynamic_face_track(active_clip, tracked_v, analysis, out_w, out_h)
        vf = ",".join(post_filters) if post_filters else "null"
        run_cmd([
            "ffmpeg", "-y",
            "-i", str(tracked_v),
            "-i", str(active_clip),
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(mp4_path),
        ])
    else:
        base_fc, _ = build_reframed_video_filter(clip_w, clip_h, out_w, out_h, chosen_mode, analysis)
        if post_filters:
            fc = f"{base_fc};[vbase]{','.join(post_filters)}[vfinal]"
        else:
            fc = f"{base_fc};[vbase]null[vfinal]"
        run_cmd([
            "ffmpeg", "-y",
            "-i", str(active_clip),
            "-filter_complex", fc,
            "-map", "[vfinal]", "-map", "0:a:0",
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(mp4_path),
        ])

    # 6. Thumbnail
    thumb_time = min(max(0.5, final_dur * 0.15), final_dur)
    run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{thumb_time:.2f}",
        "-i", str(mp4_path),
        "-frames:v", "1", "-q:v", "3",
        str(thumb_path),
    ])

    return {
        **clip,
        "duration": round(final_dur, 2),
        "silences_cut_sec": silences_cut,
        "reframe_used": chosen_mode,
        "file": mp4_name,
        "thumbnail": thumb_name,
        "aspect_ratio": aspect_ratio,
        "caption_style": caption_style,
    }


def write_summary(video_title: str, video_url: str, results: list[dict[str, Any]]) -> None:
    lines = [
        "## OpenCode Opus Clipper Pro Results\n\n",
        f"**Source:** [{video_title}]({video_url})\n\n",
        "| # | Title | Viral Score | Range | Final Dur | Silence Cut | Reframe | File |\n",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |\n",
    ]
    for i, c in enumerate(results, 1):
        lines.append(
            f"| {i} | {c['title']} | {c['viral_score']}/100 | "
            f"{fmt_mmss(c['start'])} - {fmt_mmss(c['end'])} | {c['duration']:.1f}s | "
            f"-{c['silences_cut_sec']:.1f}s | `{c['reframe_used']}` | `{c['file']}` |\n"
        )
    lines.append("\n### Hooks & Reasons\n")
    for i, c in enumerate(results, 1):
        tags = " ".join(c.get("hashtags", []))
        lines.append(
            f"- **Clip {i}: {c['title']}** ({c['viral_score']}/100) — Hook: _{c['hook']}_ "
            f"| Reason: {c['reason']} {tags}\n"
        )
    (OUTDIR / "summary.md").write_text("".join(lines), encoding="utf-8")


def main() -> int:
    video_url = os.environ.get("VIDEO_URL", "").strip()
    if not video_url:
        print("ERROR: VIDEO_URL environment variable is required.", file=sys.stderr)
        return 1

    num_clips = max(1, min(10, int(os.environ.get("NUM_CLIPS", "3") or "3")))
    clip_duration = os.environ.get("CLIP_DURATION", "30-60s")
    aspect_ratio = os.environ.get("ASPECT_RATIO", "9:16")
    reframe_mode = os.environ.get("REFRAME_MODE", "auto_smart")
    caption_style = os.environ.get("CAPTION_STYLE", "opus_pro")
    remove_silence = env_bool("REMOVE_SILENCE", True)
    hook_banner = env_bool("HOOK_BANNER", True)
    progress_bar = env_bool("PROGRESS_BAR", True)
    language = os.environ.get("VIDEO_LANGUAGE", "auto")
    whisper_model = os.environ.get("WHISPER_MODEL", "base")
    opencode_model = os.environ.get("OPENCODE_MODEL", "auto-free")
    custom_prompt = os.environ.get("CUSTOM_PROMPT", "")

    min_dur, max_dur = DURATION_BOUNDS.get(clip_duration, (30, 60))
    if aspect_ratio not in ASPECT_TARGETS:
        aspect_ratio = "9:16"

    OUTDIR.mkdir(parents=True, exist_ok=True)
    WORKDIR.mkdir(parents=True, exist_ok=True)

    video_path, info = download_video(video_url)
    video_title = str(info.get("title") or "Untitled Video")
    src_w, src_h, total_duration, _ = get_video_info(video_path)
    print(f"[VIDEO] {video_title} | {src_w}x{src_h} | {total_duration:.1f}s", flush=True)

    segments, detected_lang = transcribe_video(video_path, whisper_model, language)
    prompt_path = WORKDIR / "transcript_prompt.txt"

    clips = pick_clips_with_opencode(
        prompt_path=prompt_path,
        video_title=video_title,
        total_duration=total_duration,
        num_clips=num_clips,
        min_dur=min_dur,
        max_dur=max_dur,
        model=opencode_model,
        custom_prompt=custom_prompt,
    )

    results = []
    for idx, clip in enumerate(clips, 1):
        print(f"[RENDER] Clip {idx}/{len(clips)}: {clip['title']} ({clip['start']}s -> {clip['end']}s)", flush=True)
        res = render_clip(
            video_path=video_path,
            segments=segments,
            clip=clip,
            idx=idx,
            aspect_ratio=aspect_ratio,
            caption_style=caption_style,
            reframe_mode=reframe_mode,
            detected_lang=detected_lang,
            remove_silence=remove_silence,
            hook_banner=hook_banner,
            progress_bar=progress_bar,
        )
        results.append(res)
        # Save incrementally so partial artifacts are never lost
        (OUTDIR / "clips.json").write_text(
            json.dumps({"source_title": video_title, "source_url": video_url, "clips": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        write_summary(video_title, video_url, results)

    (OUTDIR / "clips.json").write_text(
        json.dumps({"source_title": video_title, "source_url": video_url, "clips": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_summary(video_title, video_url, results)
    print(f"[DONE] Generated {len(results)} clips in {OUTDIR}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
