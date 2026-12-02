import base64
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel

# --- Environment & Model Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
CRON_SECRET = os.getenv("CRON_SECRET", "change-this-secret-token").strip()

TEXT_MODEL = os.getenv("TEXT_MODEL", "gemini-3.8-flash").strip()
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-2.5-flash-image").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()
ENABLE_SHORT_VIDEO = os.getenv("ENABLE_SHORT_VIDEO", "true").strip().lower() == "true"

DATA_FILE = Path("data.json")

if not GEMINI_API_KEY and not OPENROUTER_API_KEY:
    raise RuntimeError("At least one of GEMINI_API_KEY or OPENROUTER_API_KEY must be set.")

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

app = FastAPI(title="Daily Content, Dynamic Motion & Short Video API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Data Models ---
class SettingsPayload(BaseModel):
    topics: List[str]
    slot_1_time: str = "09:00"
    slot_2_time: str = "16:00"
    reminder_enabled: bool = True


class GeneratedContentSchema(BaseModel):
    hook: str
    caption: str
    hashtags: List[str]
    realistic_image_prompt: str
    motion_prompt: str


# --- Storage Helpers ---
def default_store() -> dict:
    return {
        "settings": {
            "topics": ["রোমান্টিক", "Business growth tips"],
            "slot_1_time": "09:00",
            "slot_2_time": "16:00",
            "reminder_enabled": True,
        },
        "contents": [],
    }


def load_store() -> dict:
    if not DATA_FILE.exists():
        data = default_store()
        save_store(data)
        return data
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "settings" not in data or "contents" not in data:
            data = default_store()
            save_store(data)
        return data
    except Exception:
        data = default_store()
        save_store(data)
        return data


def save_store(data: dict) -> None:
    DATA_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _extract_json_block(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _pick_random_scene_angle(topic: str, slot: int, recent_topics_or_hooks: List[str]) -> dict:
    rng = random.SystemRandom()
    is_romantic = "রোমান্টিক" in topic or "romantic" in topic.lower()

    if is_romantic:
        variations = [
            {
                "scene": "a young man and young woman sitting across a cozy wooden cafe table with steaming coffee cups, smiling softly, leaning in slightly, and sharing an affectionate romantic moment",
                "lighting": "warm golden afternoon sunlight through cafe glass with soft bokeh lights",
                "movement": "slow camera push-in, gentle coffee steam rising, soft warm light shifts, natural smiling expressions and hand gesture",
                "angle": "medium two-shot across the coffee table",
            },
            {
                "scene": "a young man and young woman sharing coffee at a quiet window booth in a restaurant, laughing gently and expressing deep affection and warmth",
                "lighting": "soft evening ambient cafe lamps and warm golden highlights",
                "movement": "smooth lateral camera pan, subtle head tilt and warm smile, rising coffee aroma/steam, shifting bokeh background",
                "angle": "over-the-table candid medium shot",
            },
            {
                "scene": "a young man and young woman holding warm coffee mugs at an intimate corner table, exchanging a tender loving glance and quiet conversation",
                "lighting": "soft natural daylight with warm amber reflections on ceramic cups",
                "movement": "gentle dolly-in motion, expressive eye contact and soft smile, delicate floating light dust/bokeh",
                "angle": "intimate medium close-up across the table",
            },
        ]
    else:
        variations = [
            {
                "scene": f"real-world action scene showing {topic} in progress with authentic people, tools, and natural environment",
                "lighting": "crisp natural daylight with balanced shadows",
                "movement": "dynamic tracking camera movement, active hands/objects in motion, subtle depth shift",
                "angle": "dynamic medium action shot",
            },
            {
                "scene": f"close-up to medium real-world story of {topic} unfolding naturally in a practical setting",
                "lighting": "warm directional light highlighting real textures",
                "movement": "smooth camera glide, continuous subject movement, lively environmental motion",
                "angle": "angled storytelling medium shot",
            },
        ]

    choice = rng.choice(variations)
    nonce = rng.randint(10000, 999999)
    recent_hint = (
        f"Avoid repeating these recent hooks/phrases: {' | '.join(recent_topics_or_hooks[-4:])}"
        if recent_topics_or_hooks
        else "Make this completely fresh and original."
    )
    return {
        **choice,
        "nonce": nonce,
        "slot_focus": "fresh morning spark & action" if slot == 1 else "deeper emotional/practical story",
        "recent_hint": recent_hint,
    }


def _normalize_schema(parsed: dict, topic: str, angle: dict) -> GeneratedContentSchema:
    hashtags = parsed.get("hashtags") or []
    if isinstance(hashtags, str):
        hashtags = [t.strip() for t in hashtags.split() if t.strip()]

    default_photo_prompt = (
        f"Candid real-world photograph taken with a real 35mm camera showing {angle['scene']}, "
        f"{angle['lighting']}, {angle['angle']}, authentic skin and coffee textures, natural depth of field, "
        f"no cartoon, no 3D render, no text or watermark"
    )
    default_motion_prompt = (
        f"Animated motion sequence based on {topic}: {angle['movement']}, "
        f"fluid continuous movement throughout every second, no static freeze"
    )

    return GeneratedContentSchema(
        hook=str(parsed.get("hook") or f"{topic} — নতুন মুহূর্ত #{angle['nonce']}"),
        caption=str(
            parsed.get("caption")
            or f"{angle['scene'].capitalize()}. {angle['lighting'].capitalize()}."
        ),
        hashtags=[str(h) for h in hashtags][:6],
        realistic_image_prompt=str(parsed.get("realistic_image_prompt") or default_photo_prompt),
        motion_prompt=str(parsed.get("motion_prompt") or default_motion_prompt),
    )


def _extract_image_bytes(response) -> Optional[bytes]:
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                raw_data = inline_data.data
                if isinstance(raw_data, bytes):
                    return raw_data
                if isinstance(raw_data, str):
                    try:
                        return base64.b64decode(raw_data)
                    except Exception:
                        continue
    return None


def _bytes_to_jpeg_data_url(image_bytes: bytes) -> str:
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((1080, 1350))
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=88, optimize=True)
    b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def _fetch_realistic_photo_via_web(prompt_text: str) -> Optional[bytes]:
    encoded_prompt = urllib.parse.quote(prompt_text[:320])
    seed = random.SystemRandom().randint(1, 9999999)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width=1080&height=1350&seed={seed}&nologo=true"
    )
    req = urllib.request.Request(
        url=url,
        headers={
            "User-Agent": "Mozilla/5.0 (DailyContentStudio/1.0)",
            "Accept": "image/*",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
            if raw and len(raw) > 2000:
                Image.open(BytesIO(raw)).verify()
                return raw
    except Exception as exc:
        print(f"[Web realistic image fallback] {type(exc).__name__}: {exc}", flush=True)
    return None


def _fallback_photo_data_url(topic: str) -> str:
    # Create a rich gradient atmospheric background with soft bokeh instead of a plain flat box
    w, h = 900, 1125
    img = Image.new("RGB", (w, h), color=(36, 20, 28))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        ratio = y / max(1, h - 1)
        r = int(46 * (1 - ratio) + 22 * ratio)
        g = int(22 * (1 - ratio) + 16 * ratio)
        b = int(34 * (1 - ratio) + 32 * ratio)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    rng = random.SystemRandom()
    for _ in range(18):
        cx = rng.randint(60, w - 60)
        cy = rng.randint(80, h - 80)
        rad = rng.randint(35, 110)
        tint = (
            min(255, 120 + rng.randint(0, 90)),
            min(255, 65 + rng.randint(0, 65)),
            min(255, 95 + rng.randint(0, 75)),
        )
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=tint)

    img = img.filter(ImageFilter.GaussianBlur(radius=28))
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=86)
    b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def _generate_short_video_data_url(image_data_url: str, duration_sec: int = 8) -> Optional[str]:
    if not ENABLE_SHORT_VIDEO:
        return None
    if not shutil.which("ffmpeg"):
        return None
    if not image_data_url or "," not in image_data_url:
        return None

    try:
        b64_part = image_data_url.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_part)
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        # Oversized source image so pan/drift across frames has real motion without black edges
        pan_canvas = Image.new("RGB", (1080, 1620), color=(28, 18, 24))
        fitted = img.copy()
        fitted.thumbnail((1080, 1620))
        px = (1080 - fitted.width) // 2
        py = (1620 - fitted.height) // 2
        pan_canvas.paste(fitted, (px, py))

        with tempfile.TemporaryDirectory() as tmpdir:
            in_jpg = Path(tmpdir) / "frame.jpg"
            out_mp4 = Path(tmpdir) / "short.mp4"
            pan_canvas.save(in_jpg, format="JPEG", quality=88)

            fps = 24
            total_frames = duration_sec * fps
            # Continuous horizontal + vertical drift + subtle zoom oscillation
            vf = (
                f"scale=1080:1620,"
                f"crop=720:1280:"
                f"x='180+140*sin(2*PI*t/{duration_sec})':"
                f"y='170+130*cos(2*PI*t/{duration_sec})',"
                f"scale=720:1280,fps={fps}"
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(in_jpg),
                "-t",
                str(duration_sec),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-crf",
                "26",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=50)
            if out_mp4.exists() and out_mp4.stat().st_size > 1000:
                mp4_b64 = base64.b64encode(out_mp4.read_bytes()).decode("utf-8")
                return f"data:video/mp4;base64,{mp4_b64}"
    except Exception as exc:
        print(f"[Short video skipped] {type(exc).__name__}: {exc}", flush=True)
    return None


# --- Text & Image Generators ---
def _build_post_prompt(topic: str, slot: int, all_topics: List[str], angle: dict) -> str:
    other_topics = [t for t in all_topics if t != topic]
    avoid_clause = (
        f"Do NOT drift into unrelated topics such as: {', '.join(other_topics[:4])}."
        if other_topics
        else "Stay strictly focused on this exact topic."
    )

    return f"""
    Generate a fresh, randomly varied social media post strictly for topic: "{topic}".
    Random variation ID: {angle['nonce']}
    Slot #{slot} focus: {angle['slot_focus']}
    Scene idea: {angle['scene']}
    Lighting & mood: {angle['lighting']}
    Animation / movement idea: {angle['movement']}
    {angle['recent_hint']}

    Strict Rules:
    1. Everything in "hook", "caption", "realistic_image_prompt", and "motion_prompt" MUST be directly about "{topic}" and make this generation distinct every time.
    2. {avoid_clause}
    3. Write "hook" and "caption" in natural, heartfelt Bengali when "{topic}" is in Bengali (or English if "{topic}" is in English).
    4. "realistic_image_prompt" MUST be in English and describe a realistic real-camera photograph (authentic lighting, real textures, natural depth of field, NO cartoon, NO 3D render, NO text or watermark).
    5. "motion_prompt" MUST be in English and describe continuous animated movement across the scene (camera pan/zoom, expressive action, ambient motion).

    Return ONLY valid JSON with these exact keys:
    {{
      "hook": "fresh catchy hook for {topic}",
      "caption": "natural post caption matching the scene and {topic}",
      "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4"],
      "realistic_image_prompt": "real camera photo description",
      "motion_prompt": "continuous animated movement description"
    }}
    """


def _generate_via_gemini(prompt: str, topic: str, angle: dict) -> GeneratedContentSchema:
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    response = gemini_client.models.generate_content(
        model=TEXT_MODEL,
        contents=prompt,
    )
    raw_text = getattr(response, "text", None) or ""
    if not raw_text.strip():
        raise RuntimeError("Empty text response from Gemini.")
    parsed = _extract_json_block(raw_text)
    return _normalize_schema(parsed, topic, angle)


def _generate_via_openrouter(prompt: str, topic: str, angle: dict) -> GeneratedContentSchema:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url="https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://daily-content-backend-1.onrender.com",
            "X-Title": "Daily Content Backend",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {err_body}") from exc

    choices = body.get("choices") or []
    message = (choices[0].get("message") if choices else {}) or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not str(content).strip():
        raise RuntimeError("Empty text response from OpenRouter.")

    parsed = _extract_json_block(str(content))
    return _normalize_schema(parsed, topic, angle)


def generate_text_and_prompt(
    topic: str,
    slot: int,
    all_topics: Optional[List[str]] = None,
    recent_hooks: Optional[List[str]] = None,
) -> GeneratedContentSchema:
    angle = _pick_random_scene_angle(
        topic=topic,
        slot=slot,
        recent_topics_or_hooks=recent_hooks or [],
    )
    prompt = _build_post_prompt(
        topic=topic,
        slot=slot,
        all_topics=all_topics or [topic],
        angle=angle,
    )
    errors = []

    if gemini_client:
        try:
            return _generate_via_gemini(prompt, topic, angle)
        except Exception as exc:
            print(f"[Gemini text fallback -> trying OpenRouter] {type(exc).__name__}: {exc}", flush=True)
            errors.append(f"Gemini: {exc}")

    if OPENROUTER_API_KEY:
        try:
            return _generate_via_openrouter(prompt, topic, angle)
        except Exception as exc:
            print(f"[OpenRouter text error] {type(exc).__name__}: {exc}", flush=True)
            errors.append(f"OpenRouter: {exc}")

    raise RuntimeError(" | ".join(errors) if errors else "No text generator available.")


def generate_realistic_image_data_url(image_prompt: str, topic: str) -> str:
    final_prompt = (
        f"Candid real-world photograph taken with a real camera, authentic natural lighting, "
        f"real textures, natural depth of field, no cartoon, no 3D render, no text, no watermark: {image_prompt}"
    )

    if gemini_client:
        for model_name in [IMAGE_MODEL, TEXT_MODEL]:
            if not model_name:
                continue
            try:
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=final_prompt,
                )
                image_bytes = _extract_image_bytes(response)
                if image_bytes:
                    return _bytes_to_jpeg_data_url(image_bytes)
            except Exception as exc:
                print(f"[Image model {model_name} skipped] {type(exc).__name__}: {exc}", flush=True)
                continue

    web_bytes = _fetch_realistic_photo_via_web(final_prompt)
    if web_bytes:
        return _bytes_to_jpeg_data_url(web_bytes)

    return _fallback_photo_data_url(topic)


# --- API Routes ---
@app.get("/")
def root_status():
    return {
        "service": "Daily Content, Dynamic Motion & Short Video API",
        "status": "running",
        "gemini_enabled": bool(gemini_client),
        "openrouter_enabled": bool(OPENROUTER_API_KEY),
        "short_video_enabled": ENABLE_SHORT_VIDEO,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "text_model": TEXT_MODEL,
        "openrouter_model": OPENROUTER_MODEL,
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/settings")
def get_settings():
    store = load_store()
    return store["settings"]


@app.post("/api/settings")
def update_sett
