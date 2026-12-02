import base64
import json
import os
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
from PIL import Image, ImageDraw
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

app = FastAPI(title="Daily Content, Realistic Image & Short Video API")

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


# --- Storage Helpers ---
def default_store() -> dict:
    return {
        "settings": {
            "topics": ["Business growth tips", "Practical tech productivity"],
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


def _normalize_schema(parsed: dict, topic: str) -> GeneratedContentSchema:
    hashtags = parsed.get("hashtags") or []
    if isinstance(hashtags, str):
        hashtags = [t.strip() for t in hashtags.split() if t.strip()]

    return GeneratedContentSchema(
        hook=str(parsed.get("hook") or f"Focus on {topic} today"),
        caption=str(parsed.get("caption") or f"Key takeaways about {topic}."),
        hashtags=[str(h) for h in hashtags][:6],
        realistic_image_prompt=str(
            parsed.get("realistic_image_prompt")
            or f"Realistic real-world photograph specifically showing {topic}, natural daylight, authentic textures, no text or watermark"
        ),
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
    img.save(buffered, format="JPEG", quality=85, optimize=True)
    b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def _fetch_realistic_photo_via_web(prompt_text: str) -> Optional[bytes]:
    encoded_prompt = urllib.parse.quote(prompt_text[:300])
    seed = uuid.uuid4().int % 1000000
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
    img = Image.new("RGB", (800, 1000), color=(32, 41, 56))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 760, 960], outline=(148, 163, 184), width=3)
    draw.text((80, 460), f"Topic: {topic[:45]}", fill=(241, 245, 249))
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=80)
    b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def _generate_short_video_data_url(image_data_url: str, duration_sec: int = 6) -> Optional[str]:
    """Creates a lightweight vertical 9:16 MP4 short video from the image using ffmpeg if available."""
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
        # 720x1280 vertical short video dimensions for fast low-memory encoding
        canvas = Image.new("RGB", (720, 1280), color=(15, 23, 42))
        resized = img.copy()
        resized.thumbnail((720, 1080))
        x = (720 - resized.width) // 2
        y = (1280 - resized.height) // 2
        canvas.paste(resized, (x, y))

        with tempfile.TemporaryDirectory() as tmpdir:
            in_jpg = Path(tmpdir) / "frame.jpg"
            out_mp4 = Path(tmpdir) / "short.mp4"
            canvas.save(in_jpg, format="JPEG", quality=85)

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
                "scale=720:1280,zoompan=z='min(zoom+0.0008,1.12)':d=150:s=720x1280:fps=25",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "ultrafast",
                "-crf",
                "28",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            if out_mp4.exists() and out_mp4.stat().st_size > 1000:
                mp4_b64 = base64.b64encode(out_mp4.read_bytes()).decode("utf-8")
                return f"data:video/mp4;base64,{mp4_b64}"
    except Exception as exc:
        print(f"[Short video skipped] {type(exc).__name__}: {exc}", flush=True)
    return None


# --- Text & Image Generators ---
def _build_post_prompt(topic: str, slot: int, all_topics: List[str]) -> str:
    slot_angle = (
        "practical morning action tip and real-world example"
        if slot == 1
        else "deeper insight, common mistake to avoid, and takeaway"
    )
    other_topics = [t for t in all_topics if t != topic]
    avoid_clause = (
        f"Do NOT drift into unrelated topics such as: {', '.join(other_topics[:4])}."
        if other_topics
        else "Stay strictly focused on the given topic."
    )

    return f"""
    You are creating a social media post strictly about THIS exact topic: "{topic}".
    Slot #{slot} focus: {slot_angle}.

    Strict Rules:
    1. Every single sentence in "hook", "caption", and "realistic_image_prompt" MUST be directly about "{topic}".
    2. {avoid_clause}
    3. Do NOT write generic motivational quotes or unrelated advice unless it directly explains or demonstrates "{topic}".
    4. If "{topic}" is written in Bengali (Bangla), write the "hook" and "caption" in natural, clear Bengali (with relevant hashtags and an English "realistic_image_prompt" for best photo generation). If "{topic}" is in English, write in clear English.
    5. "realistic_image_prompt" must describe a real-world photograph specifically showing "{topic}" in action, with natural lighting, authentic textures, realistic camera lens, no cartoon, no 3D render, no text or watermark.

    Return ONLY valid JSON with these exact keys:
    {{
      "hook": "short engaging hook directly about {topic}",
      "caption": "clear practical post body directly focused on {topic}",
      "hashtags": ["#relevantTag1", "#relevantTag2", "#relevantTag3", "#relevantTag4"],
      "realistic_image_prompt": "detailed real-world photograph specifically depicting {topic}"
    }}
    """


def _generate_via_gemini(prompt: str, topic: str) -> GeneratedContentSchema:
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
    return _normalize_schema(parsed, topic)


def _generate_via_openrouter(prompt: str, topic: str) -> GeneratedContentSchema:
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
    return _normalize_schema(parsed, topic)


def generate_text_and_prompt(
    topic: str,
    slot: int,
    all_topics: Optional[List[str]] = None,
) -> GeneratedContentSchema:
    prompt = _build_post_prompt(
        topic=topic,
        slot=slot,
        all_topics=all_topics or [topic],
    )
    errors = []

    if gemini_client:
        try:
            return _generate_via_gemini(prompt, topic)
        except Exception as exc:
            print(f"[Gemini text fallback] {type(exc).__name__}: {exc}", flush=True)
            errors.append(f"Gemini: {exc}")

    if OPENROUTER_API_KEY:
        try:
            return _generate_via_openrouter(prompt, topic)
        except Exception as exc:
            print(f"[OpenRouter text error] {type(exc).__name__}: {exc}", flush=True)
            errors.append(f"OpenRouter: {exc}")

    raise RuntimeError(" | ".join(errors) if errors else "No text generator available.")


def generate_realistic_image_data_url(image_prompt: str, topic: str) -> str:
    final_prompt = (
        f"Authentic real-world photograph specifically about '{topic}', natural daylight, "
        f"realistic textures, natural depth of field, no text, no watermark: {image_prompt}"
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
        "service": "Daily Content, Realistic Image & Short Video API",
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
def update_settings(payload: SettingsPayload):
    cleaned_topics = [t.strip() for t in payload.topics if t.strip()]
    if not cleaned_topics:
        raise HTTPException(status_code=400, detail="At least one valid topic is required.")

    store = load_store()
    store["settings"] = {
        "topics": cleaned_topics,
        "slot_1_time": payload.slot_1_time,
        "slot_2_time": payload.slot_2_time,
        "reminder_enabled": payload.reminder_enabled,
    }
    save_store(store)
    return {"message": "Settings updated", "settings": store["settings"]}


@app.get("/api/contents/today")
def get_today_contents():
    today_str = datetime.now().strftime("%Y-%m-%d")
    store = load_store()
    today_items = [item for item in store["contents"] if item.get("date") == today_str]
    return {"date": today_str, "items": today_items}


@app.patch("/api/contents/{content_id}/posted")
def mark_as_posted(content_id: str):
    store = load_store()
    for item in store["contents"]:
        if item.get("id") == content_id:
            item["status"] = "posted"
            item["posted_at"] = datetime.now().isoformat()
            save_store(store)
            return {"message": "Marked as posted", "item": item}
    raise HTTPException(status_code=404, detail="Content item not found.")


@app.post("/api/cron/generate")
def run_scheduled_generation(
    slot: int = 1,
    x_cron_secret: Optional[str] = Header(default=None),
):
    if x_cron_secret != CRON_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized cron trigger")

    if slot not in (1, 2):
        raise HTTPException(status_code=400, detail="Slot must be 1 or 2.")

    store = load_store()
    topics = [t.strip() for t in store["settings"].get("topics", []) if str(t).strip()]
    if not topics:
        raise HTTPException(status_code=400, detail="No topics configured.")

    today_str = datetime.now().strftime("%Y-%m-%d")
    topic = topics[(slot - 1) % len(topics)]

    try:
        content_data = generate_text_and_prompt(
            topic=topic,
            slot=slot,
            all_topics=topics,
        )
        image_data_url = generate_realistic_image_data_url(
            content_data.realistic_image_prompt,
            topic=topic,
        )
        video_data_url = _generate_short_video_data_url(image_data_url, duration_sec=6)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)}",
        )

    hashtags_formatted = " ".join(
        tag if tag.startswith("#") else f"#{tag}" for tag in content_data.hashtags
    )
    full_caption = f"{content_data.hook}\n\n{content_data.caption}\n\n{hashtags_formatted}".strip()

    new_item = {
        "id": uuid.uuid4().hex[:10],
        "date": today_str,
        "slot": slot,
        "topic": topic,
        "caption": full_caption,
        "image_data_url": image_data_url,
        "video_data_url": video_data_url,
        "status": "ready",
        "created_at": datetime.now().isoformat(),
    }

    store["contents"].append(new_item)
    save_store(store)
    return {"status": "success", "item": new_item}
