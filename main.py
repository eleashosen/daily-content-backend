import base64
import json
import os
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel

# --- Environment & Model Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
CRON_SECRET = os.getenv("CRON_SECRET", "change-this-secret-token").strip()

TEXT_MODEL = os.getenv("TEXT_MODEL", "gemini-3.8-flash").strip()
IMAGE_MODELS = [
    os.getenv("IMAGE_MODEL", "gemini-2.5-flash-image").strip(),
    TEXT_MODEL,
]

DATA_FILE = Path("data.json")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(title="Daily Content & Realistic Image API")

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


# --- Gemini Generators ---
def generate_text_and_prompt(topic: str, slot: int) -> GeneratedContentSchema:
    prompt = f"""
    Create a social media post for Slot #{slot} based on this topic: "{topic}".
    Write an engaging hook, a clear practical caption, 4 to 6 relevant hashtags,
    and a detailed realistic_image_prompt describing a real-world photograph matching the post.

    Strict rules for realistic_image_prompt:
    - Real-world candid or editorial photograph, natural lighting, authentic textures, realistic camera lens and depth of field.
    - No cartoon, illustration, anime, or 3D render style.
    - No text, watermarks, or random letters inside the image.
    """
    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GeneratedContentSchema,
        ),
    )
    if not response.text:
        raise RuntimeError("Empty text response from Gemini model.")
    return GeneratedContentSchema.model_validate_json(response.text)


def generate_realistic_image_data_url(image_prompt: str) -> str:
    final_prompt = (
        f"Generate an authentic real-world photograph, natural daylight, "
        f"realistic textures, natural depth of field, no text, no watermark: {image_prompt}"
    )

    last_error: Optional[Exception] = None
    seen_models = set()

    for model_name in IMAGE_MODELS:
        if not model_name or model_name in seen_models:
            continue
        seen_models.add(model_name)

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=final_prompt,
            )
            image_bytes = _extract_image_bytes(response)
            if image_bytes:
                return _bytes_to_jpeg_data_url(image_bytes)
            last_error = RuntimeError(f"No image returned by model {model_name}")
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Failed to generate realistic image: {last_error}")


# --- API Routes ---
@app.get("/")
def root_status():
    return {
        "service": "Daily Content & Realistic Image API",
        "status": "running",
        "text_model": TEXT_MODEL,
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
    topics = store["settings"].get("topics", [])
    if not topics:
        raise HTTPException(status_code=400, detail="No topics configured.")

    today_str = datetime.now().strftime("%Y-%m-%d")
    topic = topics[(slot - 1) % len(topics)]

    try:
        content_data = generate_text_and_prompt(topic=topic, slot=slot)
        image_data_url = generate_realistic_image_data_url(content_data.realistic_image_prompt)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(exc)}")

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
        "status": "ready",
        "created_at": datetime.now().isoformat(),
    }

    store["contents"].append(new_item)
    save_store(store)
    return {"status": "success", "item": new_item}
