"""
MCP Server: Media Generation Tools
====================================
Gives Claude Code direct access to:
  - Seedream 5.0 / 4.5 / 4.0 image generation (BytePlus Ark)
  - Seedance 2.0 video generation (text-to-video, image-to-video, editing, etc.)
  - Seedream multi-image blending for virtual try-on
  - Image upload to imgur (for public URLs)
  - TTS via OpenAI

Run:  python media_tools_mcp.py
"""

import base64
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("media-tools")

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _upload_to_imgur(image_bytes: bytes) -> str:
    import requests
    resp = requests.post(
        "https://api.imgur.com/3/image",
        headers={"Authorization": "Client-ID 546c25a59c58ad7"},
        data={"image": base64.b64encode(image_bytes).decode(), "type": "base64"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["data"]["link"]


# Seedream model name mapping
SEEDREAM_MODELS = {
    "seedream-5-0": "seedream-5-0-260128",
    "seedream-4-5": "seedream-4-5",
    "seedream-4-0": "seedream-4-0",
}


def _get_ark_client():
    """Create a BytePlus Ark client for Seedream image generation."""
    from byteplussdkarkruntime import Ark
    ark_key = os.environ.get("ARK_API_KEY")
    if not ark_key:
        raise RuntimeError("ARK_API_KEY not set in environment")
    return Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=ark_key,
    )


def _to_image_ref(url_or_path: str) -> str:
    """Convert a local file path to a data URI, or return URLs as-is."""
    if url_or_path.startswith(("http://", "https://", "data:")):
        return url_or_path
    p = Path(url_or_path)
    if p.exists():
        img_bytes = p.read_bytes()
        ext = p.suffix.lower().lstrip(".")
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp"}.get(ext, "jpeg")
        return f"data:image/{mime};base64," + base64.b64encode(img_bytes).decode()
    return url_or_path


@mcp.tool()
def generate_image(prompt: str, model: str = "seedream-5-0", size: str = "2k") -> str:
    """Generate an image with Seedream 5.0 (default) or other Seedream models.
    Returns the local file path and a public imgur URL you can use for video generation.

    Args:
        prompt: Description of the image to generate
        model: "seedream-5-0" (default), "seedream-4-5", or "seedream-4-0"
        size: "1k", "2k" (default), "3k", "4k", or pixel dims like "2048x2048".
    """
    if model not in SEEDREAM_MODELS:
        return f"Error: Unknown model '{model}'. Use seedream-5-0, seedream-4-5, or seedream-4-0."

    client = _get_ark_client()
    ark_model = SEEDREAM_MODELS[model]
    response = client.images.generate(
        model=ark_model,
        prompt=prompt,
        size=size,
        response_format="b64_json",
        watermark=False,
    )
    img_b64 = response.data[0].b64_json
    img_bytes = base64.b64decode(img_b64)

    img_id = uuid.uuid4().hex[:8]
    img_path = OUTPUT_DIR / f"mcp_img_{img_id}.png"
    img_path.write_bytes(img_bytes)

    data_uri = "data:image/jpeg;base64," + base64.b64encode(img_bytes).decode()

    return f"Image saved: {img_path}\nData URI (for video first_frame): {data_uri[:80]}...\nModel: {model}"


@mcp.tool()
def generate_video(
    prompt: str,
    image_urls: list[dict] | None = None,
    video_urls: list[dict] | None = None,
    audio_urls: list[dict] | None = None,
    duration: int = 5,
    ratio: str = "16:9",
    generate_audio: bool = True,
    model: str = "dreamina-seedance-2-0-fast-260128",
) -> str:
    """Generate a video with Seedance 2.0 via BytePlus Ark.

    Supports:
    - Text-to-video: just provide prompt
    - Image-to-video: provide image_urls with role "first_frame", "last_frame", or "reference_image"
    - Video editing: provide video_urls with role "reference_video" + edit instructions in prompt
    - Video extension: provide a video_url to extend
    - Video stitching: provide multiple video_urls (up to 3)
    - Audio reference: provide audio_urls with role "reference_audio"
    - Multi-reference: combine any of the above

    Args:
        prompt: Text description or editing instructions
        image_urls: List of {"url": "...", "role": "first_frame|last_frame|reference_image"}
        video_urls: List of {"url": "...", "role": "reference_video"}
        audio_urls: List of {"url": "...", "role": "reference_audio"}
        duration: Duration in seconds (4-15, default 5)
        ratio: "16:9", "9:16", "1:1", "4:3", "3:4", "21:9", or "adaptive"
        generate_audio: Whether to generate synchronized audio
        model: "dreamina-seedance-2-0-fast-260128" (fast) or "dreamina-seedance-2-0-260128" (quality)
    """
    from byteplussdkarkruntime import Ark
    import requests

    ark_key = os.environ.get("ARK_API_KEY")
    if not ark_key:
        return "Error: ARK_API_KEY not set in .env"

    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=ark_key,
    )

    content = []
    if prompt:
        content.append({"type": "text", "text": prompt})
    for img in (image_urls or []):
        item = {"type": "image_url", "image_url": {"url": img["url"]}}
        if img.get("role"):
            item["role"] = img["role"]
        content.append(item)
    for vid in (video_urls or []):
        item = {"type": "video_url", "video_url": {"url": vid["url"]}}
        if vid.get("role"):
            item["role"] = vid["role"]
        content.append(item)
    for aud in (audio_urls or []):
        item = {"type": "audio_url", "audio_url": {"url": aud["url"]}}
        if aud.get("role"):
            item["role"] = aud["role"]
        content.append(item)

    create_result = client.content_generation.tasks.create(
        model=model,
        content=content,
        generate_audio=generate_audio,
        ratio=ratio,
        duration=duration,
        watermark=False,
    )
    task_id = create_result.id

    for i in range(60):
        time.sleep(10)
        get_result = client.content_generation.tasks.get(task_id=task_id)
        if get_result.status == "succeeded":
            video_url = get_result.content.video_url
            video_bytes = requests.get(video_url, timeout=120).content
            vid_id = uuid.uuid4().hex[:8]
            vid_path = OUTPUT_DIR / f"mcp_vid_{vid_id}.mp4"
            vid_path.write_bytes(video_bytes)
            return f"Video saved: {vid_path}\nRemote URL: {video_url}\nModel: {model}\nDuration: {duration}s\nRatio: {ratio}"
        if get_result.status == "failed":
            return f"Error: Seedance generation failed: {get_result.error}"

    return "Error: Seedance generation timed out (10 minutes)"


def _generate_single_video(
    request: dict,
    index: int,
    ark_key: str,
) -> dict:
    """Internal helper: generate one video and return a result dict.

    This runs inside a thread so it must not share mutable state.
    """
    from byteplussdkarkruntime import Ark
    import requests

    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=ark_key,
    )

    prompt = request.get("prompt", "")
    image_urls = request.get("image_urls") or []
    video_urls = request.get("video_urls") or []
    audio_urls = request.get("audio_urls") or []
    duration = request.get("duration", 5)
    ratio = request.get("ratio", "16:9")
    generate_audio = request.get("generate_audio", True)
    model = request.get("model", "dreamina-seedance-2-0-fast-260128")

    content = []
    if prompt:
        content.append({"type": "text", "text": prompt})
    for img in image_urls:
        item = {"type": "image_url", "image_url": {"url": img["url"]}}
        if img.get("role"):
            item["role"] = img["role"]
        content.append(item)
    for vid in video_urls:
        item = {"type": "video_url", "video_url": {"url": vid["url"]}}
        if vid.get("role"):
            item["role"] = vid["role"]
        content.append(item)
    for aud in audio_urls:
        item = {"type": "audio_url", "audio_url": {"url": aud["url"]}}
        if aud.get("role"):
            item["role"] = aud["role"]
        content.append(item)

    try:
        create_result = client.content_generation.tasks.create(
            model=model,
            content=content,
            generate_audio=generate_audio,
            ratio=ratio,
            duration=duration,
            watermark=False,
        )
        task_id = create_result.id
    except Exception as e:
        return {"index": index, "status": "failed", "error": f"Task creation failed: {e}"}

    # Poll until done
    for _ in range(60):
        time.sleep(10)
        try:
            get_result = client.content_generation.tasks.get(task_id=task_id)
        except Exception as e:
            return {"index": index, "status": "failed", "error": f"Polling error: {e}"}

        if get_result.status == "succeeded":
            video_url = get_result.content.video_url
            try:
                video_bytes = requests.get(video_url, timeout=120).content
                vid_id = uuid.uuid4().hex[:8]
                vid_path = OUTPUT_DIR / f"mcp_vid_{vid_id}.mp4"
                vid_path.write_bytes(video_bytes)
                return {
                    "index": index,
                    "status": "succeeded",
                    "file": str(vid_path),
                    "remote_url": video_url,
                    "model": model,
                    "duration": duration,
                    "ratio": ratio,
                    "prompt": prompt[:80],
                }
            except Exception as e:
                return {"index": index, "status": "failed", "error": f"Download failed: {e}", "remote_url": video_url}

        if get_result.status == "failed":
            return {"index": index, "status": "failed", "error": str(get_result.error)}

    return {"index": index, "status": "failed", "error": "Timed out (10 minutes)"}


@mcp.tool()
def batch_generate_videos(requests_json: str) -> str:
    """Generate multiple videos in parallel with Seedance 2.0 (up to 5 at once).

    Each request in the list follows the same schema as generate_video.

    Args:
        requests_json: A JSON string containing a list of video generation requests.
            Each request is an object with these fields:
            - prompt (str, required): Text description or editing instructions
            - image_urls (list, optional): [{"url": "...", "role": "first_frame|last_frame|reference_image"}]
            - video_urls (list, optional): [{"url": "...", "role": "reference_video"}]
            - audio_urls (list, optional): [{"url": "...", "role": "reference_audio"}]
            - duration (int, optional): 4-15 seconds, default 5
            - ratio (str, optional): "16:9", "9:16", "1:1", etc. Default "16:9"
            - generate_audio (bool, optional): default True
            - model (str, optional): "dreamina-seedance-2-0-fast-260128" (fast) or "dreamina-seedance-2-0-260128" (quality)

            Example:
            [
                {"prompt": "A cat surfing a wave", "duration": 5},
                {"prompt": "A dog skateboarding in a park", "ratio": "1:1"},
                {"prompt": "Aerial view of mountains at sunset", "duration": 10}
            ]
    """
    MAX_PARALLEL = 5

    ark_key = os.environ.get("ARK_API_KEY")
    if not ark_key:
        return "Error: ARK_API_KEY not set in .env"

    try:
        video_requests = json.loads(requests_json)
    except json.JSONDecodeError as e:
        return f"Error: Invalid JSON in requests_json: {e}"

    if not isinstance(video_requests, list) or len(video_requests) == 0:
        return "Error: requests_json must be a non-empty JSON list of request objects"

    if len(video_requests) > MAX_PARALLEL:
        return f"Error: Maximum {MAX_PARALLEL} parallel requests allowed, got {len(video_requests)}"

    results = []
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as executor:
        futures = {
            executor.submit(_generate_single_video, req, idx, ark_key): idx
            for idx, req in enumerate(video_requests)
        }
        for future in as_completed(futures):
            results.append(future.result())

    # Sort by original request index for deterministic output
    results.sort(key=lambda r: r["index"])

    succeeded = [r for r in results if r["status"] == "succeeded"]
    failed = [r for r in results if r["status"] == "failed"]

    lines = [f"Batch video generation complete: {len(succeeded)}/{len(results)} succeeded\n"]
    for r in results:
        i = r["index"]
        if r["status"] == "succeeded":
            lines.append(
                f"[{i}] SUCCEEDED  file={r['file']}  remote={r['remote_url']}  "
                f"model={r['model']}  duration={r['duration']}s  ratio={r['ratio']}  "
                f"prompt=\"{r['prompt']}\""
            )
        else:
            lines.append(f"[{i}] FAILED  error={r['error']}")

    return "\n".join(lines)


def _generate_single_image(
    request: dict,
    index: int,
) -> dict:
    """Internal helper: generate one image and return a result dict."""
    prompt = request.get("prompt", "")
    model = request.get("model", "seedream-5-0")
    size = request.get("size", "2k")

    if not prompt:
        return {"index": index, "status": "failed", "error": "Missing prompt"}

    if model not in SEEDREAM_MODELS:
        return {"index": index, "status": "failed", "error": f"Unknown model: {model}. Use seedream-5-0, seedream-4-5, or seedream-4-0."}

    try:
        client = _get_ark_client()
        ark_model = SEEDREAM_MODELS[model]
        response = client.images.generate(
            model=ark_model,
            prompt=prompt,
            size=size,
            response_format="b64_json",
            watermark=False,
        )
        img_b64 = response.data[0].b64_json
        img_bytes = base64.b64decode(img_b64)

    except Exception as e:
        return {"index": index, "status": "failed", "error": f"Generation failed: {e}"}

    img_id = uuid.uuid4().hex[:8]
    img_path = OUTPUT_DIR / f"mcp_img_{img_id}.png"
    img_path.write_bytes(img_bytes)

    return {
        "index": index,
        "status": "succeeded",
        "file": str(img_path),
        "model": model,
        "prompt": prompt[:80],
    }


@mcp.tool()
def batch_generate_images(requests_json: str) -> str:
    """Generate multiple images in parallel (up to 5 at once) using Seedream models.

    Args:
        requests_json: A JSON string containing a list of image generation requests.
            Each request is an object with these fields:
            - prompt (str, required): Description of the image to generate
            - model (str, optional): "seedream-5-0" (default), "seedream-4-5", or "seedream-4-0"
            - size (str, optional): "1k", "2k" (default), "3k", "4k", or pixel dims like "2048x2048".

            Example:
            [
                {"prompt": "A watercolor painting of a sunset over mountains"},
                {"prompt": "A cyberpunk cityscape at night", "model": "seedream-4-5"},
                {"prompt": "A minimalist logo of a bird", "size": "2k"}
            ]
    """
    MAX_PARALLEL = 5

    try:
        image_requests = json.loads(requests_json)
    except json.JSONDecodeError as e:
        return f"Error: Invalid JSON in requests_json: {e}"

    if not isinstance(image_requests, list) or len(image_requests) == 0:
        return "Error: requests_json must be a non-empty JSON list of request objects"

    if len(image_requests) > MAX_PARALLEL:
        return f"Error: Maximum {MAX_PARALLEL} parallel requests allowed, got {len(image_requests)}"

    results = []
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as executor:
        futures = {
            executor.submit(_generate_single_image, req, idx): idx
            for idx, req in enumerate(image_requests)
        }
        for future in as_completed(futures):
            results.append(future.result())

    # Sort by original request index for deterministic output
    results.sort(key=lambda r: r["index"])

    succeeded = [r for r in results if r["status"] == "succeeded"]
    failed = [r for r in results if r["status"] == "failed"]

    lines = [f"Batch image generation complete: {len(succeeded)}/{len(results)} succeeded\n"]
    for r in results:
        i = r["index"]
        if r["status"] == "succeeded":
            lines.append(
                f"[{i}] SUCCEEDED  file={r['file']}  "
                f"model={r['model']}  prompt=\"{r['prompt']}\""
            )
        else:
            lines.append(f"[{i}] FAILED  error={r['error']}")

    return "\n".join(lines)


@mcp.tool()
def upload_image(file_path: str) -> str:
    """Upload a local image file to imgur and return the public URL.
    Use this to get a public URL for any local image, which can then be passed to generate_video.

    Args:
        file_path: Path to the local image file
    """
    p = Path(file_path)
    if not p.exists():
        return f"Error: File not found: {file_path}"
    img_bytes = p.read_bytes()
    try:
        url = _upload_to_imgur(img_bytes)
        return f"Public URL: {url}\nSource: {file_path}"
    except Exception as e:
        return f"Error uploading to imgur: {e}"


@mcp.tool()
def text_to_speech(text: str, voice: str = "alloy", output_name: str = "") -> str:
    """Convert text to speech using OpenAI TTS.

    Args:
        text: The text to speak
        voice: Voice to use: alloy, echo, fable, onyx, nova, shimmer
        output_name: Optional filename (without extension)
    """
    from openai import OpenAI
    client = OpenAI()

    response = client.audio.speech.create(
        model="tts-1-hd",
        voice=voice,
        input=text,
    )

    name = output_name or uuid.uuid4().hex[:8]
    audio_path = OUTPUT_DIR / f"mcp_tts_{name}.mp3"
    audio_path.write_bytes(response.content)
    return f"Audio saved: {audio_path}"


@mcp.tool()
def list_generated_files(file_type: str = "all") -> str:
    """List files in the outputs directory.

    Args:
        file_type: "all", "images", "videos", or "audio"
    """
    exts = {
        "images": {".png", ".jpg", ".jpeg", ".webp"},
        "videos": {".mp4", ".webm", ".mov"},
        "audio": {".mp3", ".wav", ".ogg"},
    }
    files = sorted(OUTPUT_DIR.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True)
    if file_type != "all" and file_type in exts:
        files = [f for f in files if f.suffix.lower() in exts[file_type]]
    if not files:
        return "No files found."
    lines = [f"{f.name}  ({f.stat().st_size // 1024}KB)" for f in files[:30]]
    return f"outputs/ ({len(files)} files):\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Shopping tools
# ---------------------------------------------------------------------------

try:
    from amazon_search_helper import search_amazon
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent))
    try:
        from amazon_search_helper import search_amazon
    except ImportError:
        # Minimal inline stub so the server still starts
        def search_amazon(keywords: str, category: str = "", max_results: int = 10) -> list[dict]:  # type: ignore[misc]
            return [
                {
                    "title": f"Mock Product – {keywords}",
                    "price": "$29.99",
                    "image_url": "https://via.placeholder.com/400x400.png?text=Product",
                    "shopping_link": "https://www.amazon.com",
                    "rating": 4.5,
                    "num_reviews": 1234,
                    "asin": "B000000000",
                }
            ]


@mcp.tool()
def search_products(keywords: str, category: str = "") -> str:
    """Search Amazon for products and return formatted results with title, price,
    image URL, shopping link, and rating.

    Args:
        keywords: Search terms (e.g. "blue running shoes", "wireless earbuds")
        category: Optional Amazon department filter (e.g. "Fashion", "Electronics")
    """
    try:
        results = search_amazon(keywords, category=category, max_results=10)
    except Exception as e:
        return f"Error searching Amazon: {e}"

    if not results:
        return f"No products found for '{keywords}'."

    lines = [
        f"Amazon search results for '{keywords}'"
        + (f" in {category}" if category else "")
        + f" ({len(results)} results):\n"
    ]
    for i, p in enumerate(results, 1):
        lines.append(
            f"{i}. {p['title']}\n"
            f"   Price: {p['price']}  |  Rating: {p.get('rating', '?')} ({p.get('num_reviews', '?')} reviews)\n"
            f"   Image: {p['image_url']}\n"
            f"   Link:  {p['shopping_link']}\n"
        )
    return "\n".join(lines)


@mcp.tool()
def virtual_tryon(
    subject_image_url: str,
    product_image_url: str,
    product_name: str,
    product_type: str = "clothing",
    model: str = "seedream-5-0",
) -> str:
    """Generate a virtual try-on / visualization image using Seedream multi-image blending.

    Composites the product onto the subject photo so the user can preview how
    the product looks on them before buying.

    Args:
        subject_image_url: URL or local file path of the person / subject photo
        product_image_url: URL or local file path of the product image
        product_name: Name of the product (used in the generation prompt)
        product_type: Kind of product -- "clothing", "accessory", "footwear",
                      "eyewear", "furniture", etc.  Defaults to "clothing".
        model: "seedream-5-0" (default), "seedream-4-5", or "seedream-4-0"
    """
    if model not in SEEDREAM_MODELS:
        return f"Error: Unknown model '{model}'. Use seedream-5-0, seedream-4-5, or seedream-4-0."

    wearable_types = {"clothing", "accessory", "footwear", "eyewear", "jewelry", "hat", "watch"}
    action = "wearing" if product_type.lower() in wearable_types else "using"

    prompt = (
        f"The subject in image 1 {action} the {product_name} from image 2. "
        f"The {product_type} looks natural and well-fitted. "
        f"Photorealistic, natural lighting, high resolution."
    )

    try:
        client = _get_ark_client()
        ark_model = SEEDREAM_MODELS[model]
        response = client.images.generate(
            model=ark_model,
            prompt=prompt,
            image=[_to_image_ref(subject_image_url), _to_image_ref(product_image_url)],
            size="2k",
            response_format="b64_json",
            watermark=False,
        )
        img_b64 = response.data[0].b64_json
        img_bytes = base64.b64decode(img_b64)
    except Exception as e:
        return f"Error generating try-on image: {e}"

    img_id = uuid.uuid4().hex[:8]
    img_path = OUTPUT_DIR / f"mcp_tryon_{img_id}.png"
    img_path.write_bytes(img_bytes)

    return (
        f"Virtual try-on image saved: {img_path}\n"
        f"Product: {product_name} ({product_type})\n"
        f"Model: {model}\n"
        f"Prompt used: {prompt}"
    )


@mcp.tool()
def generate_tryon_image(
    subject_url: str,
    product_url: str,
    description: str,
    model: str = "seedream-5-0",
    size: str = "2k",
) -> str:
    """Generate a try-on image using Seedream multi-image blending.

    Takes a subject photo and a product photo, and generates a composite image
    showing the subject wearing/using the product. This is a dedicated tool for
    try-on scenarios with full control over the blending prompt.

    Args:
        subject_url: URL or local file path of the person / subject photo (image 1)
        product_url: URL or local file path of the product image (image 2)
        description: Description of the desired result, e.g.
            "The person wearing the red dress, standing in a garden"
        model: "seedream-5-0" (default), "seedream-4-5", or "seedream-4-0"
        size: "1k", "2k" (default), "3k", "4k", or pixel dims like "2048x2048"
    """
    if model not in SEEDREAM_MODELS:
        return f"Error: Unknown model '{model}'. Use seedream-5-0, seedream-4-5, or seedream-4-0."

    try:
        client = _get_ark_client()
        ark_model = SEEDREAM_MODELS[model]

        # Build the prompt: ensure it references the two input images
        tryon_prompt = (
            f"The subject in image 1 wearing/using the product from image 2. "
            f"{description}. "
            f"Photorealistic, natural lighting."
        )

        response = client.images.generate(
            model=ark_model,
            prompt=tryon_prompt,
            image=[_to_image_ref(subject_url), _to_image_ref(product_url)],
            size=size,
            response_format="b64_json",
            watermark=False,
        )
        img_b64 = response.data[0].b64_json
        img_bytes = base64.b64decode(img_b64)
    except Exception as e:
        return f"Error generating try-on image: {e}"

    img_id = uuid.uuid4().hex[:8]
    img_path = OUTPUT_DIR / f"mcp_tryon_{img_id}.png"
    img_path.write_bytes(img_bytes)

    return (
        f"Try-on image saved: {img_path}\n"
        f"Model: {model}\n"
        f"Subject: {subject_url}\n"
        f"Product: {product_url}\n"
        f"Prompt: {tryon_prompt}"
    )


@mcp.tool()
def shopping_workflow(
    subject_image_url: str,
    search_keywords: str,
    num_results: int = 5,
) -> str:
    """Full shopping workflow: search Amazon, generate try-on images for top
    results, and start parallel video generation.

    Steps:
      1. Searches Amazon for *search_keywords*.
      2. For each of the top *num_results* products, generates a virtual try-on
         image via Seedream 5.0 multi-image blending.
      3. Kicks off parallel Seedance video generation from the try-on images.
      4. Returns a summary with all generated content and shopping links.

    Args:
        subject_image_url: Public URL of the person / subject photo
        search_keywords: Amazon search terms (e.g. "red summer dress")
        num_results: How many top products to process (default 5, max 10)
    """
    num_results = min(max(1, num_results), 10)

    # Step 1 -- Amazon search
    try:
        products = search_amazon(search_keywords, max_results=num_results)
    except Exception as e:
        return f"Error searching Amazon: {e}"

    if not products:
        return f"No products found for '{search_keywords}'."

    summary_parts = [
        f"Shopping workflow for '{search_keywords}' ({len(products)} products)\n"
        + "=" * 60
    ]

    # Step 2 -- Generate try-on images (sequential to respect rate limits)
    tryon_results: list[tuple[dict, str]] = []
    for i, product in enumerate(products):
        summary_parts.append(
            f"\n[{i + 1}/{len(products)}] {product['title']}\n"
            f"  Price: {product['price']}  |  Rating: {product.get('rating', '?')}\n"
            f"  Link:  {product['shopping_link']}"
        )
        tryon_output = virtual_tryon(
            subject_image_url=subject_image_url,
            product_image_url=product["image_url"],
            product_name=product["title"],
            product_type="clothing",
        )
        summary_parts.append(f"  Try-on: {tryon_output.splitlines()[0]}")
        tryon_results.append((product, tryon_output))

    # Step 3 -- Kick off video generation in parallel
    def _start_video(tryon_output: str, product_title: str) -> str:
        """Parse the try-on output for the imgur URL and start video gen."""
        public_url = None
        for line in tryon_output.splitlines():
            if line.startswith("Public URL:"):
                url_candidate = line.split("Public URL:", 1)[1].strip()
                if url_candidate.startswith("http"):
                    public_url = url_candidate
                    break
        if not public_url:
            return f"Skipped video for {product_title}: no public URL available."
        try:
            video_result = generate_video(
                prompt=(
                    f"Lifestyle video of a person wearing {product_title}. "
                    "Natural movement, confident pose, studio lighting, "
                    "smooth camera pan."
                ),
                image_urls=[{"url": public_url, "role": "first_frame"}],
                duration=5,
                ratio="9:16",
            )
            return video_result
        except Exception as e:
            return f"Video generation failed for {product_title}: {e}"

    video_futures: list[tuple[str, "concurrent.futures.Future[str]"]] = []
    import concurrent.futures

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=min(num_results, 3))
    for product, tryon_output in tryon_results:
        fut = executor.submit(_start_video, tryon_output, product["title"])
        video_futures.append((product["title"], fut))

    summary_parts.append("\n" + "=" * 60)
    summary_parts.append("Video generation started for all try-on images.")
    summary_parts.append("Waiting for videos to complete...\n")

    # Collect video results
    for title, fut in video_futures:
        try:
            vid_result = fut.result(timeout=660)  # 11 min max per video
            summary_parts.append(f"Video [{title}]: {vid_result.splitlines()[0]}")
        except Exception as e:
            summary_parts.append(f"Video [{title}]: Error - {e}")

    executor.shutdown(wait=False)

    summary_parts.append("\n" + "=" * 60)
    summary_parts.append("Shopping workflow complete!")
    return "\n".join(summary_parts)


if __name__ == "__main__":
    mcp.run(transport="stdio")
