"""
Agentic Multimodal Chat
========================
A chat assistant you can talk to (voice or text) that can:
  - Speak responses back to you (TTS)
  - Generate images on request
  - Understand/analyze images you upload
  - Generate videos on request
  - Search Amazon products and show shopping cards
  - Visual shopping: upload a photo -> find products -> generate try-on images/videos

The assistant uses OpenAI's GPT-4o with tool-calling to decide
when to generate images (via Seedream 5.0 on BytePlus Ark),
analyze uploaded images, create videos, or search Amazon for products.

Run:
  python agent_chat.py
  # Then open https://localhost:5002 in your browser
"""

import base64
import io
import json
import logging
import os
import ssl
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload

@app.before_request
def reload_env():
    load_dotenv(override=True)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# In-memory conversation store (per-session)
conversations = {}

# Tool definitions for the agent
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image based on a text description using Seedream 5.0. Use this when the user asks you to create, draw, generate, or make an image/picture/illustration. Also supports virtual try-on: pass image_urls (public URLs) to blend a subject with a product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed description of the image to generate",
                    },
                    "image_urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of public image URLs for multi-image blending (e.g. virtual try-on). image_urls[0] = subject, image_urls[1] = product.",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_video",
            "description": """Generate a video using Seedance 2.0. Supports multiple modes:
- Text-to-video: provide prompt only
- Image-to-video: provide prompt + image_urls with role 'first_frame', 'last_frame', or 'reference_image'
- Video editing: provide prompt describing edits + video_urls with role 'reference_video'
- Video extension: provide a video_url to extend forward or backward
- Video stitching: provide multiple video_urls to combine (up to 3)
- Multi-reference: combine images, videos, and audio as references
Use this when the user asks to create, generate, edit, extend, or stitch videos.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Text description of the video to generate or editing instructions",
                    },
                    "image_urls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "description": "URL of the image"},
                                "role": {"type": "string", "enum": ["first_frame", "last_frame", "reference_image"], "description": "Role of the image"},
                            },
                        },
                        "description": "Images to use (first_frame, last_frame, or reference_image). Up to 9.",
                    },
                    "video_urls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "description": "URL of the video"},
                                "role": {"type": "string", "enum": ["reference_video"], "description": "Role of the video"},
                            },
                        },
                        "description": "Videos to use as reference for editing/extension/stitching. Up to 3.",
                    },
                    "audio_urls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "description": "URL of the audio"},
                                "role": {"type": "string", "enum": ["reference_audio"], "description": "Role of the audio"},
                            },
                        },
                        "description": "Audio files to use as background music or sound reference. Up to 3.",
                    },
                    "duration": {
                        "type": "integer",
                        "description": "Video duration in seconds (default 5)",
                    },
                    "ratio": {
                        "type": "string",
                        "enum": ["16:9", "9:16", "1:1", "adaptive"],
                        "description": "Aspect ratio (default 16:9)",
                    },
                    "generate_audio": {
                        "type": "boolean",
                        "description": "Whether to generate synchronized audio (default true)",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command on the server. Use for file operations, running scripts, listing files, checking system info, installing packages, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "product_search",
            "description": (
                "Search for Amazon products by keywords. Returns product cards with title, price, "
                "image, rating, and a direct Amazon shopping link. Use this when the user asks to "
                "find, shop for, buy, or recommend products. Also use this in the visual shopping "
                "workflow after analyzing an uploaded image to find matching products."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "string",
                        "description": "Comma-separated keyword search queries for Amazon products",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional product category to narrow the search (e.g. 'clothing', 'electronics', 'pet supplies')",
                    },
                    "deals": {
                        "type": "string",
                        "description": "Set to 'true' to filter for products with active deals/discounts",
                    },
                    "price_filter": {
                        "type": "string",
                        "description": "Price range in format 'price_lb:ub' (e.g., 'price_:100' for under $100, 'price_20:50' for $20-$50)",
                    },
                },
                "required": ["keywords"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are a friendly multimodal AI assistant with Amazon shopping powers. You can:
1. Chat naturally with the user (your text responses will be spoken aloud)
2. Generate images when asked — use the generate_image tool (powered by Seedream 5.0)
3. Analyze images the user uploads — describe what you see in detail
4. Generate videos with Seedance 2.0 — use the generate_video tool which supports:
   - Text-to-video: just provide a prompt
   - Image-to-video: provide image URLs with role first_frame, last_frame, or reference_image
   - Video editing: provide video URL as reference_video + prompt describing edits
   - Video extension: provide video URL to extend forward or backward
   - Video stitching: provide up to 3 video URLs to combine into one
   - Multi-reference: combine text + images + videos + audio references
   - Options: duration (seconds), ratio (16:9, 9:16, 1:1, adaptive), generate_audio (true/false)
5. Run shell commands — use the run_command tool for file ops, scripts, system info, etc.
6. Search Amazon products — use the product_search tool to find products with prices, images, ratings, and shopping links

IMPORTANT: When you generate an image, the result includes a "public_image_url" field.
If the user then asks you to make a video from that image, use the public_image_url as the
image_urls parameter with role "first_frame" or "reference_image" in generate_video.
You CAN and SHOULD chain image generation → video generation using the public_image_url.

## VISUAL SHOPPING WORKFLOW
When a user uploads or captures an image of a person, pet, or object:
1. ANALYZE the image thoroughly — identify the subject (person, pet, object), their features, style, and context
2. SEARCH Amazon for relevant products using product_search — e.g. if the image shows a person, search for clothing/accessories that match their style; if a pet, search for pet products; if a room, search for home decor
3. GENERATE images showing the products on/with the subject using generate_image (Seedream 5.0) — create realistic visualizations of how the products would look on the person, pet, or in the setting. Reference the uploaded image details in your prompts
4. GENERATE up to 5 short videos in parallel using generate_video showing the products being used/worn, using the generated images as first_frame references
5. Present the Amazon product cards with shopping links alongside the generated images and videos

For product_search results: always present the product cards to the user. Each product has a title, price, image, rating, and Amazon link. Encourage the user to click through to purchase.

Keep responses conversational and concise since they'll be spoken aloud.
When the user uploads an image, check if it fits the visual shopping workflow before just describing it.
"""


def execute_tool(name, arguments):
    """Execute a tool call and return the result."""
    if name == "generate_image":
        return _tool_generate_image(arguments)
    elif name == "generate_video":
        return _tool_generate_video(arguments)
    elif name == "run_command":
        return _tool_run_command(arguments)
    elif name == "product_search":
        return _tool_product_search(arguments)
    return {"error": f"Unknown tool: {name}"}


def _upload_to_imgur(image_bytes):
    """Upload image bytes to imgur and return the public URL."""
    import requests as req
    resp = req.post(
        "https://api.imgur.com/3/image",
        headers={"Authorization": "Client-ID 546c25a59c58ad7"},
        data={"image": base64.b64encode(image_bytes).decode(), "type": "base64"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["data"]["link"]


def _tool_generate_image(args):
    """Generate an image with Seedream 5.0.

    If ``image_urls`` are provided (list of public URLs), the call uses
    Seedream's multi-image blending for virtual try-on.  Otherwise it
    performs standard text-to-image generation.
    """
    prompt = args.get("prompt", "")
    image_urls = args.get("image_urls", [])

    ark_key = os.environ.get("ARK_API_KEY")
    if not ark_key:
        return {"status": "error", "message": "ARK_API_KEY required for Seedream image generation"}

    from byteplussdkarkruntime import Ark

    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=ark_key,
    )

    kwargs = dict(
        model="seedream-5-0-260128",
        prompt=prompt,
        size="2K",
        response_format="b64_json",
        watermark=False,
    )
    if image_urls:
        kwargs["image"] = image_urls

    resp = client.images.generate(**kwargs)
    img_b64 = resp.data[0].b64_json
    img_bytes = base64.b64decode(img_b64)

    img_id = str(uuid.uuid4())[:8]
    img_path = OUTPUT_DIR / f"agent_img_{img_id}.png"
    img_path.write_bytes(img_bytes)

    # Upload to imgur so the URL can be used by Seedance for image-to-video
    try:
        public_url = _upload_to_imgur(img_bytes)
    except Exception:
        public_url = None

    model_label = "Seedream 5.0 (try-on)" if image_urls else "Seedream 5.0"
    result = {
        "status": "success",
        "image_b64": img_b64,
        "saved_to": str(img_path),
        "model_name": model_label,
    }
    if public_url:
        result["public_image_url"] = public_url
    return result


def _build_seedance_content(args):
    """Build the content array for Seedance API from tool arguments."""
    content = []
    prompt = args.get("prompt", "")
    if prompt:
        content.append({"type": "text", "text": prompt})
    for img in args.get("image_urls", []):
        item = {"type": "image_url", "image_url": {"url": img["url"]}}
        if img.get("role"):
            item["role"] = img["role"]
        content.append(item)
    for vid in args.get("video_urls", []):
        item = {"type": "video_url", "video_url": {"url": vid["url"]}}
        if vid.get("role"):
            item["role"] = vid["role"]
        content.append(item)
    for aud in args.get("audio_urls", []):
        item = {"type": "audio_url", "audio_url": {"url": aud["url"]}}
        if aud.get("role"):
            item["role"] = aud["role"]
        content.append(item)
    return content


def _tool_generate_video(args):
    ark_key = os.environ.get("ARK_API_KEY")
    if not ark_key:
        return {"status": "error", "message": "ARK_API_KEY required for Seedance video generation"}

    from byteplussdkarkruntime import Ark

    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=ark_key,
    )

    content = _build_seedance_content(args)
    duration = args.get("duration", 5)
    ratio = args.get("ratio", "16:9")
    generate_audio = args.get("generate_audio", True)

    create_result = client.content_generation.tasks.create(
        model="dreamina-seedance-2-0-fast-260128",
        content=content,
        generate_audio=generate_audio,
        ratio=ratio,
        duration=duration,
        watermark=False,
    )

    task_id = create_result.id
    for _ in range(60):
        time.sleep(10)
        get_result = client.content_generation.tasks.get(task_id=task_id)
        if get_result.status == "succeeded":
            break
        if get_result.status == "failed":
            return {"status": "error", "message": f"Seedance generation failed: {get_result.error}"}
    else:
        return {"status": "error", "message": "Seedance generation timed out"}

    video_url = get_result.content.video_url
    import requests as req
    video_bytes = req.get(video_url, timeout=120).content

    vid_id = str(uuid.uuid4())[:8]
    vid_path = OUTPUT_DIR / f"agent_vid_{vid_id}.mp4"
    vid_path.write_bytes(video_bytes)

    return {
        "status": "success",
        "video_b64": base64.b64encode(video_bytes).decode(),
        "saved_to": str(vid_path),
        "model_name": "Seedance 2.0",
    }


def _tool_run_command(args):
    import subprocess
    cmd = args.get("command", "")
    if not cmd:
        return {"status": "error", "message": "No command provided"}
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=str(Path.cwd())
        )
        return {
            "status": "success",
            "stdout": result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout,
            "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": "Command timed out (30s limit)"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ---------------------------------------------------------------------------
# Amazon Product Search via MCP subprocess
# ---------------------------------------------------------------------------

# MCP server configuration
_MCP_PYTHON = "/home/toyng/toyng_ws/projects/Personalized_Product_search/personalized_asin_rec/rufus_gym/src/RufusGym/.venv/bin/python3"
_MCP_SERVER = "/home/toyng/toyng_ws/projects/Personalized_Product_search/mcp_server/server.py"
_MCP_ENV = {
    "PYTHONPATH": "/home/toyng/toyng_ws/projects/Personalized_Product_search/personalized_asin_rec/rufus_gym/src/RufusGym/src",
    "AMAZON_LOCALE": "en_US",
    "AMAZON_CUSTOMER_ID": "A1WT37BQN47R87",
}

# Persistent MCP subprocess (lazy-started)
_mcp_process = None
_mcp_request_id = 0


def _get_mcp_process():
    """Get or start the persistent MCP subprocess."""
    global _mcp_process
    if _mcp_process is not None and _mcp_process.poll() is None:
        return _mcp_process

    env = {**os.environ, **_MCP_ENV}
    _mcp_process = subprocess.Popen(
        [_MCP_PYTHON, _MCP_SERVER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        bufsize=1,
    )
    # Send JSON-RPC initialize request
    _mcp_send(_mcp_process, "initialize", {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "agent_chat", "version": "1.0"},
    })
    # Read initialize response
    _mcp_read_response(_mcp_process)
    # Send initialized notification
    _mcp_notify(_mcp_process, "notifications/initialized", {})
    logger.info("MCP subprocess started and initialized")
    return _mcp_process


def _mcp_send(proc, method, params):
    """Send a JSON-RPC request to the MCP process."""
    global _mcp_request_id
    _mcp_request_id += 1
    msg = {
        "jsonrpc": "2.0",
        "id": _mcp_request_id,
        "method": method,
        "params": params,
    }
    line = json.dumps(msg) + "\n"
    proc.stdin.write(line)
    proc.stdin.flush()
    return _mcp_request_id


def _mcp_notify(proc, method, params):
    """Send a JSON-RPC notification (no id, no response expected)."""
    msg = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params,
    }
    line = json.dumps(msg) + "\n"
    proc.stdin.write(line)
    proc.stdin.flush()


def _mcp_read_response(proc, timeout=60):
    """Read a JSON-RPC response line from stdout."""
    import select
    start = time.time()
    while time.time() - start < timeout:
        # Use select to check for data with a short timeout
        ready, _, _ = select.select([proc.stdout], [], [], 1.0)
        if ready:
            line = proc.stdout.readline()
            if line.strip():
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    logger.warning(f"Non-JSON line from MCP: {line.strip()}")
                    continue
        if proc.poll() is not None:
            break
    return None


def _call_mcp_tool(tool_name, arguments):
    """Call a tool on the MCP server and return the parsed result."""
    proc = _get_mcp_process()
    _mcp_send(proc, "tools/call", {
        "name": tool_name,
        "arguments": arguments,
    })
    resp = _mcp_read_response(proc, timeout=60)
    if resp is None:
        return {"error": "MCP server timed out or crashed"}
    if "error" in resp:
        return {"error": resp["error"].get("message", str(resp["error"]))}
    result = resp.get("result", {})
    # MCP returns content as list of TextContent
    content_list = result.get("content", [])
    for item in content_list:
        if item.get("type") == "text":
            try:
                return json.loads(item["text"])
            except json.JSONDecodeError:
                return {"raw_text": item["text"]}
    return {"error": "No text content in MCP response", "raw": result}


def _tool_product_search(args):
    """
    Search Amazon products via the MCP server.
    Returns structured product data for rendering as cards in the frontend.
    """
    keywords = args.get("keywords", "")
    if not keywords:
        return {"status": "error", "message": "No keywords provided"}

    # Build MCP tool arguments matching the product_search schema
    mcp_args = {"keywords": keywords}

    # If a category is provided, prepend it to the keywords for better results
    category = args.get("category", "")
    if category:
        mcp_args["keywords"] = f"{category} {keywords}"

    # Pass optional filters
    if args.get("deals"):
        mcp_args["deals"] = args["deals"]
    if args.get("price_filter"):
        mcp_args["price"] = "true"
        mcp_args["price_filter"] = args["price_filter"]

    try:
        raw_result = _call_mcp_tool("product_search", mcp_args)
    except Exception as e:
        logger.exception("MCP product_search call failed")
        return {"status": "error", "message": f"Amazon search failed: {e}"}

    if "error" in raw_result:
        return {"status": "error", "message": raw_result["error"]}

    # Parse product results into a normalized format for the frontend
    products = _parse_product_results(raw_result)

    return {
        "status": "success",
        "products": products,
        "query": keywords,
        "result_count": len(products),
    }


def _parse_product_results(raw_result):
    """
    Parse the raw MCP product_search response into a list of product dicts.
    Each product has: asin, title, price, image_url, rating, review_count, url, prime.
    """
    products = []

    # The raw result can come in various shapes from the DuneToolsToolkit.
    # It is typically a dict with a "products" or "searchResults" key,
    # or it might be a list directly.
    items = []
    if isinstance(raw_result, list):
        items = raw_result
    elif isinstance(raw_result, dict):
        # Try common keys
        for key in ("products", "searchResults", "results", "items", "product_list"):
            if key in raw_result and isinstance(raw_result[key], list):
                items = raw_result[key]
                break
        if not items:
            # Maybe the result itself is a single product or has nested data
            # Try to find any list value in the dict
            for v in raw_result.values():
                if isinstance(v, list) and len(v) > 0:
                    items = v
                    break

    for item in items[:10]:  # Limit to 10 products
        if not isinstance(item, dict):
            continue
        product = {
            "asin": item.get("asin") or item.get("ASIN") or item.get("productId") or "",
            "title": item.get("title") or item.get("productTitle") or item.get("name") or "Unknown Product",
            "price": item.get("price") or item.get("currentPrice") or item.get("priceAmount") or "",
            "image_url": item.get("imageUrl") or item.get("image") or item.get("mainImage") or item.get("thumbnailImage") or "",
            "rating": item.get("rating") or item.get("averageRating") or item.get("stars") or "",
            "review_count": item.get("reviewCount") or item.get("totalReviews") or item.get("numRatings") or "",
            "url": "",
            "prime": item.get("prime") or item.get("isPrime") or False,
            "deal_price": item.get("dealPrice") or item.get("salePrice") or "",
            "original_price": item.get("originalPrice") or item.get("listPrice") or item.get("wasPrice") or "",
        }
        # Build Amazon URL from ASIN
        asin = product["asin"]
        if asin:
            product["url"] = f"https://www.amazon.com/dp/{asin}"
        elif item.get("url") or item.get("productUrl") or item.get("detailPageUrl"):
            product["url"] = item.get("url") or item.get("productUrl") or item.get("detailPageUrl")

        products.append(product)

    return products


AGENT_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multimodal AI Agent</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

        :root {
            --surface-0: #050505;
            --surface-1: #0a0a0c;
            --surface-2: #0f0f14;
            --surface-3: #14141c;
            --glass: rgba(255,255,255,0.04);
            --glass-border: rgba(255,255,255,0.06);
            --glass-highlight: rgba(255,255,255,0.08);
            --text-primary: rgba(255,255,255,0.92);
            --text-secondary: rgba(255,255,255,0.48);
            --text-tertiary: rgba(255,255,255,0.28);
            --accent: #7c6aef;
            --accent-soft: rgba(124,106,239,0.12);
            --accent-glow: rgba(124,106,239,0.25);
            --emerald: #34d399;
            --rose: #fb7185;
            --spring: cubic-bezier(0.32, 0.72, 0, 1);
            --radius-xl: 1.5rem;
            --radius-2xl: 2rem;
        }

        body {
            font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
            background: var(--surface-0);
            color: var(--text-primary);
            height: 100dvh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            -webkit-font-smoothing: antialiased;
        }

        /* Ambient mesh gradient orbs — fixed, no scroll repaint */
        body::before {
            content: '';
            position: fixed;
            inset: 0;
            background:
                radial-gradient(ellipse 600px 600px at 15% 20%, rgba(124,106,239,0.08), transparent 70%),
                radial-gradient(ellipse 500px 500px at 85% 75%, rgba(52,211,153,0.05), transparent 70%),
                radial-gradient(ellipse 400px 300px at 50% 50%, rgba(124,106,239,0.03), transparent 70%);
            pointer-events: none;
            z-index: 0;
        }

        /* Subtle film grain — fixed, pointer-events none */
        body::after {
            content: '';
            position: fixed;
            inset: 0;
            opacity: 0.025;
            background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
            pointer-events: none;
            z-index: 50;
        }

        /* ---- HEADER (floating glass pill) ---- */
        .header {
            position: relative;
            z-index: 10;
            padding: 20px 28px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .header-inner {
            display: flex;
            align-items: center;
            gap: 14px;
            background: var(--glass);
            backdrop-filter: blur(40px) saturate(1.4);
            -webkit-backdrop-filter: blur(40px) saturate(1.4);
            border: 1px solid var(--glass-border);
            border-radius: 100px;
            padding: 10px 24px 10px 18px;
            box-shadow: 0 0 0 1px rgba(255,255,255,0.02), 0 8px 40px rgba(0,0,0,0.5);
        }
        .header-orb {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--accent), var(--emerald));
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 0 20px var(--accent-glow);
        }
        .header-orb svg { width: 16px; height: 16px; stroke: white; stroke-width: 1.5; fill: none; }
        .header h1 {
            font-size: 15px;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--text-primary);
        }
        .header-subtitle {
            font-size: 12px;
            color: var(--text-tertiary);
            font-weight: 400;
            display: none;
        }
        @media (min-width: 640px) { .header-subtitle { display: inline; } }

        /* Settings toggle */
        .settings-toggle {
            background: var(--glass);
            backdrop-filter: blur(40px);
            -webkit-backdrop-filter: blur(40px);
            border: 1px solid var(--glass-border);
            border-radius: 100px;
            padding: 10px 18px;
            color: var(--text-secondary);
            cursor: pointer;
            font-size: 12px;
            font-family: inherit;
            font-weight: 500;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.5s var(--spring);
        }
        .settings-toggle:hover { border-color: rgba(255,255,255,0.12); color: var(--text-primary); }
        .settings-toggle svg { width: 14px; height: 14px; stroke: currentColor; stroke-width: 1.5; fill: none; }

        /* Settings panel — glass overlay */
        .settings-panel {
            position: fixed;
            top: 72px;
            right: 24px;
            z-index: 40;
            background: rgba(10,10,14,0.85);
            backdrop-filter: blur(60px) saturate(1.4);
            -webkit-backdrop-filter: blur(60px) saturate(1.4);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-xl);
            padding: 20px;
            min-width: 280px;
            display: none;
            opacity: 0;
            transform: translateY(-8px) scale(0.98);
            transition: opacity 0.4s var(--spring), transform 0.4s var(--spring);
            box-shadow: 0 24px 80px rgba(0,0,0,0.6);
        }
        .settings-panel.open { display: block; opacity: 1; transform: translateY(0) scale(1); }
        .settings-panel label {
            display: block;
            font-size: 10px;
            text-transform: uppercase;
            letter-spacing: 0.15em;
            color: var(--text-tertiary);
            font-weight: 600;
            margin-bottom: 6px;
            margin-top: 14px;
        }
        .settings-panel label:first-child { margin-top: 0; }
        .settings-panel select {
            width: 100%;
            padding: 8px 12px;
            background: var(--surface-1);
            border: 1px solid var(--glass-border);
            border-radius: 10px;
            color: var(--text-primary);
            font-family: inherit;
            font-size: 13px;
            outline: none;
            appearance: none;
            cursor: pointer;
            transition: border-color 0.3s var(--spring);
        }
        .settings-panel select:focus { border-color: var(--accent); }
        .toggle-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 8px 0;
        }
        .toggle-row span { font-size: 13px; color: var(--text-secondary); }
        .toggle-switch {
            position: relative;
            width: 36px;
            height: 20px;
            cursor: pointer;
        }
        .toggle-switch input { opacity: 0; width: 0; height: 0; }
        .toggle-track {
            position: absolute;
            inset: 0;
            background: var(--surface-3);
            border-radius: 100px;
            transition: background 0.3s var(--spring);
        }
        .toggle-switch input:checked + .toggle-track { background: var(--accent); }
        .toggle-knob {
            position: absolute;
            top: 2px;
            left: 2px;
            width: 16px;
            height: 16px;
            background: white;
            border-radius: 50%;
            transition: transform 0.3s var(--spring);
            box-shadow: 0 1px 4px rgba(0,0,0,0.3);
        }
        .toggle-switch input:checked ~ .toggle-knob { transform: translateX(16px); }

        /* ---- CHAT CONTAINER ---- */
        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 8px 24px 24px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            position: relative;
            z-index: 1;
            scrollbar-width: thin;
            scrollbar-color: rgba(255,255,255,0.08) transparent;
        }
        .chat-container::-webkit-scrollbar { width: 6px; }
        .chat-container::-webkit-scrollbar-track { background: transparent; }
        .chat-container::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 3px; }

        /* Messages — double-bezel architecture */
        .message {
            max-width: 75%;
            position: relative;
            animation: msgEnter 0.6s var(--spring) both;
        }
        @keyframes msgEnter {
            from { opacity: 0; transform: translateY(12px); filter: blur(4px); }
            to { opacity: 1; transform: translateY(0); filter: blur(0); }
        }

        .message-shell {
            padding: 2px;
            border-radius: var(--radius-xl);
        }
        .message-core {
            padding: 14px 18px;
            border-radius: calc(var(--radius-xl) - 2px);
            line-height: 1.6;
            font-size: 14px;
            font-weight: 400;
            letter-spacing: -0.01em;
        }

        .message.user { align-self: flex-end; }
        .message.user .message-shell {
            background: linear-gradient(135deg, rgba(124,106,239,0.15), rgba(124,106,239,0.05));
            border: 1px solid rgba(124,106,239,0.12);
        }
        .message.user .message-core {
            background: rgba(124,106,239,0.06);
            box-shadow: inset 0 1px 1px rgba(255,255,255,0.04);
        }

        .message.assistant { align-self: flex-start; }
        .message.assistant .message-shell {
            background: var(--glass);
            border: 1px solid var(--glass-border);
        }
        .message.assistant .message-core {
            background: var(--surface-2);
            box-shadow: inset 0 1px 1px rgba(255,255,255,0.03);
        }

        .message.system-msg {
            align-self: center;
            max-width: 90%;
        }
        .message.system-msg .message-shell {
            background: transparent;
            border: none;
            padding: 0;
        }
        .message.system-msg .message-core {
            background: transparent;
            color: var(--text-tertiary);
            font-size: 12px;
            padding: 6px 16px;
            text-align: center;
        }

        .message img {
            max-width: 100%;
            border-radius: calc(var(--radius-xl) - 6px);
            margin-top: 10px;
            cursor: pointer;
            transition: transform 0.5s var(--spring);
        }
        .message img:hover { transform: scale(1.02); }
        .message video {
            max-width: 100%;
            border-radius: calc(var(--radius-xl) - 6px);
            margin-top: 10px;
        }
        .message audio {
            width: 100%;
            margin-top: 10px;
            border-radius: 8px;
        }
        .message .img-thumb {
            max-width: 200px;
            max-height: 200px;
            border-radius: 12px;
            margin-top: 6px;
        }
        .message .tool-badge {
            display: inline-block;
            padding: 3px 10px;
            background: var(--accent-soft);
            color: var(--accent);
            border-radius: 100px;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }

        /* Typing indicator */
        .typing-indicator {
            display: none;
            align-self: flex-start;
            z-index: 1;
            margin-left: 24px;
        }
        .typing-indicator.show { display: flex; }
        .typing-inner {
            display: flex;
            gap: 5px;
            padding: 14px 20px;
            background: var(--glass);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-xl);
        }
        .typing-indicator span {
            width: 7px;
            height: 7px;
            background: var(--accent);
            border-radius: 50%;
            animation: typeBounce 1.4s infinite ease-in-out;
            opacity: 0.6;
        }
        .typing-indicator span:nth-child(1) { animation-delay: -0.32s; }
        .typing-indicator span:nth-child(2) { animation-delay: -0.16s; }
        @keyframes typeBounce {
            0%, 80%, 100% { transform: scale(0.6); opacity: 0.3; }
            40% { transform: scale(1); opacity: 0.8; }
        }

        /* ---- INPUT AREA — glass dock at bottom ---- */
        .input-area {
            position: relative;
            z-index: 10;
            padding: 0 24px 24px;
        }
        .input-dock {
            background: rgba(10,10,14,0.65);
            backdrop-filter: blur(60px) saturate(1.4);
            -webkit-backdrop-filter: blur(60px) saturate(1.4);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-2xl);
            padding: 8px;
            box-shadow:
                0 0 0 1px rgba(255,255,255,0.02),
                0 -8px 40px rgba(0,0,0,0.3),
                inset 0 1px 0 rgba(255,255,255,0.04);
        }
        .input-row {
            display: flex;
            gap: 6px;
            align-items: flex-end;
        }
        .input-row textarea {
            flex: 1;
            padding: 12px 16px;
            background: transparent;
            border: none;
            color: var(--text-primary);
            font-size: 14px;
            font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
            font-weight: 400;
            resize: none;
            min-height: 44px;
            max-height: 120px;
            outline: none;
            letter-spacing: -0.01em;
            line-height: 1.5;
        }
        .input-row textarea::placeholder { color: var(--text-tertiary); }

        .icon-btn {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            border: 1px solid var(--glass-border);
            background: var(--glass);
            color: var(--text-secondary);
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.5s var(--spring);
            flex-shrink: 0;
        }
        .icon-btn svg { width: 18px; height: 18px; stroke-width: 1.5; }
        .icon-btn:hover {
            background: var(--glass-highlight);
            border-color: rgba(255,255,255,0.12);
            color: var(--text-primary);
            transform: scale(1.05);
        }
        .icon-btn:active { transform: scale(0.96); }
        .icon-btn.recording {
            background: rgba(251,113,133,0.12);
            border-color: rgba(251,113,133,0.3);
            color: var(--rose);
            box-shadow: 0 0 24px rgba(251,113,133,0.2);
            animation: recPulse 2s ease-in-out infinite;
        }
        @keyframes recPulse {
            0%, 100% { box-shadow: 0 0 24px rgba(251,113,133,0.15); }
            50% { box-shadow: 0 0 40px rgba(251,113,133,0.3); }
        }

        .send-btn {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            border: none;
            background: var(--accent);
            color: white;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            transition: all 0.5s var(--spring);
            box-shadow: 0 4px 20px var(--accent-glow);
        }
        .send-btn svg { width: 18px; height: 18px; stroke-width: 1.5; }
        .send-btn:hover { transform: scale(1.06); box-shadow: 0 6px 28px var(--accent-glow); }
        .send-btn:active { transform: scale(0.95); }
        .send-btn:disabled { opacity: 0.3; cursor: not-allowed; transform: none; box-shadow: none; }

        /* Attachments */
        .attachments {
            display: flex;
            gap: 8px;
            padding: 0 8px 6px;
            flex-wrap: wrap;
        }
        .attachment {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 4px 12px 4px 4px;
            background: var(--glass);
            border: 1px solid var(--glass-border);
            border-radius: 12px;
            font-size: 11px;
            color: var(--text-secondary);
            animation: msgEnter 0.4s var(--spring) both;
        }
        .attachment img {
            width: 28px;
            height: 28px;
            object-fit: cover;
            border-radius: 8px;
        }
        .attachment .remove {
            cursor: pointer;
            color: var(--rose);
            font-size: 14px;
            opacity: 0.6;
            transition: opacity 0.2s;
        }
        .attachment .remove:hover { opacity: 1; }

        .hidden { display: none; }

        /* Welcome state */
        .welcome {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            flex: 1;
            gap: 16px;
            padding: 48px 24px;
            animation: msgEnter 0.8s var(--spring) both;
        }
        .welcome-orb {
            width: 64px;
            height: 64px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--accent), var(--emerald));
            box-shadow: 0 0 60px var(--accent-glow);
            animation: orbFloat 6s ease-in-out infinite;
        }
        @keyframes orbFloat {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-8px); }
        }
        .welcome h2 {
            font-size: 20px;
            font-weight: 600;
            letter-spacing: -0.03em;
            color: var(--text-primary);
        }
        .welcome p {
            font-size: 13px;
            color: var(--text-tertiary);
            text-align: center;
            max-width: 360px;
            line-height: 1.6;
        }
        .capability-pills {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            justify-content: center;
            margin-top: 8px;
        }
        .cap-pill {
            padding: 6px 14px;
            background: var(--glass);
            border: 1px solid var(--glass-border);
            border-radius: 100px;
            font-size: 11px;
            font-weight: 500;
            color: var(--text-secondary);
            letter-spacing: 0.02em;
        }

        /* ---- PRODUCT CARDS ---- */
        .product-cards {
            display: flex;
            gap: 12px;
            overflow-x: auto;
            padding: 8px 0;
            scroll-snap-type: x mandatory;
            -webkit-overflow-scrolling: touch;
            scrollbar-width: thin;
            scrollbar-color: rgba(255,255,255,0.08) transparent;
        }
        .product-cards::-webkit-scrollbar { height: 4px; }
        .product-cards::-webkit-scrollbar-track { background: transparent; }
        .product-cards::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 2px; }

        .product-card {
            flex: 0 0 200px;
            scroll-snap-align: start;
            background: var(--surface-2);
            border: 1px solid var(--glass-border);
            border-radius: 16px;
            overflow: hidden;
            transition: all 0.4s var(--spring);
            cursor: pointer;
            text-decoration: none;
            color: inherit;
            display: flex;
            flex-direction: column;
        }
        .product-card:hover {
            border-color: rgba(124,106,239,0.3);
            transform: translateY(-2px);
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        }
        .product-card-img {
            width: 100%;
            height: 160px;
            object-fit: contain;
            background: white;
            padding: 8px;
        }
        .product-card-body {
            padding: 10px 12px 12px;
            display: flex;
            flex-direction: column;
            gap: 4px;
            flex: 1;
        }
        .product-card-title {
            font-size: 12px;
            font-weight: 500;
            color: var(--text-primary);
            line-height: 1.4;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }
        .product-card-price {
            font-size: 15px;
            font-weight: 700;
            color: var(--emerald);
            margin-top: auto;
        }
        .product-card-price .original-price {
            font-size: 11px;
            font-weight: 400;
            color: var(--text-tertiary);
            text-decoration: line-through;
            margin-left: 6px;
        }
        .product-card-rating {
            font-size: 11px;
            color: #f59e0b;
            display: flex;
            align-items: center;
            gap: 4px;
        }
        .product-card-rating .count {
            color: var(--text-tertiary);
        }
        .product-card-prime {
            display: inline-block;
            font-size: 9px;
            font-weight: 700;
            color: #00a8e1;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .product-card-link {
            display: block;
            text-align: center;
            padding: 8px;
            background: linear-gradient(135deg, #f7a832, #f0c14b);
            color: #111;
            font-size: 11px;
            font-weight: 700;
            text-decoration: none;
            letter-spacing: 0.03em;
            transition: filter 0.2s;
        }
        .product-card-link:hover {
            filter: brightness(1.1);
        }

        /* Mobile adjustments */
        @media (max-width: 768px) {
            .header { padding: 14px 16px; }
            .header-inner { padding: 8px 16px 8px 12px; }
            .chat-container { padding: 8px 16px 16px; }
            .input-area { padding: 0 16px 16px; }
            .message { max-width: 88%; }
            .settings-panel { right: 16px; left: 16px; min-width: auto; }
            .product-card { flex: 0 0 170px; }
            .product-card-img { height: 130px; }
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="header-inner">
            <div class="header-orb">
                <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/></svg>
            </div>
            <div>
                <h1>Multimodal Agent</h1>
                <span class="header-subtitle">voice &middot; vision &middot; Seedream 5.0 &middot; Seedance 2.0 &middot; Amazon Shopping</span>
            </div>
        </div>
        <button class="settings-toggle" onclick="toggleSettings()">
            <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            Settings
        </button>
    </div>

    <div class="settings-panel" id="settingsPanel">
        <label>Voice</label>
        <select id="voice-select">
            <option value="nova">Nova</option>
            <option value="alloy">Alloy</option>
            <option value="ash">Ash</option>
            <option value="coral">Coral</option>
            <option value="echo">Echo</option>
            <option value="fable">Fable</option>
            <option value="sage">Sage</option>
            <option value="shimmer">Shimmer</option>
        </select>
        <label>Image model</label>
        <select id="image-model">
            <option value="seedream">Seedream 5.0</option>
        </select>
        <div class="toggle-row" style="margin-top:16px">
            <span>Auto-speak responses</span>
            <label class="toggle-switch">
                <input type="checkbox" id="auto-speak" checked>
                <div class="toggle-track"></div>
                <div class="toggle-knob"></div>
            </label>
        </div>
        <div class="toggle-row">
            <span>Auto-listen after response</span>
            <label class="toggle-switch">
                <input type="checkbox" id="auto-listen">
                <div class="toggle-track"></div>
                <div class="toggle-knob"></div>
            </label>
        </div>
    </div>

    <div class="chat-container" id="chatContainer">
        <div class="welcome" id="welcomeScreen">
            <div class="welcome-orb"></div>
            <h2>What can I help you create?</h2>
            <p>Talk to me, type, or upload an image. I can see, hear, speak, draw, generate videos, and shop on Amazon.</p>
            <div class="capability-pills">
                <span class="cap-pill">Voice chat</span>
                <span class="cap-pill">Image generation</span>
                <span class="cap-pill">Vision analysis</span>
                <span class="cap-pill">Video creation</span>
                <span class="cap-pill">Amazon Shopping</span>
                <span class="cap-pill">Visual Try-On</span>
            </div>
        </div>
    </div>

    <div class="typing-indicator" id="typingIndicator">
        <div class="typing-inner">
            <span></span><span></span><span></span>
        </div>
    </div>

    <div class="input-area">
        <div class="input-dock">
            <div class="attachments" id="attachments"></div>
            <div class="input-row">
                <input type="file" id="fileInput" accept="image/*" class="hidden">
                <button class="icon-btn" onclick="document.getElementById('fileInput').click()" title="Attach image">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor">
                        <rect x="3" y="3" width="18" height="18" rx="3" ry="3"/><circle cx="8.5" cy="8.5" r="1.5"/>
                        <polyline points="21 15 16 10 5 21"/>
                    </svg>
                </button>
                <button class="icon-btn" id="micBtn" onclick="toggleRecording()" title="Voice input">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor">
                        <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
                        <path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/>
                        <line x1="8" y1="23" x2="16" y2="23"/>
                    </svg>
                </button>
                <textarea id="chatInput" placeholder="Message the agent..."
                          rows="1" onkeydown="handleKeyDown(event)" oninput="autoResize(this)"></textarea>
                <button class="send-btn" id="sendBtn" onclick="sendMessage()">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor">
                        <path d="M22 2L11 13"/><path d="M22 2L15 22L11 13L2 9L22 2Z"/>
                    </svg>
                </button>
            </div>
        </div>
    </div>

    <script>
        function toggleSettings() {
            const p = document.getElementById('settingsPanel');
            if (p.classList.contains('open')) {
                p.style.opacity = '0';
                p.style.transform = 'translateY(-8px) scale(0.98)';
                setTimeout(() => p.classList.remove('open'), 300);
            } else {
                p.classList.add('open');
                requestAnimationFrame(() => {
                    p.style.opacity = '1';
                    p.style.transform = 'translateY(0) scale(1)';
                });
            }
        }
        document.addEventListener('click', (e) => {
            const panel = document.getElementById('settingsPanel');
            const toggle = document.querySelector('.settings-toggle');
            if (panel.classList.contains('open') && !panel.contains(e.target) && !toggle.contains(e.target)) {
                toggleSettings();
            }
        });
        const sessionId = crypto.randomUUID();
        let attachedImages = [];
        let isRecording = false;
        let mediaRecorder = null;
        let audioChunks = [];
        let currentAudio = null;

        // File input handler
        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = function(ev) {
                const imgData = { name: file.name, type: file.type, b64: ev.target.result };
                attachedImages.push(imgData);
                renderAttachments();
            };
            reader.readAsDataURL(file);
            e.target.value = '';
        });

        function renderAttachments() {
            const container = document.getElementById('attachments');
            container.innerHTML = attachedImages.map((img, i) => `
                <div class="attachment">
                    <img src="${img.b64}" alt="${img.name}">
                    <span>${img.name}</span>
                    <span class="remove" onclick="removeAttachment(${i})">&times;</span>
                </div>
            `).join('');
        }

        function removeAttachment(index) {
            attachedImages.splice(index, 1);
            renderAttachments();
        }

        function autoResize(el) {
            el.style.height = 'auto';
            el.style.height = Math.min(el.scrollHeight, 120) + 'px';
        }

        function handleKeyDown(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }

        function addMessage(role, content, extras = {}) {
            const welcome = document.getElementById('welcomeScreen');
            if (welcome) welcome.remove();

            const container = document.getElementById('chatContainer');
            const div = document.createElement('div');
            div.className = `message ${role}`;

            let inner = '';
            if (extras.toolBadge) {
                inner += `<div class="tool-badge">${extras.toolBadge}</div>`;
            }
            if (extras.imageB64) {
                inner += `<img src="data:image/png;base64,${extras.imageB64}" alt="Generated image">`;
            }
            if (extras.videoUrl) {
                inner += `<video controls autoplay loop src="${extras.videoUrl}"></video>`;
            }
            if (extras.videoB64) {
                inner += `<video controls autoplay loop src="data:video/mp4;base64,${extras.videoB64}"></video>`;
            }
            if (extras.commandOutput !== undefined) {
                inner += `<pre style="font-family:monospace;font-size:11px;white-space:pre-wrap;max-height:200px;overflow-y:auto;background:rgba(0,0,0,0.3);padding:8px;border-radius:8px;margin-top:6px;">${escapeHtml(extras.commandOutput || '(no output)')}</pre>`;
            }
            if (extras.products && extras.products.length > 0) {
                inner += renderProductCards(extras.products);
            }
            if (extras.uploadedImage) {
                inner += `<img class="img-thumb" src="${extras.uploadedImage}" alt="Uploaded">`;
            }
            if (content) {
                inner += `<div>${escapeHtml(content).replace(/\\n/g, '<br>')}</div>`;
            }
            if (extras.audioB64) {
                inner += `<audio controls src="data:audio/mp3;base64,${extras.audioB64}"></audio>`;
            }

            div.innerHTML = `<div class="message-shell"><div class="message-core">${inner}</div></div>`;
            container.appendChild(div);
            container.scrollTop = container.scrollHeight;
            return div;
        }

        function renderProductCards(products) {
            let html = '<div class="product-cards">';
            for (const p of products) {
                const imgSrc = p.image_url || 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="200" height="160" fill="%23ccc"><rect width="200" height="160"/><text x="50%" y="50%" text-anchor="middle" dy=".3em" fill="%23999" font-size="14">No Image</text></svg>';
                const ratingStars = p.rating ? '\u2605'.repeat(Math.round(parseFloat(p.rating))) + '\u2606'.repeat(5 - Math.round(parseFloat(p.rating))) : '';
                const reviewCount = p.review_count ? `<span class="count">(${p.review_count})</span>` : '';
                const primeTag = p.prime ? '<span class="product-card-prime">Prime</span>' : '';
                const priceDisplay = p.price || 'See price';
                const originalPrice = (p.original_price && p.original_price !== p.price) ? `<span class="original-price">${p.original_price}</span>` : '';
                const link = p.url || '#';

                html += `
                    <div class="product-card" onclick="window.open('${link}', '_blank')">
                        <img class="product-card-img" src="${escapeHtml(imgSrc)}" alt="${escapeHtml(p.title)}" onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22200%22 height=%22160%22 fill=%22%23eee%22><rect width=%22200%22 height=%22160%22/><text x=%2250%25%22 y=%2250%25%22 text-anchor=%22middle%22 dy=%22.3em%22 fill=%22%23999%22 font-size=%2214%22>No Image</text></svg>'">
                        <div class="product-card-body">
                            <div class="product-card-title">${escapeHtml(p.title)}</div>
                            ${ratingStars ? `<div class="product-card-rating">${ratingStars} ${reviewCount}</div>` : ''}
                            ${primeTag}
                            <div class="product-card-price">${escapeHtml(String(priceDisplay))}${originalPrice}</div>
                        </div>
                        <a class="product-card-link" href="${escapeHtml(link)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">View on Amazon</a>
                    </div>`;
            }
            html += '</div>';
            return html;
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.appendChild(document.createTextNode(text));
            return div.innerHTML;
        }

        function showTyping(show) {
            document.getElementById('typingIndicator').classList.toggle('show', show);
        }

        // --- Voice Recording ---
        async function toggleRecording() {
            if (isRecording) {
                stopRecording();
            } else {
                startRecording();
            }
        }

        async function startRecording() {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                mediaRecorder = new MediaRecorder(stream);
                audioChunks = [];

                mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
                mediaRecorder.onstop = async () => {
                    stream.getTracks().forEach(t => t.stop());
                    const blob = new Blob(audioChunks, { type: 'audio/webm' });
                    await transcribeAndSend(blob);
                };

                mediaRecorder.start();
                isRecording = true;
                document.getElementById('micBtn').classList.add('recording');
            } catch (err) {
                alert('Microphone access denied. Please allow microphone access.');
            }
        }

        function stopRecording() {
            if (mediaRecorder && mediaRecorder.state !== 'inactive') {
                mediaRecorder.stop();
            }
            isRecording = false;
            document.getElementById('micBtn').classList.remove('recording');
        }

        async function transcribeAndSend(audioBlob) {
            const formData = new FormData();
            formData.append('audio', audioBlob, 'recording.webm');

            addMessage('system-msg', 'Transcribing your speech...');
            try {
                const resp = await fetch('/api/agent/transcribe', { method: 'POST', body: formData });
                const data = await resp.json();
                if (data.error) {
                    addMessage('system-msg', 'Transcription failed: ' + data.error);
                    return;
                }
                document.getElementById('chatInput').value = data.text;
                autoResize(document.getElementById('chatInput'));
                sendMessage();
            } catch (e) {
                addMessage('system-msg', 'Transcription error: ' + e.message);
            }
        }

        // --- Send Message ---
        async function sendMessage() {
            const input = document.getElementById('chatInput');
            const text = input.value.trim();
            if (!text && attachedImages.length === 0) return;

            // Show user message
            const extras = {};
            if (attachedImages.length > 0) {
                extras.uploadedImage = attachedImages[0].b64;
            }
            addMessage('user', text, extras);

            // Prepare request
            const payload = {
                session_id: sessionId,
                text: text,
                images: attachedImages.map(img => ({
                    data: img.b64.split(',')[1],
                    type: img.type,
                })),
                voice: document.getElementById('voice-select').value,
                auto_speak: document.getElementById('auto-speak').checked,
                image_model: document.getElementById('image-model').value,
            };

            // Clear input
            input.value = '';
            input.style.height = 'auto';
            attachedImages = [];
            renderAttachments();

            // Show typing
            showTyping(true);
            document.getElementById('sendBtn').disabled = true;

            try {
                const resp = await fetch('/api/agent/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload),
                });
                const data = await resp.json();
                showTyping(false);
                document.getElementById('sendBtn').disabled = false;

                if (data.error) {
                    addMessage('system-msg', 'Error: ' + data.error);
                    return;
                }

                // Show tool results first
                if (data.tool_results) {
                    for (const tr of data.tool_results) {
                        const model = tr.model_name ? ' · ' + tr.model_name : '';
                        if (tr.image_b64) {
                            addMessage('assistant', '', {
                                toolBadge: 'Generated Image' + model,
                                imageB64: tr.image_b64,
                            });
                        }
                        if (tr.video_url) {
                            addMessage('assistant', '', {
                                toolBadge: 'Generated Video' + model,
                                videoUrl: tr.video_url,
                            });
                        }
                        if (tr.video_b64) {
                            addMessage('assistant', '', {
                                toolBadge: 'Generated Video' + model,
                                videoB64: tr.video_b64,
                            });
                        }
                        if (tr.command_output !== undefined) {
                            addMessage('assistant', '', {
                                toolBadge: 'Command · exit ' + (tr.returncode || 0),
                                commandOutput: tr.command_output,
                            });
                        }
                        if (tr.products && tr.products.length > 0) {
                            addMessage('assistant', tr.query ? `Found ${tr.products.length} products for "${tr.query}"` : `Found ${tr.products.length} products`, {
                                toolBadge: 'Amazon Products',
                                products: tr.products,
                            });
                        }
                    }
                }

                // Show text response
                const msgExtras = {};
                if (data.audio_b64) {
                    msgExtras.audioB64 = data.audio_b64;
                }
                addMessage('assistant', data.text || '', msgExtras);

                // Auto-speak
                if (data.audio_b64 && document.getElementById('auto-speak').checked) {
                    if (currentAudio) { currentAudio.pause(); }
                    currentAudio = new Audio('data:audio/mp3;base64,' + data.audio_b64);
                    currentAudio.play();
                    if (document.getElementById('auto-listen').checked) {
                        currentAudio.onended = () => { startRecording(); };
                    }
                }

            } catch (e) {
                showTyping(false);
                document.getElementById('sendBtn').disabled = false;
                addMessage('system-msg', 'Network error: ' + e.message);
            }
        }
    </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Agent API
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template_string(AGENT_HTML)


@app.route("/api/agent/transcribe", methods=["POST"])
def agent_transcribe():
    """Transcribe uploaded audio to text via Whisper."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400

    try:
        from openai import OpenAI
        client = OpenAI()

        audio_file = request.files["audio"]
        audio_buf = io.BytesIO(audio_file.read())
        audio_buf.name = audio_file.filename or "recording.webm"

        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_buf,
        )
        return jsonify({"text": transcript.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/agent/chat", methods=["POST"])
def agent_chat():
    """
    Main agentic chat endpoint.
    Handles conversation, tool calls (image gen, video gen), and TTS.
    """
    data = request.json
    session_id = data.get("session_id", "default")
    text = data.get("text", "")
    images = data.get("images", [])
    voice = data.get("voice", "nova")
    auto_speak = data.get("auto_speak", True)
    image_model = data.get("image_model", "seedream")  # noqa: F841 — kept for frontend compat

    # Get or create conversation
    if session_id not in conversations:
        conversations[session_id] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
    messages = conversations[session_id]

    # Build user message content
    user_content = []

    for img in images:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{img['type']};base64,{img['data']}"},
        })

    if text:
        user_content.append({"type": "text", "text": text})

    if len(user_content) == 1 and user_content[0]["type"] == "text":
        messages.append({"role": "user", "content": text})
    else:
        messages.append({"role": "user", "content": user_content})

    try:
        from openai import OpenAI
        client = OpenAI()

        # Call GPT-4o with tools
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=1024,
        )

        assistant_msg = response.choices[0].message
        tool_results_for_client = []

        # Handle tool calls in a loop (agent loop)
        while assistant_msg.tool_calls:
            messages.append(assistant_msg)

            for tool_call in assistant_msg.tool_calls:
                fn_name = tool_call.function.name
                try:
                    fn_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                try:
                    result = execute_tool(fn_name, fn_args)
                except Exception as tool_err:
                    result = {"status": "error", "message": str(tool_err)}

                # Collect media for client
                client_result = {}
                if "image_b64" in result:
                    client_result["image_b64"] = result["image_b64"]
                if "video_url" in result:
                    client_result["video_url"] = result["video_url"]
                if "video_b64" in result:
                    client_result["video_b64"] = result["video_b64"]
                if "model_name" in result:
                    client_result["model_name"] = result["model_name"]
                if "stdout" in result:
                    client_result["command_output"] = result["stdout"] + (result.get("stderr") or "")
                    client_result["returncode"] = result.get("returncode", 0)
                if "products" in result:
                    client_result["products"] = result["products"]
                    client_result["query"] = result.get("query", "")
                if client_result:
                    tool_results_for_client.append(client_result)

                # Send tool result back (without huge base64 in conversation)
                summary = {k: v for k, v in result.items() if k not in ("image_b64", "video_b64")}
                # For product results, keep only key fields to save token space
                if "products" in summary:
                    summary["products"] = [
                        {k: p[k] for k in ("asin", "title", "price", "rating", "url", "prime") if k in p and p[k]}
                        for p in summary["products"]
                    ]
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(summary),
                })

            # Get next response
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=1024,
            )
            assistant_msg = response.choices[0].message

        # Final text response
        final_text = assistant_msg.content or ""
        messages.append({"role": "assistant", "content": final_text})

        # Trim conversation if too long
        if len(messages) > 50:
            messages[:] = messages[:1] + messages[-30:]

        # Generate TTS if auto-speak
        audio_b64 = None
        if auto_speak and final_text.strip():
            try:
                tts_response = client.audio.speech.create(
                    model="tts-1",
                    voice=voice,
                    input=final_text[:4096],
                    response_format="mp3",
                )
                audio_b64 = base64.b64encode(tts_response.content).decode()
            except Exception:
                pass

        return jsonify({
            "text": final_text,
            "audio_b64": audio_b64,
            "tool_results": tool_results_for_client if tool_results_for_client else None,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Multimodal AI Agent Chat")
    print("  Open http://localhost:5002 in your browser")
    print("=" * 60 + "\n")

    app.run(
        host="0.0.0.0",
        port=5002,
        debug=True,
    )
