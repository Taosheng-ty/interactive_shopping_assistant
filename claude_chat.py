"""
Claude Code Web Chat (port 5004)
=================================
Each browser session spawns its own Claude Code subprocess with media tools.
Supports: image gen, video gen, upload, TTS — all via 

 Code + MCP.

Run:
  python claude_chat.py
  # Open http://localhost:5004
"""

import asyncio
import base64
import json
import os
import subprocess
import time as _time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

MCP_CONFIG = json.dumps({
    "mcpServers": {
        "media-tools": {
            "command": "python",
            "args": [str(Path(__file__).parent / "media_tools_mcp.py")],
            "env": {
                "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
                "ARK_API_KEY": os.environ.get("ARK_API_KEY", ""),
            }
        },
        "amazon-product-search": {
            "command": "/home/toyng/toyng_ws/projects/Personalized_Product_search/personalized_asin_rec/rufus_gym/src/RufusGym/.venv/bin/python3",
            "args": ["/home/toyng/toyng_ws/projects/Personalized_Product_search/mcp_server/server.py"],
            "env": {
                "PYTHONPATH": "/home/toyng/toyng_ws/projects/Personalized_Product_search/personalized_asin_rec/rufus_gym/src/RufusGym/src",
                "AMAZON_LOCALE": "en_US",
                "AMAZON_CUSTOMER_ID": "A1WT37BQN47R87"
            }
        }
    }
})

SYSTEM_PROMPT = """You are a visual shopping assistant with powerful media and Amazon search tools.

TOOLS:
- generate_image: Create images with Seedream 5.0. Returns public imgur URL. Supports multi-image blending for try-on (pass reference images).
- generate_video: Create videos with Seedance 2.0 (text-to-video, image-to-video with first_frame).
- batch_generate_images: Generate multiple images in parallel (JSON array input).
- batch_generate_videos: Generate up to 5 videos in parallel (JSON array input).
- upload_image: Upload local image to imgur for public URL.
- text_to_speech: Convert text to speech.
- list_generated_files: See created files.
- product_search: Search Amazon for products. Returns titles, prices, images, shopping links.
- virtual_tryon: Composite a product onto a subject image.

CAMERA: When camera is open, each message includes a captured frame with local path and public imgur URL.
You CAN and DO have camera access. NEVER say otherwise. Use the provided Public URL directly.

VISUAL SHOPPING WORKFLOW — execute when user shares a photo or says "shop"/"try on"/"find products":
1. ANALYZE: Identify the subject (person, pet, room, object). State your analysis briefly.
2. SEARCH: Use product_search for 3-5 relevant Amazon products matching the subject.
   - Person → clothing, accessories, shoes matching style
   - Pet → collars, beds, toys, outfits for breed/size
   - Room → furniture, decor, lighting
3. IMAGES FIRST (fast ~10s): Generate try-on/visualization images showing each product on/with the subject.
4. VIDEOS IN PARALLEL (slow ~60-90s): Use batch_generate_videos to launch up to 5 videos simultaneously. Use subject photo as first_frame. Tell user videos are rendering.
5. PRESENT: Show each result with product name, generated image, video (when ready), price, and Amazon shopping link.

RULES:
- Always do images BEFORE videos — never wait for videos to start images.
- Always run videos in parallel, never sequentially.
- Always include Amazon shopping links.
- For image-to-video, pass the subject photo URL as first_frame.
- When using camera frames, use the provided public URL directly.
- Keep commentary concise. Show file paths so users can find files."""

sessions = {}


def run_claude(prompt, session_id=None):
    """Run claude CLI and stream JSON output."""
    cmd = [
        "claude", "-p", prompt,
        "--output-format", "stream-json",
        "--mcp-config", MCP_CONFIG,
        "--permission-mode", "bypassPermissions",
        "--append-system-prompt", SYSTEM_PROMPT,
        "--bare",
    ]
    if session_id:
        cmd.extend(["--resume", session_id])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(Path(__file__).parent),
    )
    return proc


HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Claude Code Chat</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }
        :root {
            --bg: #0a0a0c; --surface: #111118; --surface2: #1a1a24;
            --border: rgba(255,255,255,0.06); --text: rgba(255,255,255,0.9);
            --text2: rgba(255,255,255,0.5); --text3: rgba(255,255,255,0.25);
            --accent: #7c6aef; --accent-bg: rgba(124,106,239,0.1);
            --green: #34d399; --amber: #fbbf24; --rose: #fb7185;
        }
        body {
            font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
            background: var(--bg); color: var(--text);
            height: 100dvh; display: flex; flex-direction: column;
            -webkit-font-smoothing: antialiased;
        }

        .header {
            padding: 16px 24px; border-bottom: 1px solid var(--border);
            display: flex; align-items: center; gap: 12px;
        }
        .header-dot {
            width: 10px; height: 10px; border-radius: 50%;
            background: var(--accent); box-shadow: 0 0 12px rgba(124,106,239,0.4);
        }
        .header h1 { font-size: 15px; font-weight: 600; }
        .header span { font-size: 12px; color: var(--text3); }
        .session-id { margin-left: auto; font-size: 11px; color: var(--text3); font-family: 'JetBrains Mono', monospace; }

        .chat-area {
            flex: 1; overflow-y: auto; padding: 20px 24px;
            display: flex; flex-direction: column; gap: 16px;
            scrollbar-width: thin; scrollbar-color: rgba(255,255,255,0.08) transparent;
        }

        .msg { max-width: 85%; animation: fadeIn 0.3s ease; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; } }
        .msg.user { align-self: flex-end; }
        .msg.assistant { align-self: flex-start; }
        .msg.system { align-self: center; }

        .msg-bubble {
            padding: 12px 16px; border-radius: 16px; font-size: 14px; line-height: 1.6;
        }
        .msg.user .msg-bubble {
            background: var(--accent-bg); border: 1px solid rgba(124,106,239,0.15);
        }
        .msg.assistant .msg-bubble {
            background: var(--surface); border: 1px solid var(--border);
        }
        .msg.system .msg-bubble {
            background: none; color: var(--text3); font-size: 12px; padding: 4px 0;
        }

        .msg-bubble pre {
            font-family: 'JetBrains Mono', monospace; font-size: 12px;
            background: rgba(0,0,0,0.3); padding: 10px 12px; border-radius: 8px;
            overflow-x: auto; margin: 8px 0; white-space: pre-wrap;
        }
        .msg-bubble code {
            font-family: 'JetBrains Mono', monospace; font-size: 12px;
            background: rgba(0,0,0,0.2); padding: 2px 6px; border-radius: 4px;
        }
        .msg-bubble img { max-width: 100%; border-radius: 10px; margin: 8px 0; cursor: pointer; }
        .msg-bubble video { max-width: 100%; border-radius: 10px; margin: 8px 0; }
        .msg-bubble audio { width: 100%; margin: 8px 0; }

        .tool-badge {
            display: inline-block; padding: 3px 10px; border-radius: 100px;
            font-size: 10px; font-weight: 600; letter-spacing: 0.06em;
            text-transform: uppercase; margin-bottom: 6px;
        }
        .tool-badge.running { background: rgba(251,191,36,0.12); color: var(--amber); animation: pulse 1.5s ease-in-out infinite; }
        .tool-badge.done { background: var(--accent-bg); color: var(--accent); }
        .tool-badge.error { background: rgba(251,113,133,0.12); color: var(--rose); }
        @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.5; } }

        .typing { align-self: flex-start; display: none; }
        .typing.show { display: block; }
        .typing .msg-bubble { color: var(--text2); }
        .typing-dots span {
            display: inline-block; width: 6px; height: 6px; border-radius: 50%;
            background: var(--text3); margin: 0 2px;
            animation: bounce 1.4s infinite both;
        }
        .typing-dots span:nth-child(2) { animation-delay: 0.16s; }
        .typing-dots span:nth-child(3) { animation-delay: 0.32s; }
        @keyframes bounce { 0%,80%,100% { transform: scale(0); } 40% { transform: scale(1); } }

        .input-area {
            padding: 16px 24px; border-top: 1px solid var(--border);
            display: flex; gap: 10px; align-items: flex-end;
        }
        .input-area textarea {
            flex: 1; background: var(--surface); border: 1px solid var(--border);
            border-radius: 14px; padding: 12px 16px; color: var(--text);
            font-family: inherit; font-size: 14px; resize: none;
            min-height: 44px; max-height: 160px; outline: none;
            transition: border-color 0.2s;
        }
        .input-area textarea:focus { border-color: rgba(124,106,239,0.3); }
        .input-area textarea::placeholder { color: var(--text3); }

        .send-btn, .upload-btn {
            width: 44px; height: 44px; border-radius: 12px; border: none;
            display: flex; align-items: center; justify-content: center;
            cursor: pointer; transition: all 0.2s; flex-shrink: 0;
        }
        .send-btn {
            background: var(--accent); color: white;
            box-shadow: 0 2px 12px rgba(124,106,239,0.3);
        }
        .send-btn:hover { box-shadow: 0 4px 20px rgba(124,106,239,0.4); transform: scale(1.05); }
        .send-btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
        .send-btn svg, .upload-btn svg { width: 18px; height: 18px; }

        .upload-btn, .camera-btn { background: var(--surface); border: 1px solid var(--border); color: var(--text2); }
        .upload-btn:hover, .camera-btn:hover { border-color: rgba(255,255,255,0.12); color: var(--text); }
        .camera-btn.recording, .live-btn.active { background: rgba(251,113,133,0.15); border-color: rgba(251,113,133,0.3); color: var(--rose); animation: pulse 1.5s ease-in-out infinite; }
        .live-btn.active svg { stroke: var(--rose); }
        .live-indicator { display: none; width: 8px; height: 8px; border-radius: 50%; background: var(--rose); box-shadow: 0 0 8px var(--rose); }
        .live-indicator.on { display: inline-block; animation: pulse 1s ease-in-out infinite; }

        .camera-preview {
            position: fixed; bottom: 90px; right: 24px; z-index: 100;
            background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
            padding: 8px; box-shadow: 0 8px 32px rgba(0,0,0,0.5);
            display: none; flex-direction: column; gap: 8px; align-items: center;
        }
        .camera-preview.show { display: flex; }
        .camera-preview video { width: 320px; border-radius: 10px; transform: scaleX(-1); }
        .camera-preview canvas { display: none; }
        .camera-actions { display: flex; gap: 8px; }
        .camera-actions button {
            padding: 8px 16px; border-radius: 8px; border: 1px solid var(--border);
            background: var(--surface2); color: var(--text); font-family: inherit;
            font-size: 12px; cursor: pointer; transition: all 0.2s;
        }
        .camera-actions button:hover { border-color: rgba(255,255,255,0.15); }
        .camera-actions button.primary { background: var(--accent); border-color: var(--accent); }
        .camera-actions button.danger { background: rgba(251,113,133,0.15); border-color: rgba(251,113,133,0.2); color: var(--rose); }

        /* Product result styles (renderProductResults) */
        .pr-shop-btn {
            display: inline-flex; align-items: center; gap: 6px;
            padding: 6px 14px; border-radius: 8px; font-size: 13px; font-weight: 600;
            background: var(--accent); color: #fff; text-decoration: none;
            transition: filter 0.2s;
        }
        .pr-shop-btn:hover { filter: brightness(1.15); }
        .pr-shop-btn::before { content: "\1F6D2"; }
        .pr-price { color: var(--green); font-weight: 700; font-variant-numeric: tabular-nums; }
        .pr-stars { color: #fbbf24; font-size: 14px; letter-spacing: 1px; white-space: nowrap; }
        .pr-reviews { color: var(--text); opacity: 0.5; font-size: 12px; }
        .pr-img { max-width: 180px; border-radius: 10px; margin: 6px 4px; border: 1px solid rgba(255,255,255,0.06); vertical-align: middle; }
    </style>
</head>
<body>
    <div class="header">
        <div class="header-dot"></div>
        <h1>Claude Code</h1>
        <span>shop · try-on · image · video · audio</span>
        <div class="live-indicator" id="liveIndicator"></div>
        <div class="session-id" id="sessionId">new session</div>
    </div>

    <div class="chat-area" id="chatArea">
        <div class="msg system"><div class="msg-bubble">Visual Shopping Assistant — capture/upload a photo, search Amazon, try on products, generate videos</div></div>
    </div>

    <div class="msg typing" id="typing"><div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div><div id="typingLabel" style="font-size:11px;color:var(--text3);margin-top:4px;display:none"></div></div></div>

    <div class="camera-preview" id="cameraPreview">
        <video id="camVideo" autoplay playsinline muted></video>
        <canvas id="camCanvas"></canvas>
        <div class="camera-actions">
            <button class="primary" onclick="capturePhoto()">📷 Capture Photo</button>
            <button id="recBtn" onclick="toggleRecordVideo()">🎬 Record Video</button>
            <button class="danger" onclick="closeCamera()">✕ Close</button>
        </div>
    </div>

    <div class="input-area">
        <input type="file" id="fileInput" style="display:none" accept="image/*,video/*,audio/*" onchange="handleUpload(event)">
        <button class="upload-btn" onclick="document.getElementById('fileInput').click()" title="Upload file">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        </button>
        <button class="camera-btn upload-btn" id="cameraBtn" onclick="toggleCamera()" title="Camera capture">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
        </button>
        <button class="live-btn upload-btn" id="liveBtn" onclick="toggleLive()" title="Go Live — real-time camera + voice with Gemini">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
            Live
        </button>
        <textarea id="msgInput" placeholder="Upload a photo or open camera, then ask to shop, try on, or generate..." rows="1"
            onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMsg()}"
            oninput="this.style.height='auto';this.style.height=Math.min(this.scrollHeight,160)+'px'"></textarea>
        <button class="send-btn" id="sendBtn" onclick="sendMsg()">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 2L11 13"/><path d="M22 2L15 22L11 13L2 9L22 2Z"/></svg>
        </button>
    </div>

    <script>
    let sessionId = null;
    let sending = false;

    function escapeHtml(t) { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; }

    function renderMarkdown(text) {
        // Basic markdown: code blocks, inline code, bold, images, video/audio file refs
        let html = escapeHtml(text);
        // Code blocks
        html = html.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');
        // Inline code
        html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
        // Bold
        html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
        // Detect image paths in output
        html = html.replace(/(outputs\/[^\s]+\.(png|jpg|jpeg|webp))/g, '<br><img src="/files/$1" alt="generated">');
        // Detect video paths
        html = html.replace(/(outputs\/[^\s]+\.(mp4|webm|mov))/g, '<br><video controls src="/files/$1"></video>');
        // Detect audio paths
        html = html.replace(/(outputs\/[^\s]+\.(mp3|wav|ogg))/g, '<br><audio controls src="/files/$1"></audio>');
        // Newlines
        html = html.replace(/\n/g, '<br>');
        return renderProductResults(html);
    }

    function renderProductResults(html) {
        // Amazon URLs -> "Shop on Amazon" buttons
        html = html.replace(
            /https?:\/\/(?:www\.)?amazon\.com\/(?:[^\s<"]*?\/)?(?:dp|gp\/product)\/([A-Z0-9]{10})[^\s<"]*/g,
            (url) => `<a class="pr-shop-btn" href="${url}" target="_blank" rel="noopener">Shop on Amazon</a>`
        );
        // Prices -> green styled spans
        html = html.replace(/(\$\d{1,6}(?:\.\d{2})?)(?!<\/span>)/g, '<span class="pr-price">$1</span>');
        // Star ratings -> visual stars
        html = html.replace(
            /(\d(?:\.\d)?)\s*(?:\/\s*5\s*stars?|out of 5\s*stars?|stars?\s*\((\d[\d,]*)\s*reviews?\))/gi,
            (_, rating, reviews) => {
                const r = parseFloat(rating); let s = '';
                for (let i = 1; i <= 5; i++) s += i <= r ? '\u2605' : i - 0.5 <= r ? '\u00BD' : '\u2606';
                const rv = reviews ? ` <span class="pr-reviews">(${reviews})</span>` : '';
                return `<span class="pr-stars" title="${r}/5">${s} ${r}</span>${rv}`;
            }
        );
        // Image URLs -> inline images (skip already-tagged ones)
        html = html.replace(
            /(?<!src=["'])(?<!<img[^>]*)(https?:\/\/[^\s<"]+\.(?:jpg|jpeg|png|webp))(?![^<]*<\/a>)/gi,
            '<img class="pr-img" src="$1" alt="product" loading="lazy">'
        );
        return html;
    }

    function addMsg(role, content, isHtml) {
        const area = document.getElementById('chatArea');
        const div = document.createElement('div');
        div.className = `msg ${role}`;
        const bubble = document.createElement('div');
        bubble.className = 'msg-bubble';
        if (isHtml) bubble.innerHTML = content;
        else bubble.innerHTML = renderMarkdown(content);
        div.appendChild(bubble);
        area.appendChild(div);
        area.scrollTop = area.scrollHeight;
        return bubble;
    }

    function showTyping(show, label) {
        document.getElementById('typing').classList.toggle('show', show);
        const lbl = document.getElementById('typingLabel');
        if (label) { lbl.textContent = label; lbl.style.display = 'block'; }
        else { lbl.style.display = 'none'; }
        if (show) document.getElementById('chatArea').scrollTop = document.getElementById('chatArea').scrollHeight;
    }

    async function captureAndUploadFrame() {
        const video = document.getElementById('camVideo');
        if (!camStream && !liveStream) return null;
        if (!video || video.videoWidth === 0) return null;
        const canvas = document.getElementById('camCanvas');
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
        return new Promise((resolve) => {
            canvas.toBlob(async (blob) => {
                if (!blob) { resolve(null); return; }
                const formData = new FormData();
                formData.append('file', blob, 'camera_frame.jpg');
                try {
                    const resp = await fetch('/api/upload', { method: 'POST', body: formData });
                    const data = await resp.json();
                    resolve(data.error ? null : data);
                } catch (e) { resolve(null); }
            }, 'image/jpeg', 0.9);
        });
    }

    async function sendMsg() {
        const input = document.getElementById('msgInput');
        const text = input.value.trim();
        if (!text || sending) return;

        addMsg('user', text);
        input.value = '';
        input.style.height = 'auto';
        sending = true;
        document.getElementById('sendBtn').disabled = true;
        showTyping(true);

        // If camera is open, auto-capture a frame and attach to message
        let finalMessage = text;
        if (camStream || liveStream) {
            const frameData = await captureAndUploadFrame();
            if (frameData) {
                addMsg('user', `<img src="/files/${frameData.filename}" style="max-width:180px;border-radius:8px;opacity:0.7;">`, true);
                finalMessage += `\n\n[Camera frame captured and saved to: ${frameData.saved_to}]`;
                if (frameData.public_url) finalMessage += `\n[Public URL: ${frameData.public_url}]`;
            }
        }

        try {
            const resp = await fetch('/api/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ message: finalMessage, session_id: sessionId })
            });

            showTyping(false);

            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let textBubble = null;
            let fullText = '';
            const toolCards = {};

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });

                const lines = buffer.split('\n');
                buffer = lines.pop();

                for (const line of lines) {
                    if (!line.startsWith('data: ')) continue;
                    let evt;
                    try { evt = JSON.parse(line.slice(6)); } catch { continue; }

                    if (evt.type === 'session') {
                        sessionId = evt.session_id;
                        document.getElementById('sessionId').textContent = sessionId.substring(0, 12) + '...';

                    } else if (evt.type === 'tool_start') {
                        const shortName = evt.name.replace(/^mcp__[^_]+__/, '');
                        showTyping(true, 'Running ' + shortName + '...');
                        const card = addMsg('assistant',
                            `<div class="tool-badge running">${escapeHtml(shortName)}</div>` +
                            `<div style="font-size:12px;color:var(--text2);margin:4px 0;max-height:60px;overflow:hidden">${escapeHtml(evt.input_preview || '')}</div>`,
                            true);
                        toolCards[evt.tool_id] = { el: card, name: shortName };

                    } else if (evt.type === 'tool_done') {
                        const tc = toolCards[evt.tool_id];
                        if (tc) {
                            tc.el.innerHTML =
                                `<div class="tool-badge done">${escapeHtml(tc.name)} ✓</div>` +
                                (evt.output_preview ? `<pre style="max-height:120px;overflow:auto">${escapeHtml(evt.output_preview)}</pre>` : '');
                        }

                    } else if (evt.type === 'text') {
                        showTyping(false);
                        if (!textBubble) textBubble = addMsg('assistant', '');
                        fullText += evt.text;
                        textBubble.innerHTML = renderMarkdown(fullText);
                        document.getElementById('chatArea').scrollTop = document.getElementById('chatArea').scrollHeight;

                    } else if (evt.type === 'done') {
                        if (evt.session_id) {
                            sessionId = evt.session_id;
                            document.getElementById('sessionId').textContent = sessionId.substring(0, 12) + '...';
                        }
                        if (evt.text && !textBubble) {
                            addMsg('assistant', evt.text);
                        } else if (evt.text && textBubble) {
                            textBubble.innerHTML = renderMarkdown(evt.text);
                        }

                    } else if (evt.type === 'error') {
                        addMsg('system', 'Error: ' + (evt.error || 'Unknown error'));
                    }
                }
            }
        } catch (e) {
            showTyping(false);
            addMsg('system', 'Network error: ' + e.message);
        }

        sending = false;
        document.getElementById('sendBtn').disabled = false;
        input.focus();
    }

    async function handleUpload(event) {
        const file = event.target.files[0];
        if (!file) return;

        addMsg('system', 'Uploading ' + file.name + '...');

        const formData = new FormData();
        formData.append('file', file);
        try {
            const resp = await fetch('/api/upload', { method: 'POST', body: formData });
            const data = await resp.json();
            if (data.error) {
                addMsg('system', 'Upload error: ' + data.error);
            } else {
                const isImg = file.type.startsWith('image/');
                let preview = isImg
                    ? `<img src="/files/${data.filename}" style="max-width:200px;border-radius:8px;">`
                    : `Uploaded: ${data.filename}`;
                addMsg('user', preview, true);

                // Auto-send a message telling Claude about the upload
                const ext = file.name.split('.').pop().toLowerCase();
                const type = ['png','jpg','jpeg','webp'].includes(ext) ? 'image' :
                             ['mp4','webm','mov'].includes(ext) ? 'video' : 'audio';
                const autoMsg = `I uploaded a ${type} file: ${data.saved_to}` + (data.public_url ? ` (public URL: ${data.public_url})` : '');

                document.getElementById('msgInput').value = autoMsg;
            }
        } catch (e) {
            addMsg('system', 'Upload failed: ' + e.message);
        }
        event.target.value = '';
    }

    // --- Camera ---
    let camStream = null;
    let mediaRecorder = null;
    let recordedChunks = [];
    let isRecording = false;

    async function toggleCamera() {
        const preview = document.getElementById('cameraPreview');
        if (camStream) {
            closeCamera();
        } else {
            try {
                camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: true });
                document.getElementById('camVideo').srcObject = camStream;
                preview.classList.add('show');
            } catch (e) {
                addMsg('system', 'Camera access denied: ' + e.message);
            }
        }
    }

    function closeCamera() {
        if (isRecording) toggleRecordVideo();
        if (camStream) { camStream.getTracks().forEach(t => t.stop()); camStream = null; }
        document.getElementById('camVideo').srcObject = null;
        document.getElementById('cameraPreview').classList.remove('show');
    }

    async function capturePhoto() {
        if (!camStream) return;
        const video = document.getElementById('camVideo');
        const canvas = document.getElementById('camCanvas');
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);

        canvas.toBlob(async (blob) => {
            if (!blob) return;
            addMsg('system', 'Uploading camera photo...');
            const formData = new FormData();
            formData.append('file', blob, 'camera_photo.jpg');
            try {
                const resp = await fetch('/api/upload', { method: 'POST', body: formData });
                const data = await resp.json();
                if (data.error) { addMsg('system', 'Upload error: ' + data.error); return; }
                addMsg('user', `<img src="/files/${data.filename}" style="max-width:240px;border-radius:8px;">`, true);
                const autoMsg = `I captured a photo from my camera. File: ${data.saved_to}` + (data.public_url ? ` (public URL: ${data.public_url})` : '');
                document.getElementById('msgInput').value = autoMsg;
                document.getElementById('msgInput').focus();
            } catch (e) { addMsg('system', 'Upload failed: ' + e.message); }
        }, 'image/jpeg', 0.9);
    }

    function toggleRecordVideo() {
        const btn = document.getElementById('recBtn');
        if (!isRecording) {
            if (!camStream) return;
            recordedChunks = [];
            mediaRecorder = new MediaRecorder(camStream, { mimeType: 'video/webm;codecs=vp9' });
            mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
            mediaRecorder.onstop = async () => {
                const blob = new Blob(recordedChunks, { type: 'video/webm' });
                addMsg('system', 'Uploading recorded video...');
                const formData = new FormData();
                formData.append('file', blob, 'camera_video.webm');
                try {
                    const resp = await fetch('/api/upload', { method: 'POST', body: formData });
                    const data = await resp.json();
                    if (data.error) { addMsg('system', 'Upload error: ' + data.error); return; }
                    addMsg('user', `<video controls src="/files/${data.filename}" style="max-width:240px;border-radius:8px;"></video>`, true);
                    document.getElementById('msgInput').value = `I recorded a video from my camera. File: ${data.saved_to}`;
                    document.getElementById('msgInput').focus();
                } catch (e) { addMsg('system', 'Upload failed: ' + e.message); }
            };
            mediaRecorder.start();
            isRecording = true;
            btn.textContent = '⏹ Stop Recording';
            btn.classList.add('danger');
            document.getElementById('cameraBtn').classList.add('recording');
        } else {
            mediaRecorder.stop();
            isRecording = false;
            btn.textContent = '🎬 Record Video';
            btn.classList.remove('danger');
            document.getElementById('cameraBtn').classList.remove('recording');
        }
    }

    // ========== Gemini Live Mode ==========
    const GEMINI_WS = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent';
    let liveWs = null;
    let liveStream = null;
    let liveMicCtx = null;
    let liveMicProc = null;
    let liveFrameInterval = null;
    let livePlaybackCtx = null;
    let livePlaybackQueue = [];
    let liveIsPlaying = false;
    let liveModelTranscript = '';
    let liveModelEl = null;

    async function toggleLive() {
        if (liveWs) { stopLive(); return; }

        const btn = document.getElementById('liveBtn');
        btn.classList.add('active');
        btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="6" y="6" width="12" height="12" rx="2"/></svg> Stop';
        document.getElementById('liveIndicator').classList.add('on');
        addMsg('system', 'Starting Gemini Live — camera + voice...');

        try {
            liveStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: true });
            // Show camera preview
            document.getElementById('camVideo').srcObject = liveStream;
            document.getElementById('cameraPreview').classList.add('show');
            // Hide capture buttons in live mode
            document.querySelector('.camera-actions').style.display = 'none';

            const resp = await fetch('/api/live/token');
            const tokenData = await resp.json();
            if (tokenData.error) { addMsg('system', 'Error: ' + tokenData.error); stopLive(); return; }

            const wsUrl = `${GEMINI_WS}?key=${tokenData.api_key}`;
            liveWs = new WebSocket(wsUrl);

            liveWs.onopen = () => {
                addMsg('system', 'Connected to Gemini Live');
                liveWs.send(JSON.stringify({
                    setup: {
                        model: 'models/gemini-2.5-flash-native-audio-latest',
                        generation_config: {
                            response_modalities: ['AUDIO'],
                            speech_config: { voice_config: { prebuilt_voice_config: { voice_name: 'Puck' } } }
                        },
                        input_audio_transcription: {},
                        output_audio_transcription: {},
                        system_instruction: { parts: [{ text: `You are a visual shopping assistant with live camera and voice.
You can see what the user's camera sees and hear them speak.

Tools available:
- generate_image: Create images with Seedream 5.0 (returns public URL)
- generate_video: Create videos with Seedance 2.0 (text-to-video, image-to-video)
- product_search: Search Amazon for products by keywords

WORKFLOW: When user shows something on camera and wants to shop:
1. Identify what's in the camera
2. Use product_search to find relevant Amazon products
3. Describe the products found (name, price)
4. Offer to generate try-on images or videos

When user asks to make a video from camera, set use_camera_frame=true.
Keep responses very short and direct.` }] },
                        tools: [{ function_declarations: [
                            { name: 'generate_image', description: 'Generate an image with Seedream 5.0. Can also do try-on by providing reference_images.', parameters: { type: 'OBJECT', properties: { prompt: { type: 'STRING' }, reference_images: { type: 'ARRAY', items: { type: 'STRING' }, description: 'URLs of reference images for multi-image blending/try-on' } }, required: ['prompt'] } },
                            { name: 'generate_video', description: 'Generate video with Seedance 2.0. Set use_camera_frame=true to use current camera view.', parameters: { type: 'OBJECT', properties: {
                                prompt: { type: 'STRING' },
                                use_camera_frame: { type: 'BOOLEAN', description: 'Capture camera frame as first_frame' },
                                image_urls: { type: 'ARRAY', items: { type: 'OBJECT', properties: { url: { type: 'STRING' }, role: { type: 'STRING' } } } },
                                duration: { type: 'INTEGER' }, ratio: { type: 'STRING' }, generate_audio: { type: 'BOOLEAN' }
                            }, required: ['prompt'] } },
                            { name: 'product_search', description: 'Search Amazon for products. Use when user wants to shop or find items.', parameters: { type: 'OBJECT', properties: {
                                keywords: { type: 'STRING', description: 'Search keywords' },
                                category: { type: 'STRING', description: 'Optional category filter' }
                            }, required: ['keywords'] } }
                        ]}]
                    }
                }));
            };

            liveWs.onmessage = async (event) => {
                try {
                    const text = event.data instanceof Blob ? await event.data.text() : event.data;
                    const msg = JSON.parse(text);
                    handleLiveMsg(msg);
                } catch (e) { console.error('Live parse error:', e); }
            };

            liveWs.onerror = () => { addMsg('system', 'Live connection error'); stopLive(); };
            liveWs.onclose = (e) => { addMsg('system', 'Live ended (code: ' + e.code + ')'); stopLive(); };

        } catch (e) {
            addMsg('system', 'Live error: ' + e.message);
            stopLive();
        }
    }

    function handleLiveMsg(msg) {
        if (msg.setupComplete) {
            addMsg('system', 'Live ready — speak or type');
            startLiveStreaming();
            return;
        }
        if (msg.serverContent) {
            const sc = msg.serverContent;
            if (sc.inputTranscription && sc.inputTranscription.text) {
                addMsg('user', sc.inputTranscription.text);
            }
            if (sc.modelTurn && sc.modelTurn.parts) {
                for (const part of sc.modelTurn.parts) {
                    if (part.inlineData && part.inlineData.mimeType && part.inlineData.mimeType.startsWith('audio/')) {
                        liveQueueAudio(part.inlineData.data);
                    }
                }
            }
            if (sc.outputTranscription && sc.outputTranscription.text) {
                if (!liveModelEl) { liveModelEl = addMsg('assistant', sc.outputTranscription.text); liveModelTranscript = sc.outputTranscription.text; }
                else { liveModelTranscript += sc.outputTranscription.text; liveModelEl.innerHTML = renderMarkdown(liveModelTranscript); }
            }
            if (sc.turnComplete) { liveModelEl = null; liveModelTranscript = ''; }
        }
        if (msg.toolCall) { handleLiveToolCalls(msg.toolCall); }
    }

    async function handleLiveToolCalls(toolCall) {
        const responses = [];
        for (const call of (toolCall.functionCalls || [])) {
            const args = call.args || {};
            if (call.name === 'generate_image') {
                addMsg('system', 'Generating image...');
                try {
                    const resp = await fetch('/api/live/tool', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ tool: 'generate_image', args }) });
                    const data = await resp.json();
                    if (data.image_b64) {
                        addMsg('assistant', `<div class="tool-badge done">Image · DALL-E 3</div><img src="data:image/png;base64,${data.image_b64}">`, true);
                        responses.push({ name: call.name, id: call.id, response: { result: 'Image generated. Public URL: ' + (data.public_url || 'unavailable') } });
                    } else {
                        responses.push({ name: call.name, id: call.id, response: { error: data.error || 'failed' } });
                    }
                } catch (e) { responses.push({ name: call.name, id: call.id, response: { error: e.message } }); }

            } else if (call.name === 'generate_video') {
                const reqArgs = Object.assign({}, args);
                if (reqArgs.use_camera_frame && liveStream) {
                    const canvas = document.getElementById('camCanvas');
                    const video = document.getElementById('camVideo');
                    if (video.videoWidth > 0) {
                        canvas.width = video.videoWidth; canvas.height = video.videoHeight;
                        canvas.getContext('2d').drawImage(video, 0, 0);
                        reqArgs.camera_frame_b64 = canvas.toDataURL('image/jpeg', 0.9).split(',')[1];
                    }
                }
                addMsg('system', 'Generating video (60-90s)...');
                try {
                    const resp = await fetch('/api/live/tool', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ tool: 'generate_video', args: reqArgs }) });
                    const data = await resp.json();
                    if (data.video_b64) {
                        addMsg('assistant', `<div class="tool-badge done">Video · Seedance 2.0</div><video controls autoplay loop src="data:video/mp4;base64,${data.video_b64}"></video>`, true);
                        responses.push({ name: call.name, id: call.id, response: { result: 'Video generated successfully.' } });
                    } else {
                        addMsg('system', 'Video error: ' + (data.error || 'unknown'));
                        responses.push({ name: call.name, id: call.id, response: { error: data.error || 'failed' } });
                    }
                } catch (e) { responses.push({ name: call.name, id: call.id, response: { error: e.message } }); }
            } else if (call.name === 'product_search') {
                addMsg('system', 'Searching Amazon for "' + (args.keywords || '') + '"...');
                try {
                    const resp = await fetch('/api/live/product-search', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(args) });
                    const data = await resp.json();
                    const products = data.products || data || [];
                    if (products.length > 0) {
                        let html = '<div class="tool-badge done">Amazon Search</div>';
                        html += '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-top:8px;">';
                        products.slice(0, 5).forEach(p => {
                            html += `<a href="${p.product_url || '#'}" target="_blank" rel="noopener" style="background:var(--surface2);border:1px solid var(--border);border-radius:10px;overflow:hidden;text-decoration:none;color:inherit;display:flex;flex-direction:column;">`;
                            if (p.image_url) html += `<img src="${p.image_url}" style="width:100%;aspect-ratio:1;object-fit:cover;" alt="">`;
                            html += `<div style="padding:8px;font-size:12px;"><div style="font-weight:600;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">${escapeHtml(p.title || '')}</div>`;
                            if (p.price) html += `<div style="color:var(--green);font-weight:700;margin-top:4px;">${escapeHtml(p.price)}</div>`;
                            if (p.rating) html += `<div style="color:var(--amber);font-size:11px;">★ ${p.rating}</div>`;
                            html += `</div></a>`;
                        });
                        html += '</div>';
                        addMsg('assistant', html, true);
                        const summary = products.slice(0, 5).map(p => `${p.title} - ${p.price}`).join('; ');
                        responses.push({ name: call.name, id: call.id, response: { result: `Found ${products.length} products: ${summary}` } });
                    } else {
                        responses.push({ name: call.name, id: call.id, response: { result: 'No products found.' } });
                    }
                } catch (e) { responses.push({ name: call.name, id: call.id, response: { error: e.message } }); }
            } else {
                responses.push({ name: call.name, id: call.id, response: { error: 'Unknown tool' } });
            }
        }
        if (responses.length && liveWs && liveWs.readyState === WebSocket.OPEN) {
            liveWs.send(JSON.stringify({ toolResponse: { functionResponses: responses } }));
        }
    }

    function startLiveStreaming() {
        if (!liveWs || !liveStream) return;
        // Mic audio
        const audioTrack = liveStream.getAudioTracks()[0];
        if (audioTrack) {
            liveMicCtx = new AudioContext({ sampleRate: 16000 });
            const src = liveMicCtx.createMediaStreamSource(new MediaStream([audioTrack]));
            liveMicProc = liveMicCtx.createScriptProcessor(4096, 1, 1);
            liveMicProc.onaudioprocess = (e) => {
                if (!liveWs || liveWs.readyState !== WebSocket.OPEN) return;
                const f32 = e.inputBuffer.getChannelData(0);
                const i16 = new Int16Array(f32.length);
                for (let i = 0; i < f32.length; i++) i16[i] = Math.max(-32768, Math.min(32767, Math.round(f32[i] * 32768)));
                const b64 = btoa(String.fromCharCode(...new Uint8Array(i16.buffer)));
                liveWs.send(JSON.stringify({ realtimeInput: { mediaChunks: [{ data: b64, mimeType: 'audio/pcm;rate=16000' }] } }));
            };
            src.connect(liveMicProc);
            liveMicProc.connect(liveMicCtx.destination);
        }
        // Camera frames
        const canvas = document.getElementById('camCanvas');
        const ctx2d = canvas.getContext('2d');
        const video = document.getElementById('camVideo');
        liveFrameInterval = setInterval(() => {
            if (!liveWs || liveWs.readyState !== WebSocket.OPEN || video.videoWidth === 0) return;
            canvas.width = 640; canvas.height = 480;
            ctx2d.drawImage(video, 0, 0, 640, 480);
            canvas.toBlob((blob) => {
                if (!blob) return;
                const reader = new FileReader();
                reader.onloadend = () => {
                    liveWs.send(JSON.stringify({ realtimeInput: { mediaChunks: [{ data: reader.result.split(',')[1], mimeType: 'image/jpeg' }] } }));
                };
                reader.readAsDataURL(blob);
            }, 'image/jpeg', 0.7);
        }, 1000);
    }

    function liveQueueAudio(b64) {
        const raw = atob(b64);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        const samples = new Int16Array(bytes.buffer);
        const f32 = new Float32Array(samples.length);
        for (let i = 0; i < samples.length; i++) f32[i] = samples[i] / 32768;
        livePlaybackQueue.push(f32);
        if (!liveIsPlaying) livePlayNext();
    }
    function livePlayNext() {
        if (livePlaybackQueue.length === 0) { liveIsPlaying = false; return; }
        liveIsPlaying = true;
        if (!livePlaybackCtx || livePlaybackCtx.state === 'closed') livePlaybackCtx = new AudioContext({ sampleRate: 24000 });
        if (livePlaybackCtx.state === 'suspended') livePlaybackCtx.resume();
        const samples = livePlaybackQueue.shift();
        const buf = livePlaybackCtx.createBuffer(1, samples.length, 24000);
        buf.getChannelData(0).set(samples);
        const src = livePlaybackCtx.createBufferSource();
        src.buffer = buf; src.connect(livePlaybackCtx.destination);
        src.onended = () => livePlayNext();
        src.start();
    }

    function stopLive() {
        if (liveFrameInterval) { clearInterval(liveFrameInterval); liveFrameInterval = null; }
        if (liveMicProc) { liveMicProc.disconnect(); liveMicProc = null; }
        if (liveMicCtx) { liveMicCtx.close().catch(()=>{}); liveMicCtx = null; }
        if (liveWs) { liveWs.close(); liveWs = null; }
        if (liveStream) { liveStream.getTracks().forEach(t => t.stop()); liveStream = null; }
        livePlaybackQueue = []; liveIsPlaying = false;
        document.getElementById('camVideo').srcObject = null;
        document.getElementById('cameraPreview').classList.remove('show');
        document.querySelector('.camera-actions').style.display = 'flex';
        const btn = document.getElementById('liveBtn');
        btn.classList.remove('active');
        btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg> Live';
        document.getElementById('liveIndicator').classList.remove('on');
    }

    // Text input also works in live mode — sends to Gemini
    const origSendMsg = sendMsg;
    sendMsg = async function() {
        if (liveWs && liveWs.readyState === WebSocket.OPEN) {
            const input = document.getElementById('msgInput');
            const text = input.value.trim();
            if (!text) return;
            addMsg('user', text);
            liveWs.send(JSON.stringify({ clientContent: { turns: [{ role: 'user', parts: [{ text }] }], turnComplete: true } }));
            input.value = ''; input.style.height = 'auto';
        } else {
            await origSendMsg();
        }
    };

    document.getElementById('msgInput').focus();
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/files/<path:filename>")
def serve_file(filename):
    return send_from_directory(".", filename)


@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["file"]
    ext = os.path.splitext(f.filename)[1] or ".bin"
    fname = f"upload_{uuid.uuid4().hex[:8]}{ext}"
    fpath = OUTPUT_DIR / fname
    f.save(str(fpath))

    public_url = None
    if ext.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        try:
            import requests as req
            img_bytes = fpath.read_bytes()
            import base64 as b64
            resp = req.post(
                "https://api.imgur.com/3/image",
                headers={"Authorization": "Client-ID 546c25a59c58ad7"},
                data={"image": b64.b64encode(img_bytes).decode(), "type": "base64"},
                timeout=30,
            )
            if resp.status_code == 200:
                public_url = resp.json()["data"]["link"]
        except Exception:
            pass

    return jsonify({"filename": f"outputs/{fname}", "saved_to": str(fpath), "public_url": public_url})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    message = data.get("message", "")
    session_id = data.get("session_id")

    if not message:
        return jsonify({"error": "No message"}), 400

    cmd = [
        "claude", "-p", message,
        "--output-format", "stream-json",
        "--verbose",
        "--mcp-config", MCP_CONFIG,
        "--permission-mode", "bypassPermissions",
        "--append-system-prompt", SYSTEM_PROMPT,
        "--bare",
    ]
    if session_id:
        cmd.extend(["--resume", session_id])

    def generate():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(Path(__file__).parent),
            )

            result_text = ""
            new_session_id = session_id
            current_tool = None

            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type", "")

                if etype == "system" and event.get("subtype") == "init":
                    new_session_id = event.get("session_id", session_id)
                    yield f"data: {json.dumps({'type': 'session', 'session_id': new_session_id})}\n\n"

                elif etype == "assistant":
                    msg = event.get("message", {})
                    content_blocks = msg.get("content", [])
                    for block in content_blocks:
                        btype = block.get("type", "")

                        if btype == "tool_use":
                            tool_name = block.get("name", "unknown")
                            tool_input = json.dumps(block.get("input", {}))[:300]
                            current_tool = block.get("id", "")
                            yield f"data: {json.dumps({'type': 'tool_start', 'name': tool_name, 'input_preview': tool_input, 'tool_id': current_tool})}\n\n"

                        elif btype == "tool_result":
                            content = block.get("content", "")
                            if isinstance(content, list):
                                content = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
                            yield f"data: {json.dumps({'type': 'tool_done', 'tool_id': current_tool, 'output_preview': str(content)[:500]})}\n\n"

                        elif btype == "text":
                            text_chunk = block.get("text", "")
                            if text_chunk:
                                result_text += text_chunk
                                yield f"data: {json.dumps({'type': 'text', 'text': text_chunk})}\n\n"

                elif etype == "result":
                    final_text = event.get("result", result_text)
                    final_sid = event.get("session_id", new_session_id)
                    yield f"data: {json.dumps({'type': 'done', 'text': final_text, 'session_id': final_sid})}\n\n"

            proc.wait(timeout=600)
            if proc.returncode != 0:
                stderr = proc.stderr.read()[:500] if proc.stderr else ""
                yield f"data: {json.dumps({'type': 'error', 'error': f'Claude exited with code {proc.returncode}: {stderr}'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"

    return Response(generate(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@app.route("/api/live/token")
def live_token():
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        return jsonify({"error": "GOOGLE_API_KEY not set"}), 500
    return jsonify({"api_key": api_key})


@app.route("/api/live/tool", methods=["POST"])
def live_tool():
    """Execute media tools for Gemini Live mode."""
    import requests as req

    data = request.json
    tool = data.get("tool")
    args = data.get("args", {})

    if tool == "generate_image":
        try:
            from byteplussdkarkruntime import Ark
            ark_key = os.environ.get("ARK_API_KEY")
            if not ark_key:
                return jsonify({"error": "ARK_API_KEY not set"}), 500
            client = Ark(
                base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
                api_key=ark_key,
            )
            gen_kwargs = dict(
                model="seedream-5-0-260128",
                prompt=args.get("prompt", ""),
                size="2k",
                response_format="b64_json",
                watermark=False,
            )
            ref_images = args.get("image", args.get("reference_images"))
            if ref_images:
                gen_kwargs["image"] = ref_images if isinstance(ref_images, list) else [ref_images]
            response = client.images.generate(**gen_kwargs)
            img_b64 = response.data[0].b64_json
            img_bytes = base64.b64decode(img_b64)
            img_path = OUTPUT_DIR / f"live_img_{uuid.uuid4().hex[:8]}.png"
            img_path.write_bytes(img_bytes)
            try:
                pub_resp = req.post(
                    "https://api.imgur.com/3/image",
                    headers={"Authorization": "Client-ID 546c25a59c58ad7"},
                    data={"image": base64.b64encode(img_bytes).decode(), "type": "base64"},
                    timeout=30,
                )
                public_url = pub_resp.json()["data"]["link"] if pub_resp.status_code == 200 else None
            except Exception:
                public_url = None
            return jsonify({"image_b64": img_b64, "public_url": public_url, "saved_to": str(img_path)})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif tool == "generate_video":
        try:
            from byteplussdkarkruntime import Ark
            import time as _time

            ark_key = os.environ.get("ARK_API_KEY")
            if not ark_key:
                return jsonify({"error": "ARK_API_KEY not set"}), 500

            client = Ark(
                base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
                api_key=ark_key,
            )

            # Handle camera frame
            camera_b64 = args.pop("camera_frame_b64", None)
            if camera_b64:
                frame_bytes = base64.b64decode(camera_b64)
                try:
                    pub_resp = req.post(
                        "https://api.imgur.com/3/image",
                        headers={"Authorization": "Client-ID 546c25a59c58ad7"},
                        data={"image": base64.b64encode(frame_bytes).decode(), "type": "base64"},
                        timeout=30,
                    )
                    frame_url = pub_resp.json()["data"]["link"]
                except Exception:
                    return jsonify({"error": "Failed to upload camera frame"}), 500

                role = args.pop("camera_frame_role", "first_frame") or "first_frame"
                if "image_urls" not in args:
                    args["image_urls"] = []
                args["image_urls"].insert(0, {"url": frame_url, "role": role})
            args.pop("use_camera_frame", None)

            content = []
            prompt = args.get("prompt", "")
            if prompt:
                content.append({"type": "text", "text": prompt})
            for img in args.get("image_urls", []):
                item = {"type": "image_url", "image_url": {"url": img["url"]}}
                if img.get("role"):
                    item["role"] = img["role"]
                content.append(item)

            create_result = client.content_generation.tasks.create(
                model="dreamina-seedance-2-0-fast-260128",
                content=content,
                generate_audio=args.get("generate_audio", True),
                ratio=args.get("ratio", "16:9"),
                duration=args.get("duration", 5),
                watermark=False,
            )
            task_id = create_result.id

            for _ in range(60):
                _time.sleep(10)
                get_result = client.content_generation.tasks.get(task_id=task_id)
                if get_result.status == "succeeded":
                    video_url = get_result.content.video_url
                    video_bytes = req.get(video_url, timeout=120).content
                    vid_path = OUTPUT_DIR / f"live_vid_{uuid.uuid4().hex[:8]}.mp4"
                    vid_path.write_bytes(video_bytes)
                    return jsonify({"video_b64": base64.b64encode(video_bytes).decode(), "saved_to": str(vid_path)})
                if get_result.status == "failed":
                    return jsonify({"error": f"Seedance failed: {get_result.error}"}), 500

            return jsonify({"error": "Seedance timed out"}), 500
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    elif tool == "product_search":
        keywords = args.get("keywords", "").strip()
        if not keywords:
            return jsonify({"error": "keywords is required"}), 400
        try:
            from amazon_search_helper import search_amazon_products
            results = search_amazon_products(keywords=keywords, category=args.get("category"))
            products = [
                {"title": p.get("title", ""), "price": p.get("price", ""),
                 "image_url": p.get("image_url", ""), "product_url": p.get("product_url", ""),
                 "rating": p.get("rating"), "asin": p.get("asin", "")}
                for p in (results or [])
            ]
            return jsonify({"products": products})
        except ImportError:
            return jsonify({"error": "amazon_search_helper not available"}), 500
        except Exception as e:
            return jsonify({"error": f"Product search failed: {e}"}), 500

    return jsonify({"error": f"Unknown tool: {tool}"}), 400


@app.route("/api/live/product-search", methods=["POST"])
def live_product_search():
    data = request.json or {}
    keywords = data.get("keywords", "").strip()
    if not keywords:
        return jsonify({"error": "keywords is required"}), 400
    try:
        from amazon_search_helper import search_amazon_products
        results = search_amazon_products(keywords=keywords, category=data.get("category"))
        products = [
            {"title": p.get("title", ""), "price": p.get("price", ""),
             "image_url": p.get("image_url", ""), "product_url": p.get("product_url", ""),
             "rating": p.get("rating"), "asin": p.get("asin", "")}
            for p in (results or [])
        ]
        return jsonify({"products": products})
    except ImportError:
        return jsonify({"error": "amazon_search_helper not available"}), 500
    except Exception as e:
        return jsonify({"error": f"Product search failed: {e}"}), 500


# ---------------------------------------------------------------------------
# Shopping Workflow  (one-call orchestration)
# ---------------------------------------------------------------------------

_video_tasks: dict[str, dict] = {}  # task_id -> {status, product, ...}


def _upload_bytes_to_imgur(img_bytes: bytes) -> str:
    """Upload raw image bytes to imgur, return public URL."""
    import requests as req
    resp = req.post(
        "https://api.imgur.com/3/image",
        headers={"Authorization": "Client-ID 546c25a59c58ad7"},
        data={"image": base64.b64encode(img_bytes).decode(), "type": "base64"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["data"]["link"]


def _generate_tryon_image(subject_url: str, product: dict) -> dict:
    """Generate a virtual try-on image via Seedream 5.0 multi-image blending."""
    from byteplussdkarkruntime import Ark
    ark_key = os.environ.get("ARK_API_KEY")
    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=ark_key,
    )
    product_img = product.get("image_url", "")
    prompt = (
        f"The subject in image 1 wearing/using the product from image 2: "
        f"{product['title']}. Photorealistic, natural lighting, the product looks "
        f"exactly like the original."
    )
    gen_kwargs = dict(
        model="seedream-5-0-260128",
        prompt=prompt,
        size="2k",
        response_format="b64_json",
        watermark=False,
    )
    if product_img:
        gen_kwargs["image"] = [subject_url, product_img]
    resp = client.images.generate(**gen_kwargs)
    img_bytes = base64.b64decode(resp.data[0].b64_json)
    path = OUTPUT_DIR / f"tryon_{uuid.uuid4().hex[:8]}.png"
    path.write_bytes(img_bytes)
    public_url = _upload_bytes_to_imgur(img_bytes)
    return {"local_path": str(path), "public_url": public_url}


def _start_video_task(tryon_url: str, product: dict) -> str:
    """Kick off a Seedance 2.0 video gen and return the Ark task_id."""
    from byteplussdkarkruntime import Ark
    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=os.environ.get("ARK_API_KEY"),
    )
    content = [
        {"type": "text", "text": f"A short fashion/product showcase video of a person wearing {product['title']}. Slow cinematic motion, studio lighting."},
        {"type": "image_url", "image_url": {"url": tryon_url}, "role": "first_frame"},
    ]
    result = client.content_generation.tasks.create(
        model="dreamina-seedance-2-0-fast-260128",
        content=content, generate_audio=True, ratio="9:16", duration=5, watermark=False,
    )
    return result.id


@app.route("/api/shopping-workflow", methods=["POST"])
def shopping_workflow():
    """Orchestrate: search -> try-on images (parallel) -> video gen (parallel).

    POST JSON: { subject_image_url, search_keywords, num_products? }
    """
    data = request.json or {}
    subject_url = data.get("subject_image_url", "")
    keywords = data.get("search_keywords", "")
    num = min(int(data.get("num_products", 5)), 10)

    if not subject_url or not keywords:
        return jsonify({"error": "subject_image_url and search_keywords are required"}), 400

    # 1. Search Amazon
    from amazon_search_helper import search_amazon
    products = search_amazon(keywords, max_results=num)

    # 2. Generate try-on images in parallel
    tryon_results: list[dict] = [{}] * len(products)
    with ThreadPoolExecutor(max_workers=num) as pool:
        fut_to_idx = {
            pool.submit(_generate_tryon_image, subject_url, p): i
            for i, p in enumerate(products)
        }
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                tryon_results[idx] = fut.result()
            except Exception as e:
                tryon_results[idx] = {"error": str(e)}

    # 3. Start video generation in parallel (non-blocking — returns task IDs)
    video_task_ids: list[str | None] = [None] * len(products)
    with ThreadPoolExecutor(max_workers=num) as pool:
        fut_to_idx = {}
        for i, (prod, tryon) in enumerate(zip(products, tryon_results)):
            if tryon.get("public_url"):
                fut_to_idx[pool.submit(_start_video_task, tryon["public_url"], prod)] = i
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                tid = fut.result()
                video_task_ids[idx] = tid
                _video_tasks[tid] = {"status": "running", "product": products[idx]["title"]}
            except Exception as e:
                video_task_ids[idx] = None
                tryon_results[idx].setdefault("video_error", str(e))

    # 4. Build response
    results = []
    for i, product in enumerate(products):
        results.append({
            "product": product,
            "tryon_image": tryon_results[i],
            "video_task_id": video_task_ids[i],
        })

    return jsonify({"results": results, "poll_url": "/api/shopping-workflow/status"})


@app.route("/api/shopping-workflow/status", methods=["GET"])
def shopping_workflow_status():
    """Poll video generation progress.

    GET ?task_ids=id1,id2,...  (comma-separated Ark task IDs)
    """
    import requests as req
    from byteplussdkarkruntime import Ark

    raw = request.args.get("task_ids", "")
    task_ids = [t.strip() for t in raw.split(",") if t.strip()]
    if not task_ids:
        return jsonify({"error": "task_ids query param required"}), 400

    client = Ark(
        base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
        api_key=os.environ.get("ARK_API_KEY"),
    )

    statuses = {}
    for tid in task_ids:
        try:
            r = client.content_generation.tasks.get(task_id=tid)
            entry = {"status": r.status}
            if r.status == "succeeded":
                video_url = r.content.video_url
                vid_bytes = req.get(video_url, timeout=120).content
                vid_path = OUTPUT_DIR / f"shop_vid_{uuid.uuid4().hex[:8]}.mp4"
                vid_path.write_bytes(vid_bytes)
                entry["video_url"] = video_url
                entry["local_path"] = str(vid_path)
                _video_tasks.pop(tid, None)
            elif r.status == "failed":
                entry["error"] = str(getattr(r, "error", "unknown"))
                _video_tasks.pop(tid, None)
        except Exception as e:
            entry = {"status": "error", "error": str(e)}
        statuses[tid] = entry

    return jsonify({"tasks": statuses})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Claude Code Web Chat")
    print("  Open http://localhost:5004")
    print("  Each session runs its own Claude Code instance")
    print("  Click 'Live' for real-time camera + voice via Gemini")
    print("=" * 60 + "\n")

    app.run(host="0.0.0.0", port=5004, debug=True)
