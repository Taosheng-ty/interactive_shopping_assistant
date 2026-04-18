"""
Live Camera + Voice with Gemini Live API
==========================================
Real-time video + audio conversation using your webcam and microphone.
Gemini sees what your camera sees, talks back, and can generate images/videos.

Run:
  python live_camera.py
  # Open http://localhost:5003 in your browser
"""

import base64
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, jsonify, render_template_string, request

# --- Amazon MCP Server configuration ---
MCP_PYTHON = "/home/toyng/toyng_ws/projects/Personalized_Product_search/personalized_asin_rec/rufus_gym/src/RufusGym/.venv/bin/python3"
MCP_SERVER_SCRIPT = "/home/toyng/toyng_ws/projects/Personalized_Product_search/mcp_server/server.py"
MCP_ENV = {
    "PYTHONPATH": "/home/toyng/toyng_ws/projects/Personalized_Product_search/personalized_asin_rec/rufus_gym/src/RufusGym/src",
    "AMAZON_LOCALE": "en_US",
    "AMAZON_CUSTOMER_ID": "A1WT37BQN47R87",
    "HOME": os.environ.get("HOME", "/home/toyng"),
    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
}


def call_mcp_product_search(keywords: str) -> dict:
    """
    Call the Amazon MCP server's product_search tool via subprocess + JSON-RPC over stdio.

    Sends an initialize handshake, then a tools/call request, then reads back the result.
    """
    # Build JSON-RPC messages
    init_request = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "live-camera", "version": "1.0.0"},
        }
    })
    init_notify = json.dumps({
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
    })
    tool_request = json.dumps({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "product_search",
            "arguments": {"keywords": keywords},
        }
    })

    # Combine as newline-delimited messages
    stdin_payload = init_request + "\n" + init_notify + "\n" + tool_request + "\n"

    try:
        proc = subprocess.run(
            [MCP_PYTHON, MCP_SERVER_SCRIPT],
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=60,
            env=MCP_ENV,
        )

        # Parse all JSON-RPC responses from stdout (one per line)
        responses = []
        for line in proc.stdout.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                responses.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        # Find the response to our tools/call request (id=2)
        tool_response = None
        for resp in responses:
            if isinstance(resp, dict) and resp.get("id") == 2:
                tool_response = resp
                break

        if not tool_response:
            return {"error": f"No tool response found. Got {len(responses)} responses. stderr: {proc.stderr[-500:] if proc.stderr else '(none)'}"}

        if "error" in tool_response:
            return {"error": tool_response["error"]}

        # Extract content from result
        result = tool_response.get("result", {})
        content_list = result.get("content", [])
        for content_item in content_list:
            if content_item.get("type") == "text":
                try:
                    return json.loads(content_item["text"])
                except json.JSONDecodeError:
                    return {"raw_text": content_item["text"]}

        return {"error": "No text content in tool response", "raw_result": result}

    except subprocess.TimeoutExpired:
        return {"error": "MCP server timed out (60s)"}
    except Exception as e:
        return {"error": f"MCP call failed: {str(e)}"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

@app.before_request
def reload_env():
    load_dotenv(override=True)


LIVE_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Live Camera AI</title>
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
            --emerald-soft: rgba(52,211,153,0.12);
            --rose: #fb7185;
            --rose-soft: rgba(251,113,133,0.12);
            --amber: #fbbf24;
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

        body::before {
            content: '';
            position: fixed;
            inset: 0;
            background:
                radial-gradient(ellipse 600px 600px at 15% 20%, rgba(124,106,239,0.08), transparent 70%),
                radial-gradient(ellipse 500px 500px at 85% 75%, rgba(52,211,153,0.05), transparent 70%);
            pointer-events: none;
            z-index: 0;
        }

        body::after {
            content: '';
            position: fixed;
            inset: 0;
            opacity: 0.025;
            background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
            pointer-events: none;
            z-index: 50;
        }

        .header {
            position: relative; z-index: 10;
            padding: 20px 28px;
            display: flex; align-items: center; justify-content: space-between;
        }
        .header-inner {
            display: flex; align-items: center; gap: 14px;
            background: var(--glass);
            backdrop-filter: blur(40px) saturate(1.4);
            -webkit-backdrop-filter: blur(40px) saturate(1.4);
            border: 1px solid var(--glass-border);
            border-radius: 100px;
            padding: 10px 24px 10px 18px;
            box-shadow: 0 0 0 1px rgba(255,255,255,0.02), 0 8px 40px rgba(0,0,0,0.5);
        }
        .header-orb {
            width: 32px; height: 32px; border-radius: 50%;
            background: linear-gradient(135deg, var(--accent), var(--emerald));
            display: flex; align-items: center; justify-content: center; flex-shrink: 0;
            box-shadow: 0 0 20px var(--accent-glow);
        }
        .header-orb svg { width: 16px; height: 16px; stroke: white; stroke-width: 1.5; fill: none; }
        .header h1 { font-size: 15px; font-weight: 600; letter-spacing: -0.02em; }
        .header-subtitle { font-size: 12px; color: var(--text-tertiary); font-weight: 400; }

        .status-pill {
            display: flex; align-items: center; gap: 8px;
            background: var(--glass); backdrop-filter: blur(40px);
            border: 1px solid var(--glass-border); border-radius: 100px;
            padding: 8px 18px;
            font-size: 12px; font-weight: 500; color: var(--text-secondary);
            transition: all 0.5s var(--spring);
        }
        .status-dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: var(--text-tertiary);
            transition: all 0.5s var(--spring);
        }
        .status-pill.connected .status-dot { background: var(--emerald); box-shadow: 0 0 12px rgba(52,211,153,0.5); }
        .status-pill.connected { color: var(--emerald); border-color: rgba(52,211,153,0.15); }

        .main {
            flex: 1; display: flex; gap: 16px;
            padding: 0 28px 16px;
            position: relative; z-index: 1; overflow: hidden;
        }

        .video-panel { flex: 1; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
        .video-shell {
            flex: 1; padding: 3px;
            background: var(--glass); border: 1px solid var(--glass-border);
            border-radius: var(--radius-2xl); overflow: hidden; position: relative;
        }
        .video-core {
            width: 100%; height: 100%;
            border-radius: calc(var(--radius-2xl) - 3px);
            overflow: hidden; background: var(--surface-1); position: relative;
        }
        #webcam { width: 100%; height: 100%; object-fit: cover; display: block; transform: scaleX(-1); }
        .video-overlay {
            position: absolute; bottom: 16px; left: 16px; right: 16px;
            display: flex; justify-content: space-between; align-items: flex-end;
            pointer-events: none;
        }
        .video-overlay > * { pointer-events: auto; }
        .camera-label {
            padding: 6px 14px; background: rgba(0,0,0,0.6);
            backdrop-filter: blur(20px); border-radius: 100px;
            font-size: 11px; font-weight: 500; color: rgba(255,255,255,0.7); letter-spacing: 0.04em;
        }

        .transcript-panel { width: 380px; display: flex; flex-direction: column; gap: 12px; flex-shrink: 0; }
        .transcript-shell {
            flex: 1; padding: 2px;
            background: var(--glass); border: 1px solid var(--glass-border);
            border-radius: var(--radius-xl); display: flex; flex-direction: column; overflow: hidden;
        }
        .transcript-header {
            padding: 16px 18px 12px; font-size: 11px;
            text-transform: uppercase; letter-spacing: 0.15em;
            color: var(--text-tertiary); font-weight: 600;
            border-bottom: 1px solid var(--glass-border);
        }
        .transcript-body {
            flex: 1; overflow-y: auto; padding: 12px;
            display: flex; flex-direction: column; gap: 8px;
            scrollbar-width: thin; scrollbar-color: rgba(255,255,255,0.08) transparent;
        }
        .transcript-body::-webkit-scrollbar { width: 4px; }
        .transcript-body::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 2px; }

        .t-msg {
            padding: 10px 14px; border-radius: 14px;
            font-size: 13px; line-height: 1.5;
            animation: fadeUp 0.4s var(--spring) both;
        }
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .t-msg.user {
            align-self: flex-end;
            background: var(--accent-soft); color: rgba(255,255,255,0.85);
            border: 1px solid rgba(124,106,239,0.1);
        }
        .t-msg.model {
            align-self: flex-start;
            background: var(--surface-2); color: var(--text-primary);
            border: 1px solid var(--glass-border);
        }
        .t-msg.system {
            align-self: center; background: transparent;
            color: var(--text-tertiary); font-size: 11px; padding: 4px 0;
        }
        .t-msg.tool {
            align-self: flex-start;
            background: var(--surface-2); color: var(--text-primary);
            border: 1px solid var(--glass-border);
            max-width: 100%;
        }
        .t-msg .tool-badge {
            display: inline-block; padding: 3px 10px;
            background: var(--accent-soft); color: var(--accent);
            border-radius: 100px; font-size: 10px; font-weight: 600;
            letter-spacing: 0.08em; text-transform: uppercase;
            margin-bottom: 8px;
        }
        .t-msg .tool-badge.generating {
            background: rgba(251,191,36,0.12); color: var(--amber);
            animation: pulse 1.5s ease-in-out infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        .t-msg img {
            max-width: 100%; border-radius: 10px; margin-top: 8px;
            cursor: pointer; transition: transform 0.4s var(--spring);
        }
        .t-msg img:hover { transform: scale(1.02); }
        .t-msg video {
            max-width: 100%; border-radius: 10px; margin-top: 8px;
        }

        .controls {
            position: relative; z-index: 10;
            padding: 0 28px 24px;
            display: flex; justify-content: center; align-items: center; gap: 12px;
            flex-wrap: wrap;
        }
        .ctrl-btn {
            display: flex; align-items: center; justify-content: center; gap: 10px;
            padding: 14px 28px; border-radius: 100px;
            border: 1px solid var(--glass-border); background: var(--glass);
            backdrop-filter: blur(40px);
            color: var(--text-secondary); font-family: inherit; font-size: 13px; font-weight: 500;
            cursor: pointer; transition: all 0.5s var(--spring);
        }
        .ctrl-btn svg { width: 18px; height: 18px; stroke: currentColor; stroke-width: 1.5; fill: none; }
        .ctrl-btn:hover { border-color: rgba(255,255,255,0.12); color: var(--text-primary); transform: scale(1.03); }
        .ctrl-btn:active { transform: scale(0.97); }
        .ctrl-btn.primary {
            background: var(--accent); border-color: var(--accent); color: white;
            box-shadow: 0 4px 24px var(--accent-glow);
        }
        .ctrl-btn.primary:hover { box-shadow: 0 8px 32px var(--accent-glow); }
        .ctrl-btn.danger {
            background: var(--rose-soft); border-color: rgba(251,113,133,0.2); color: var(--rose);
        }
        .ctrl-btn.danger:hover { background: rgba(251,113,133,0.2); }

        .text-input-wrap {
            flex: 1; max-width: 420px;
            display: flex; gap: 8px;
        }
        .text-input-wrap input {
            flex: 1; padding: 12px 18px; border-radius: 100px;
            border: 1px solid var(--glass-border); background: var(--glass);
            color: var(--text-primary); font-family: inherit; font-size: 13px; outline: none;
        }
        .text-input-wrap input::placeholder { color: var(--text-tertiary); }

        .visualizer {
            position: absolute; bottom: 16px; right: 16px;
            display: flex; align-items: flex-end; gap: 2px; height: 32px;
            opacity: 0; transition: opacity 0.5s var(--spring);
        }
        .visualizer.active { opacity: 1; }
        .viz-bar {
            width: 3px; background: var(--accent); border-radius: 2px;
            transition: height 0.1s ease; min-height: 3px;
        }

        /* --- Product cards --- */
        .product-grid {
            display: flex;
            flex-direction: column;
            gap: 10px;
            margin-top: 8px;
            max-height: 500px;
            overflow-y: auto;
            scrollbar-width: thin;
            scrollbar-color: rgba(255,255,255,0.08) transparent;
        }
        .product-grid::-webkit-scrollbar { width: 4px; }
        .product-grid::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius: 2px; }

        .product-card {
            display: flex;
            gap: 10px;
            padding: 10px;
            background: var(--surface-3);
            border: 1px solid var(--glass-border);
            border-radius: 12px;
            transition: border-color 0.3s var(--spring), transform 0.2s var(--spring);
            cursor: pointer;
            text-decoration: none;
            color: inherit;
        }
        .product-card:hover {
            border-color: rgba(255,169,0,0.4);
            transform: translateY(-1px);
        }
        .product-card-img {
            width: 72px;
            height: 72px;
            border-radius: 8px;
            object-fit: contain;
            background: rgba(255,255,255,0.06);
            flex-shrink: 0;
        }
        .product-card-info {
            flex: 1;
            min-width: 0;
            display: flex;
            flex-direction: column;
            gap: 3px;
        }
        .product-card-title {
            font-size: 12px;
            font-weight: 500;
            line-height: 1.35;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            color: var(--text-primary);
        }
        .product-card-price {
            font-size: 14px;
            font-weight: 700;
            color: #ffa900;
        }
        .product-card-price .original-price {
            font-size: 11px;
            font-weight: 400;
            color: var(--text-tertiary);
            text-decoration: line-through;
            margin-left: 6px;
        }
        .product-card-meta {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 10px;
            color: var(--text-secondary);
        }
        .product-card-stars {
            color: #ffa900;
            letter-spacing: -1px;
        }
        .product-card-prime {
            display: inline-block;
            padding: 1px 5px;
            background: rgba(0,115,195,0.15);
            color: #00a8e1;
            border-radius: 4px;
            font-size: 9px;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .product-card-deal {
            display: inline-block;
            padding: 1px 5px;
            background: rgba(204,12,57,0.15);
            color: #cc0c39;
            border-radius: 4px;
            font-size: 9px;
            font-weight: 600;
        }

        @media (max-width: 768px) {
            .main { flex-direction: column; padding: 0 16px 12px; }
            .transcript-panel { width: 100%; max-height: 240px; }
            .header { padding: 14px 16px; }
            .controls { padding: 0 16px 16px; }
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="header-inner">
            <div class="header-orb">
                <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>
            </div>
            <div>
                <h1>Live Camera</h1>
                <span class="header-subtitle">vision &middot; voice &middot; Seedream 5.0 &middot; Seedance 2.0 &middot; Amazon Shopping</span>
            </div>
        </div>
        <div class="status-pill" id="statusPill">
            <div class="status-dot"></div>
            <span id="statusText">Disconnected</span>
        </div>
    </div>

    <div class="main">
        <div class="video-panel">
            <div class="video-shell">
                <div class="video-core">
                    <video id="webcam" autoplay playsinline muted></video>
                    <div class="video-overlay">
                        <div class="camera-label" id="cameraLabel">Camera off</div>
                        <div class="visualizer" id="visualizer"></div>
                    </div>
                </div>
            </div>
        </div>
        <div class="transcript-panel">
            <div class="transcript-shell">
                <div class="transcript-header">Conversation</div>
                <div class="transcript-body" id="transcript">
                    <div class="t-msg system">Start a session to begin talking</div>
                </div>
            </div>
        </div>
    </div>

    <div class="controls">
        <button class="ctrl-btn primary" id="startBtn" onclick="startSession()">
            <svg viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3"/></svg>
            Start Session
        </button>
        <button class="ctrl-btn danger" id="stopBtn" onclick="stopSession()" style="display:none">
            <svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>
            End Session
        </button>
        <button class="ctrl-btn" id="cameraBtn" onclick="toggleCamera()" style="display:none;padding:12px 20px;">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
            Enable Camera
        </button>
        <button class="ctrl-btn" id="muteBtn" onclick="toggleMute()" style="display:none;padding:12px 20px;">
            <svg id="muteIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
                <path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/>
                <line x1="8" y1="23" x2="16" y2="23"/>
            </svg>
            Mute Mic
        </button>
        <input type="file" id="imageUpload" accept="image/*,video/*" style="display:none" onchange="handleFileUpload(event)">
        <button class="ctrl-btn" onclick="document.getElementById('imageUpload').click()" style="padding:12px 20px;" title="Upload image/video">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        </button>
        <div class="text-input-wrap">
            <input type="text" id="textInput" placeholder="Type a message..."
                onkeydown="if(event.key==='Enter')sendText()">
            <button class="ctrl-btn" onclick="sendText()" style="padding:12px 20px;">
                <svg viewBox="0 0 24 24"><path d="M22 2L11 13"/><path d="M22 2L15 22L11 13L2 9L22 2Z"/></svg>
            </button>
        </div>
    </div>

    <canvas id="captureCanvas" style="display:none"></canvas>

    <script>
    const GEMINI_WS_URL = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent';

    let ws = null;
    let webcamStream = null;
    let micAudioCtx = null;
    let playbackCtx = null;
    let micProcessor = null;
    let frameInterval = null;
    let playbackQueue = [];
    let isPlaying = false;
    let vizInterval = null;
    let micMuted = false;

    let currentUserTranscript = '';
    let currentModelTranscript = '';
    let currentUserEl = null;
    let currentModelEl = null;

    function setStatus(text, connected) {
        document.getElementById('statusText').textContent = text;
        document.getElementById('statusPill').classList.toggle('connected', connected);
    }

    function addTranscript(role, html, isHtml) {
        const body = document.getElementById('transcript');
        const div = document.createElement('div');
        div.className = `t-msg ${role}`;
        if (isHtml) div.innerHTML = html;
        else div.textContent = html;
        body.appendChild(div);
        body.scrollTop = body.scrollHeight;
        return div;
    }

    function appendUserTranscript(text) {
        if (!currentUserEl) {
            currentUserEl = addTranscript('user', text);
            currentUserTranscript = text;
        } else {
            currentUserTranscript += text;
            currentUserEl.textContent = currentUserTranscript;
        }
        document.getElementById('transcript').scrollTop = document.getElementById('transcript').scrollHeight;
    }

    function appendModelTranscript(text) {
        if (!currentModelEl) {
            currentModelEl = addTranscript('model', text);
            currentModelTranscript = text;
        } else {
            currentModelTranscript += text;
            currentModelEl.textContent = currentModelTranscript;
        }
        document.getElementById('transcript').scrollTop = document.getElementById('transcript').scrollHeight;
    }

    function finalizeTurn() {
        currentUserEl = null;
        currentModelEl = null;
        currentUserTranscript = '';
        currentModelTranscript = '';
    }

    function setupVisualizer() {
        const viz = document.getElementById('visualizer');
        viz.innerHTML = '';
        for (let i = 0; i < 12; i++) {
            const bar = document.createElement('div');
            bar.className = 'viz-bar';
            bar.style.height = '3px';
            viz.appendChild(bar);
        }
    }
    setupVisualizer();

    function animateVisualizer(active) {
        const viz = document.getElementById('visualizer');
        viz.classList.toggle('active', active);
        if (!active) {
            if (vizInterval) { clearInterval(vizInterval); vizInterval = null; }
            viz.querySelectorAll('.viz-bar').forEach(b => b.style.height = '3px');
        } else if (!vizInterval) {
            vizInterval = setInterval(() => {
                viz.querySelectorAll('.viz-bar').forEach(b => {
                    b.style.height = (3 + Math.random() * 28) + 'px';
                });
            }, 80);
        }
    }

    // --- Start session ---
    async function startSession() {
        document.getElementById('startBtn').style.display = 'none';
        document.getElementById('stopBtn').style.display = 'flex';
        document.getElementById('cameraBtn').style.display = 'flex';
        document.getElementById('muteBtn').style.display = 'flex';
        document.getElementById('cameraLabel').textContent = 'Camera Off';
        setStatus('Connecting to Gemini...', false);

        try {
            const resp = await fetch('/api/live/token');
            const tokenData = await resp.json();
            if (tokenData.error) {
                addTranscript('system', 'Error: ' + tokenData.error);
                stopSession();
                return;
            }

            const wsUrl = `${GEMINI_WS_URL}?key=${tokenData.api_key}`;
            ws = new WebSocket(wsUrl);

            ws.onopen = () => {
                setStatus('Connected', true);
                addTranscript('system', 'Connecting...');

                ws.send(JSON.stringify({
                    setup: {
                        model: 'models/gemini-2.5-flash-native-audio-latest',
                        generation_config: {
                            response_modalities: ['AUDIO'],
                            speech_config: {
                                voice_config: {
                                    prebuilt_voice_config: {
                                        voice_name: 'Puck'
                                    }
                                }
                            }
                        },
                        input_audio_transcription: {},
                        output_audio_transcription: {},
                        system_instruction: {
                            parts: [{
                                text: `You are a helpful AI assistant with live camera access and Amazon shopping capabilities.

Tools available:
- generate_image: Create images with Seedream 5.0 (high quality 2K image generation)
- generate_video: Create/edit videos with Seedance 2.0. Supports:
  * Text-to-video: just provide prompt
  * Image-to-video: add image_urls with role first_frame, last_frame, or reference_image
  * Camera-to-video: set use_camera_frame=true to capture and use the current camera view
  * Video editing: add video_urls as reference_video + edit instructions in prompt
  * Video extension/stitching: add video_urls (up to 3)
  * Audio reference: add audio_urls as reference_audio
  * Options: duration (seconds), ratio (16:9/9:16/1:1/adaptive), generate_audio (true/false)
- run_command: Execute shell commands (ls, python scripts, file operations, etc.)
- product_search: Search Amazon for products by keywords. Returns product cards with titles, prices, images, ratings, and Amazon links.

IMPORTANT: When the user asks to make a video based on what you see or the camera, ALWAYS set use_camera_frame=true in generate_video.
When the user provides or uploads an image URL, pass it in image_urls.

SHOPPING WORKFLOW:
- When the user shows an item on camera and asks to find it or buy it, use product_search with relevant keywords.
- When the user shows a person/pet/outfit on camera and asks for product suggestions, identify what you see and use product_search with appropriate keywords (e.g., "dog toys" for a dog, "running shoes" for a jogger, etc.).
- When the user asks to shop, find products, or buy something, use product_search.
- You can proactively offer to search Amazon when the user shows interesting items, clothing, or accessories and seems interested in shopping.
- Keep search keywords concise and specific for best results (e.g., "wireless noise cancelling headphones" not a long sentence).

Keep responses very short and direct. Do NOT narrate what you see unless explicitly asked. Do NOT describe the scene or your thought process. Just answer or execute.`
                            }]
                        },
                        tools: [{
                            function_declarations: [
                                {
                                    name: 'generate_image',
                                    description: 'Generate an image based on a text description. Use when the user asks to create, draw, generate, or make an image/picture/illustration.',
                                    parameters: {
                                        type: 'OBJECT',
                                        properties: {
                                            prompt: {
                                                type: 'STRING',
                                                description: 'Detailed description of the image to generate'
                                            }
                                        },
                                        required: ['prompt']
                                    }
                                },
                                {
                                    name: 'generate_video',
                                    description: 'Generate a video with Seedance 2.0. Supports: text-to-video, image-to-video (first_frame/last_frame/reference_image), video editing (reference_video + edit prompt), video extension, video stitching (up to 3 clips), multi-reference with audio. IMPORTANT: When the user asks to make a video based on the camera/what you see, set use_camera_frame to true.',
                                    parameters: {
                                        type: 'OBJECT',
                                        properties: {
                                            prompt: { type: 'STRING', description: 'Text description or editing instructions' },
                                            use_camera_frame: { type: 'BOOLEAN', description: 'Set to true to capture the current camera frame as the first frame for image-to-video generation' },
                                            camera_frame_role: { type: 'STRING', description: 'Role for camera frame: first_frame, last_frame, or reference_image (default: first_frame)' },
                                            image_urls: {
                                                type: 'ARRAY',
                                                items: {
                                                    type: 'OBJECT',
                                                    properties: {
                                                        url: { type: 'STRING', description: 'Image URL' },
                                                        role: { type: 'STRING', description: 'first_frame, last_frame, or reference_image' }
                                                    }
                                                },
                                                description: 'Images for reference/first frame/last frame (up to 9)'
                                            },
                                            video_urls: {
                                                type: 'ARRAY',
                                                items: {
                                                    type: 'OBJECT',
                                                    properties: {
                                                        url: { type: 'STRING', description: 'Video URL' },
                                                        role: { type: 'STRING', description: 'reference_video' }
                                                    }
                                                },
                                                description: 'Videos for editing/extension/stitching (up to 3)'
                                            },
                                            audio_urls: {
                                                type: 'ARRAY',
                                                items: {
                                                    type: 'OBJECT',
                                                    properties: {
                                                        url: { type: 'STRING', description: 'Audio URL' },
                                                        role: { type: 'STRING', description: 'reference_audio' }
                                                    }
                                                },
                                                description: 'Audio references for background music/sound (up to 3)'
                                            },
                                            duration: { type: 'INTEGER', description: 'Duration in seconds (default 5)' },
                                            ratio: { type: 'STRING', description: '16:9, 9:16, 1:1, or adaptive (default 16:9)' },
                                            generate_audio: { type: 'BOOLEAN', description: 'Generate synchronized audio (default true)' }
                                        },
                                        required: ['prompt']
                                    }
                                },
                                {
                                    name: 'run_command',
                                    description: 'Execute a shell command on the server. Use for file operations, running scripts, checking system info, etc.',
                                    parameters: {
                                        type: 'OBJECT',
                                        properties: {
                                            command: { type: 'STRING', description: 'The shell command to execute' }
                                        },
                                        required: ['command']
                                    }
                                },
                                {
                                    name: 'product_search',
                                    description: 'Search Amazon for products using keywords. Returns product listings with titles, prices, images, ratings, Prime eligibility, and direct Amazon links. Use when the user wants to find, buy, or compare products.',
                                    parameters: {
                                        type: 'OBJECT',
                                        properties: {
                                            keywords: {
                                                type: 'STRING',
                                                description: 'Search keywords for Amazon products (e.g., "wireless headphones", "dog toys", "running shoes"). Keep concise and specific.'
                                            }
                                        },
                                        required: ['keywords']
                                    }
                                }
                            ]
                        }]
                    }
                }));
            };

            ws.onmessage = async (event) => {
                try {
                    let text;
                    if (event.data instanceof Blob) {
                        text = await event.data.text();
                    } else {
                        text = event.data;
                    }
                    const msg = JSON.parse(text);
                    handleServerMessage(msg);
                } catch (e) {
                    console.error('Parse error:', e);
                }
            };

            ws.onerror = (err) => {
                console.error('WebSocket error', err);
                addTranscript('system', 'WebSocket error');
                setStatus('Error', false);
            };

            ws.onclose = (event) => {
                console.log('WebSocket closed:', event.code, event.reason);
                setStatus('Disconnected', false);
                cleanupStreaming();
                addTranscript('system', 'Session ended' + (event.reason ? ': ' + event.reason : '') + ' (code: ' + event.code + ')');
                document.getElementById('startBtn').style.display = 'flex';
                document.getElementById('stopBtn').style.display = 'none';
                document.getElementById('cameraBtn').style.display = 'none';
                document.getElementById('muteBtn').style.display = 'none';
            };

        } catch (err) {
            console.error(err);
            addTranscript('system', 'Error: ' + err.message);
            stopSession();
        }
    }

    // --- Send typed text ---
    function sendText() {
        const input = document.getElementById('textInput');
        const text = input.value.trim();
        if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;

        addTranscript('user', text);
        ws.send(JSON.stringify({
            clientContent: {
                turns: [{ role: 'user', parts: [{ text: text }] }],
                turnComplete: true
            }
        }));
        input.value = '';
    }

    function toggleMute() {
        const btn = document.getElementById('muteBtn');
        if (!webcamStream) {
            addTranscript('system', 'Enable camera first to use mic');
            return;
        }
        const audioTracks = webcamStream.getAudioTracks();
        if (audioTracks.length === 0) return;

        micMuted = !micMuted;
        audioTracks.forEach(t => t.enabled = !micMuted);

        if (micMuted) {
            btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="1" y1="1" x2="23" y2="23"/><path d="M9 9v3a3 3 0 0 0 5.12 2.12M15 9.34V4a3 3 0 0 0-5.94-.6"/><path d="M17 16.95A7 7 0 0 1 5 12v-2m14 0v2c0 .76-.13 1.49-.35 2.17"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg> Unmute Mic';
            addTranscript('system', 'Mic muted');
        } else {
            btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg> Mute Mic';
            addTranscript('system', 'Mic unmuted');
        }
    }

    async function toggleCamera() {
        const btn = document.getElementById('cameraBtn');
        if (webcamStream) {
            webcamStream.getTracks().forEach(t => t.stop());
            webcamStream = null;
            document.getElementById('webcam').srcObject = null;
            document.getElementById('cameraLabel').textContent = 'Camera Off';
            btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg> Enable Camera';
            cleanupStreaming();
            addTranscript('system', 'Camera disabled — text-only mode');
        } else {
            try {
                webcamStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: 640, height: 480, facingMode: 'user' },
                    audio: true
                });
                document.getElementById('webcam').srcObject = webcamStream;
                document.getElementById('cameraLabel').textContent = 'Live';
                btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg> Disable Camera';
                startStreaming();
                addTranscript('system', 'Camera enabled — voice + vision active');
            } catch (err) {
                addTranscript('system', 'Camera access denied: ' + err.message);
            }
        }
    }

    // --- Handle server messages ---
    function handleServerMessage(msg) {
        console.log('WS msg:', JSON.stringify(msg).substring(0, 300));

        if (msg.setupComplete) {
            addTranscript('system', 'Ready — type a message, or enable camera for voice + vision');
            if (webcamStream) startStreaming();
            return;
        }

        if (msg.serverContent) {
            const sc = msg.serverContent;

            if (sc.inputTranscription && sc.inputTranscription.text) {
                appendUserTranscript(sc.inputTranscription.text);
            }
            if (sc.modelTurn && sc.modelTurn.parts) {
                for (const part of sc.modelTurn.parts) {
                    if (part.inlineData && part.inlineData.mimeType && part.inlineData.mimeType.startsWith('audio/')) {
                        queueAudioPlayback(part.inlineData.data);
                    }
                }
            }
            if (sc.outputTranscription && sc.outputTranscription.text) {
                appendModelTranscript(sc.outputTranscription.text);
            }
            if (sc.turnComplete) {
                finalizeTurn();
            }
        }

        // Tool calls from Gemini
        if (msg.toolCall) {
            handleToolCalls(msg.toolCall);
        }
    }

    // --- Handle tool calls (image/video generation) ---
    async function handleToolCalls(toolCall) {
        const calls = toolCall.functionCalls || [];
        const responses = [];

        for (const call of calls) {
            console.log('Tool call:', call.name, call.args);

            if (call.name === 'generate_image') {
                const prompt = call.args.prompt || '';
                const statusEl = addTranscript('tool',
                    '<div class="tool-badge generating">Generating Image · Seedream 5.0...</div><div>' + escapeHtml(prompt) + '</div>',
                    true);

                try {
                    const resp = await fetch('/api/live/generate-image', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ prompt })
                    });
                    const data = await resp.json();

                    if (data.image_b64) {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Generated Image · Seedream 5.0</div>' +
                            '<img src="data:image/png;base64,' + data.image_b64 + '">';
                        const imgResult = { result: 'Image generated successfully and displayed to the user.' };
                        if (data.public_image_url) {
                            imgResult.public_image_url = data.public_image_url;
                            imgResult.note = 'Use this public_image_url in generate_video image_urls if the user wants to make a video from this image.';
                        }
                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: imgResult
                        });
                    } else {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Image Error</div><div>' + escapeHtml(data.error || 'Unknown error') + '</div>';
                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: { error: data.error || 'Image generation failed' }
                        });
                    }
                } catch (e) {
                    statusEl.innerHTML = '<div class="tool-badge">Image Error</div><div>' + escapeHtml(e.message) + '</div>';
                    responses.push({
                        name: call.name,
                        id: call.id,
                        response: { error: e.message }
                    });
                }

            } else if (call.name === 'generate_video') {
                const prompt = call.args.prompt || '';
                const args = Object.assign({}, call.args);

                // Capture camera frame if requested
                if (args.use_camera_frame && webcamStream) {
                    const canvas = document.getElementById('captureCanvas');
                    const ctx2d = canvas.getContext('2d');
                    const video = document.getElementById('webcam');
                    if (video.videoWidth > 0) {
                        canvas.width = video.videoWidth;
                        canvas.height = video.videoHeight;
                        ctx2d.drawImage(video, 0, 0);
                        args.camera_frame_b64 = canvas.toDataURL('image/jpeg', 0.9).split(',')[1];
                    }
                }

                const mode = args.use_camera_frame ? 'Camera-to-Video' : args.video_urls ? 'Editing' : args.image_urls ? 'Image-to-Video' : 'Text-to-Video';
                const statusEl = addTranscript('tool',
                    '<div class="tool-badge generating">Generating Video · Seedance 2.0 (' + mode + ')...</div><div>' + escapeHtml(prompt) + '</div><div style="color:var(--text-tertiary);font-size:11px;margin-top:6px;">This takes about 60-90 seconds</div>',
                    true);

                try {
                    const resp = await fetch('/api/live/generate-video', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(args)
                    });
                    const data = await resp.json();

                    if (data.video_b64) {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Generated Video · Seedance 2.0</div>' +
                            '<video controls autoplay loop src="data:video/mp4;base64,' + data.video_b64 + '"></video>';
                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: { result: 'Video generated successfully and displayed to the user.' }
                        });
                    } else {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Video Error</div><div>' + escapeHtml(data.error || 'Unknown error') + '</div>';
                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: { error: data.error || 'Video generation failed' }
                        });
                    }
                } catch (e) {
                    statusEl.innerHTML = '<div class="tool-badge">Video Error</div><div>' + escapeHtml(e.message) + '</div>';
                    responses.push({
                        name: call.name,
                        id: call.id,
                        response: { error: e.message }
                    });
                }

            } else if (call.name === 'run_command') {
                const cmd = call.args.command || '';
                const statusEl = addTranscript('tool',
                    '<div class="tool-badge generating">Running Command...</div><div style="font-family:monospace;font-size:12px;">' + escapeHtml(cmd) + '</div>',
                    true);

                try {
                    const resp = await fetch('/api/live/run-command', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ command: cmd })
                    });
                    const data = await resp.json();

                    if (data.error) {
                        statusEl.innerHTML = '<div class="tool-badge">Command Error</div><div style="font-family:monospace;font-size:12px;white-space:pre-wrap;">' + escapeHtml(data.error) + '</div>';
                        responses.push({ name: call.name, id: call.id, response: { error: data.error } });
                    } else {
                        const output = (data.stdout || '') + (data.stderr ? '\nSTDERR: ' + data.stderr : '');
                        statusEl.innerHTML = '<div class="tool-badge">Command · exit ' + data.returncode + '</div><div style="font-family:monospace;font-size:11px;white-space:pre-wrap;max-height:200px;overflow-y:auto;">' + escapeHtml(output || '(no output)') + '</div>';
                        responses.push({ name: call.name, id: call.id, response: { stdout: data.stdout, stderr: data.stderr, returncode: data.returncode } });
                    }
                } catch (e) {
                    statusEl.innerHTML = '<div class="tool-badge">Command Error</div><div>' + escapeHtml(e.message) + '</div>';
                    responses.push({ name: call.name, id: call.id, response: { error: e.message } });
                }

            } else if (call.name === 'product_search') {
                const keywords = call.args.keywords || '';
                const statusEl = addTranscript('tool',
                    '<div class="tool-badge generating">Searching Amazon...</div><div>' + escapeHtml(keywords) + '</div>',
                    true);

                try {
                    const resp = await fetch('/api/live/product-search', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ keywords })
                    });
                    const data = await resp.json();

                    // Extract products from the response
                    const products = extractProducts(data);

                    if (products.length > 0) {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Amazon Products</div>' +
                            '<div style="font-size:11px;color:var(--text-secondary);margin-bottom:4px;">' +
                            products.length + ' result' + (products.length !== 1 ? 's' : '') +
                            ' for "' + escapeHtml(keywords) + '"</div>' +
                            '<div class="product-grid">' +
                            products.map(p => renderProductCard(p)).join('') +
                            '</div>';

                        // Build a concise summary for Gemini
                        const summary = products.slice(0, 5).map((p, i) =>
                            `${i+1}. ${p.title} - ${p.price}${p.rating ? ' (' + p.rating + ')' : ''}${p.prime ? ' [Prime]' : ''}`
                        ).join('\n');

                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: {
                                result: `Found ${products.length} products. Top results:\n${summary}\n\nProduct cards with images, prices, and Amazon links are displayed to the user.`
                            }
                        });
                    } else if (data.error) {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Search Error</div><div>' + escapeHtml(data.error) + '</div>';
                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: { error: data.error }
                        });
                    } else {
                        statusEl.innerHTML =
                            '<div class="tool-badge">Amazon Products</div><div>No products found for "' + escapeHtml(keywords) + '"</div>';
                        responses.push({
                            name: call.name,
                            id: call.id,
                            response: { result: 'No products found for the given keywords.' }
                        });
                    }
                } catch (e) {
                    statusEl.innerHTML = '<div class="tool-badge">Search Error</div><div>' + escapeHtml(e.message) + '</div>';
                    responses.push({
                        name: call.name,
                        id: call.id,
                        response: { error: e.message }
                    });
                }

            } else {
                responses.push({
                    name: call.name,
                    id: call.id,
                    response: { error: 'Unknown tool: ' + call.name }
                });
            }
        }

        // Send tool responses back to Gemini
        if (responses.length > 0 && ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                toolResponse: {
                    functionResponses: responses
                }
            }));
        }

        document.getElementById('transcript').scrollTop = document.getElementById('transcript').scrollHeight;
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.appendChild(document.createTextNode(text));
        return div.innerHTML;
    }

    // --- Amazon product helpers ---
    function extractProducts(data) {
        // The MCP server returns varied structures; try multiple paths
        if (Array.isArray(data)) return data.map(normalizeProduct).filter(Boolean);
        if (data.products && Array.isArray(data.products)) return data.products.map(normalizeProduct).filter(Boolean);
        if (data.results && Array.isArray(data.results)) return data.results.map(normalizeProduct).filter(Boolean);
        if (data.searchResults && Array.isArray(data.searchResults)) return data.searchResults.map(normalizeProduct).filter(Boolean);
        // Walk one level deep to find an array of objects with title/asin
        for (const key of Object.keys(data)) {
            const val = data[key];
            if (Array.isArray(val) && val.length > 0 && typeof val[0] === 'object' && (val[0].title || val[0].productTitle || val[0].name)) {
                return val.map(normalizeProduct).filter(Boolean);
            }
        }
        return [];
    }

    function normalizeProduct(raw) {
        if (!raw || typeof raw !== 'object') return null;
        const title = raw.title || raw.productTitle || raw.name || raw.product_title || '';
        if (!title) return null;

        const asin = raw.asin || raw.ASIN || raw.product_id || '';
        const price = raw.price || raw.currentPrice || raw.current_price || raw.formattedPrice || '';
        const originalPrice = raw.originalPrice || raw.original_price || raw.listPrice || raw.list_price || '';
        const image = raw.image || raw.imageUrl || raw.image_url || raw.thumbnailImage || raw.thumbnail || raw.mainImage || '';
        const rating = raw.rating || raw.averageRating || raw.average_rating || raw.starRating || '';
        const reviewCount = raw.reviewCount || raw.review_count || raw.totalReviews || raw.numRatings || '';
        const url = raw.url || raw.productUrl || raw.product_url || raw.detailPageUrl ||
            (asin ? 'https://www.amazon.com/dp/' + asin : '');
        const prime = raw.isPrime || raw.is_prime || raw.prime || raw.isPrimeEligible || false;
        const deal = raw.deal || raw.hasDeal || raw.dealBadge || raw.has_deal || false;
        const dealText = raw.dealBadge || raw.deal_badge || raw.dealText || '';

        return { title, asin, price, originalPrice, image, rating, reviewCount, url, prime, deal, dealText };
    }

    function renderProductCard(p) {
        const stars = p.rating ? renderStars(parseFloat(p.rating)) : '';
        const reviewText = p.reviewCount ? '(' + p.reviewCount + ')' : '';
        const priceHtml = p.price ?
            '<div class="product-card-price">' + escapeHtml(String(p.price)) +
            (p.originalPrice ? '<span class="original-price">' + escapeHtml(String(p.originalPrice)) + '</span>' : '') +
            '</div>' : '';
        const imgHtml = p.image ?
            '<img class="product-card-img" src="' + escapeHtml(p.image) + '" alt="" loading="lazy" onerror="this.style.display=\'none\'">' :
            '<div class="product-card-img" style="display:flex;align-items:center;justify-content:center;font-size:10px;color:var(--text-tertiary);">No img</div>';
        const primeHtml = p.prime ? '<span class="product-card-prime">Prime</span>' : '';
        const dealHtml = (p.deal || p.dealText) ? '<span class="product-card-deal">' + escapeHtml(p.dealText || 'Deal') + '</span>' : '';

        return '<a class="product-card" href="' + escapeHtml(p.url || '#') + '" target="_blank" rel="noopener">' +
            imgHtml +
            '<div class="product-card-info">' +
                '<div class="product-card-title">' + escapeHtml(p.title) + '</div>' +
                priceHtml +
                '<div class="product-card-meta">' +
                    (stars ? '<span class="product-card-stars">' + stars + '</span>' : '') +
                    (p.rating ? '<span>' + escapeHtml(String(p.rating)) + '</span>' : '') +
                    (reviewText ? '<span>' + escapeHtml(reviewText) + '</span>' : '') +
                    primeHtml + dealHtml +
                '</div>' +
            '</div>' +
            '</a>';
    }

    function renderStars(rating) {
        let s = '';
        for (let i = 1; i <= 5; i++) {
            if (rating >= i) s += '\u2605';
            else if (rating >= i - 0.5) s += '\u2605';
            else s += '\u2606';
        }
        return s;
    }

    // --- Audio playback (24kHz PCM) ---
    function ensurePlaybackCtx() {
        if (!playbackCtx || playbackCtx.state === 'closed') {
            playbackCtx = new AudioContext({ sampleRate: 24000 });
        }
        if (playbackCtx.state === 'suspended') playbackCtx.resume();
        return playbackCtx;
    }

    function queueAudioPlayback(b64Data) {
        const raw = atob(b64Data);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);

        const samples = new Int16Array(bytes.buffer);
        const float32 = new Float32Array(samples.length);
        for (let i = 0; i < samples.length; i++) float32[i] = samples[i] / 32768;

        playbackQueue.push(float32);
        if (!isPlaying) playNextChunk();
    }

    function playNextChunk() {
        if (playbackQueue.length === 0) {
            isPlaying = false;
            animateVisualizer(false);
            return;
        }
        isPlaying = true;
        animateVisualizer(true);

        const ctx = ensurePlaybackCtx();
        const samples = playbackQueue.shift();
        const buffer = ctx.createBuffer(1, samples.length, 24000);
        buffer.getChannelData(0).set(samples);

        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(ctx.destination);
        source.onended = () => playNextChunk();
        source.start();
    }

    // --- Streaming: mic audio + camera frames ---
    function startStreaming() {
        if (!ws) return;
        if (!webcamStream) return;

        const audioTrack = webcamStream ? webcamStream.getAudioTracks()[0] : null;
        if (audioTrack) {
            micAudioCtx = new AudioContext({ sampleRate: 16000 });
            const source = micAudioCtx.createMediaStreamSource(new MediaStream([audioTrack]));
            micProcessor = micAudioCtx.createScriptProcessor(4096, 1, 1);
            micProcessor.onaudioprocess = (e) => {
                if (!ws || ws.readyState !== WebSocket.OPEN) return;
                const float32 = e.inputBuffer.getChannelData(0);
                const int16 = new Int16Array(float32.length);
                for (let i = 0; i < float32.length; i++) {
                    int16[i] = Math.max(-32768, Math.min(32767, Math.round(float32[i] * 32768)));
                }
                const b64 = arrayBufferToBase64(int16.buffer);
                ws.send(JSON.stringify({
                    realtimeInput: {
                        mediaChunks: [{
                            data: b64,
                            mimeType: 'audio/pcm;rate=16000'
                        }]
                    }
                }));
            };
            source.connect(micProcessor);
            micProcessor.connect(micAudioCtx.destination);
        }

        const canvas = document.getElementById('captureCanvas');
        const ctx = canvas.getContext('2d');
        const video = document.getElementById('webcam');

        frameInterval = setInterval(() => {
            if (!ws || ws.readyState !== WebSocket.OPEN) return;
            if (video.videoWidth === 0) return;

            canvas.width = 640;
            canvas.height = 480;
            ctx.drawImage(video, 0, 0, 640, 480);

            canvas.toBlob((blob) => {
                if (!blob) return;
                const reader = new FileReader();
                reader.onloadend = () => {
                    const b64 = reader.result.split(',')[1];
                    ws.send(JSON.stringify({
                        realtimeInput: {
                            mediaChunks: [{
                                data: b64,
                                mimeType: 'image/jpeg'
                            }]
                        }
                    }));
                };
                reader.readAsDataURL(blob);
            }, 'image/jpeg', 0.7);
        }, 1000);
    }

    function arrayBufferToBase64(buffer) {
        const bytes = new Uint8Array(buffer);
        let binary = '';
        for (let i = 0; i < bytes.byteLength; i++) binary += String.fromCharCode(bytes[i]);
        return btoa(binary);
    }

    let lastUploadedUrl = null;

    async function handleFileUpload(event) {
        const file = event.target.files[0];
        if (!file) return;

        const isImage = file.type.startsWith('image/');
        addTranscript('system', 'Uploading ' + file.name + '...');

        try {
            // Upload to server
            const formData = new FormData();
            formData.append('file', file);
            const resp = await fetch('/api/live/upload', { method: 'POST', body: formData });
            const data = await resp.json();

            if (data.error) {
                addTranscript('system', 'Upload error: ' + data.error);
                return;
            }

            // For images, also upload to public host for Seedance
            let publicUrl = data.url;
            if (isImage) {
                try {
                    const pubResp = await fetch('/api/live/upload-public', {
                        method: 'POST',
                        body: formData
                    });
                    const pubData = await pubResp.json();
                    if (pubData.url) publicUrl = pubData.url;
                } catch (e) {
                    console.log('Public upload failed, using local URL');
                }
            }

            lastUploadedUrl = publicUrl;

            // Show in transcript
            if (isImage) {
                addTranscript('user', '<div>Uploaded: ' + escapeHtml(file.name) + '</div><img src="' + data.url + '" style="max-width:200px;border-radius:8px;margin-top:4px;">', true);
            } else {
                addTranscript('user', '<div>Uploaded: ' + escapeHtml(file.name) + '</div><video controls src="' + data.url + '" style="max-width:200px;border-radius:8px;margin-top:4px;"></video>', true);
            }

            // Tell Gemini about the upload via text
            if (ws && ws.readyState === WebSocket.OPEN) {
                const type = isImage ? 'image' : 'video';
                ws.send(JSON.stringify({
                    clientContent: {
                        turns: [{ role: 'user', parts: [{ text: `I uploaded a ${type}: ${file.name}. The URL is: ${publicUrl}` }] }],
                        turnComplete: true
                    }
                }));
            }
        } catch (e) {
            addTranscript('system', 'Upload failed: ' + e.message);
        }
        event.target.value = '';
    }

    function stopSession() {
        cleanupStreaming();
        if (ws) { ws.close(); ws = null; }
        if (webcamStream) {
            webcamStream.getTracks().forEach(t => t.stop());
            webcamStream = null;
        }
        document.getElementById('webcam').srcObject = null;
        document.getElementById('cameraLabel').textContent = 'Camera off';
        document.getElementById('startBtn').style.display = 'flex';
        document.getElementById('stopBtn').style.display = 'none';
        document.getElementById('cameraBtn').style.display = 'none';
        document.getElementById('muteBtn').style.display = 'none';
        micMuted = false;
        setStatus('Disconnected', false);
        animateVisualizer(false);
    }

    function cleanupStreaming() {
        if (frameInterval) { clearInterval(frameInterval); frameInterval = null; }
        if (micProcessor) { micProcessor.disconnect(); micProcessor = null; }
        if (micAudioCtx) { micAudioCtx.close().catch(() => {}); micAudioCtx = null; }
        playbackQueue = [];
        isPlaying = false;
    }
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(LIVE_HTML)


@app.route("/api/live/token")
def live_token():
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        return jsonify({"error": "GOOGLE_API_KEY not set in .env"}), 500
    return jsonify({"api_key": api_key})


@app.route("/api/live/generate-image", methods=["POST"])
def live_generate_image():
    data = request.json
    prompt = data.get("prompt", "")
    if not prompt:
        return jsonify({"error": "No prompt"}), 400

    try:
        from byteplussdkarkruntime import Ark

        ark_key = os.environ.get("ARK_API_KEY")
        if not ark_key:
            return jsonify({"error": "ARK_API_KEY required for Seedream image generation"}), 500

        client = Ark(
            base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
            api_key=ark_key,
        )

        response = client.images.generate(
            model="seedream-5-0-260128",
            prompt=prompt,
            size="2K",
            response_format="b64_json",
            watermark=False,
        )
        img_b64 = response.data[0].b64_json
        img_bytes = base64.b64decode(img_b64)

        img_id = str(uuid.uuid4())[:8]
        img_path = OUTPUT_DIR / f"live_img_{img_id}.png"
        img_path.write_bytes(img_bytes)

        try:
            public_url = _upload_temp_image(img_bytes, f"live_img_{img_id}.png")
        except Exception:
            public_url = None

        return jsonify({"image_b64": img_b64, "saved_to": str(img_path), "public_image_url": public_url})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _upload_temp_image(image_bytes, filename="frame.jpg"):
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


def _build_seedance_content_from_request(data):
    """Build Seedance content array from API request data."""
    content = []
    prompt = data.get("prompt", "")
    if prompt:
        content.append({"type": "text", "text": prompt})
    for img in data.get("image_urls", []):
        item = {"type": "image_url", "image_url": {"url": img["url"]}}
        if img.get("role"):
            item["role"] = img["role"]
        content.append(item)
    for vid in data.get("video_urls", []):
        item = {"type": "video_url", "video_url": {"url": vid["url"]}}
        if vid.get("role"):
            item["role"] = vid["role"]
        content.append(item)
    for aud in data.get("audio_urls", []):
        item = {"type": "audio_url", "audio_url": {"url": aud["url"]}}
        if aud.get("role"):
            item["role"] = aud["role"]
        content.append(item)
    return content


@app.route("/api/live/upload", methods=["POST"])
def live_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["file"]
    ext = os.path.splitext(f.filename)[1] or ".jpg"
    fname = f"upload_{uuid.uuid4().hex[:8]}{ext}"
    fpath = OUTPUT_DIR / fname
    f.save(str(fpath))
    url = f"{request.host_url}uploads/{fname}"
    return jsonify({"url": url, "filename": fname, "saved_to": str(fpath)})


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    from flask import send_from_directory
    return send_from_directory(str(OUTPUT_DIR), filename)


@app.route("/api/live/upload-public", methods=["POST"])
def live_upload_public():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["file"]
    try:
        url = _upload_temp_image(f.read(), f.filename or "upload.jpg")
        return jsonify({"url": url})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/live/run-command", methods=["POST"])
def live_run_command():
    data = request.json
    cmd = data.get("command", "")
    if not cmd:
        return jsonify({"error": "No command"}), 400
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=str(Path.cwd())
        )
        return jsonify({
            "stdout": result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout,
            "stderr": result.stderr[-2000:] if len(result.stderr) > 2000 else result.stderr,
            "returncode": result.returncode,
        })
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Command timed out (30s limit)"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/live/product-search", methods=["POST"])
def live_product_search():
    """Search Amazon products via the MCP server."""
    data = request.json
    keywords = data.get("keywords", "")
    if not keywords:
        return jsonify({"error": "No keywords provided"}), 400

    try:
        result = call_mcp_product_search(keywords)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/live/generate-video", methods=["POST"])
def live_generate_video():
    data = request.json
    prompt = data.get("prompt", "")
    if not prompt:
        return jsonify({"error": "No prompt"}), 400

    try:
        from byteplussdkarkruntime import Ark
        import requests as req

        ark_key = os.environ.get("ARK_API_KEY")
        if not ark_key:
            return jsonify({"error": "ARK_API_KEY required for Seedance video generation"}), 500

        client = Ark(
            base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
            api_key=ark_key,
        )

        # Handle camera frame: upload to public host for Seedance API
        camera_b64 = data.pop("camera_frame_b64", None)
        if camera_b64:
            frame_role = data.pop("camera_frame_role", "first_frame") or "first_frame"
            frame_bytes = base64.b64decode(camera_b64)
            frame_name = f"camera_{uuid.uuid4().hex[:8]}.jpg"
            frame_path = OUTPUT_DIR / frame_name
            frame_path.write_bytes(frame_bytes)
            frame_url = _upload_temp_image(frame_bytes, frame_name)
            if "image_urls" not in data:
                data["image_urls"] = []
            data["image_urls"].insert(0, {"url": frame_url, "role": frame_role})
        data.pop("use_camera_frame", None)

        content = _build_seedance_content_from_request(data)
        duration = data.get("duration", 5)
        ratio = data.get("ratio", "16:9")
        generate_audio = data.get("generate_audio", True)

        create_result = client.content_generation.tasks.create(
            model="e",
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
                err_msg = str(get_result.error) if get_result.error else "Unknown error"
                return jsonify({"error": f"Seedance failed: {err_msg}"}), 500
        else:
            return jsonify({"error": "Seedance generation timed out"}), 500

        video_url = get_result.content.video_url
        video_bytes = req.get(video_url, timeout=120).content

        vid_id = str(uuid.uuid4())[:8]
        vid_path = OUTPUT_DIR / f"live_vid_{vid_id}.mp4"
        vid_path.write_bytes(video_bytes)

        return jsonify({"video_b64": base64.b64encode(video_bytes).decode(), "saved_to": str(vid_path)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Live Camera AI (Gemini Live API)")
    print("  Open http://localhost:5003 in your browser")
    print("=" * 60 + "\n")

    app.run(host="0.0.0.0", port=5003, debug=True)
