"""
Multimodal AI Web App
=====================
Flask web application to interactively try multimodal AI capabilities:
  - Text-to-Speech (TTS)
  - Speech-to-Text (STT)
  - Image Generation
  - Image Understanding (Vision)
  - Video Generation
  - Multimodal Chat

Run:
  python app.py
  # Then open https://localhost:5001 in your browser
"""

import base64
import io
import os
import ssl
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, jsonify, render_template_string, request, send_file

app = Flask(__name__)

@app.before_request
def reload_env():
    load_dotenv(override=True)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multimodal AI Playground</title>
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
            --amber: #fbbf24;
            --spring: cubic-bezier(0.32, 0.72, 0, 1);
            --radius-lg: 1rem;
            --radius-xl: 1.5rem;
            --radius-2xl: 2rem;
        }

        body {
            font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
            background: var(--surface-0);
            color: var(--text-primary);
            min-height: 100dvh;
            -webkit-font-smoothing: antialiased;
        }

        body::before {
            content: '';
            position: fixed;
            inset: 0;
            background:
                radial-gradient(ellipse 700px 700px at 10% 10%, rgba(124,106,239,0.07), transparent 70%),
                radial-gradient(ellipse 500px 500px at 90% 80%, rgba(52,211,153,0.04), transparent 70%);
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

        /* ---- HEADER ---- */
        .header {
            position: sticky;
            top: 0;
            z-index: 20;
            padding: 20px 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            backdrop-filter: blur(40px) saturate(1.4);
            -webkit-backdrop-filter: blur(40px) saturate(1.4);
            border-bottom: 1px solid var(--glass-border);
            background: rgba(5,5,5,0.7);
        }
        .header-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .header-orb {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--accent), var(--emerald));
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 0 24px var(--accent-glow);
        }
        .header-orb svg { width: 18px; height: 18px; stroke: white; stroke-width: 1.5; fill: none; }
        .header h1 {
            font-size: 18px;
            font-weight: 700;
            letter-spacing: -0.03em;
        }
        .header p { color: var(--text-tertiary); font-size: 12px; font-weight: 400; }

        /* API key status pills */
        .api-key-status {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .key-pill {
            padding: 4px 12px;
            border-radius: 100px;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.05em;
        }
        .key-ok { background: var(--emerald-soft); color: var(--emerald); }
        .key-missing { background: rgba(251,113,133,0.1); color: var(--rose); opacity: 0.5; }

        /* ---- TABS — floating glass pills ---- */
        .tabs-wrapper {
            position: sticky;
            top: 77px;
            z-index: 15;
            padding: 12px 32px;
            background: rgba(5,5,5,0.5);
            backdrop-filter: blur(30px);
            -webkit-backdrop-filter: blur(30px);
        }
        .tabs {
            display: flex;
            gap: 4px;
            overflow-x: auto;
            scrollbar-width: none;
            -ms-overflow-style: none;
            background: var(--glass);
            border: 1px solid var(--glass-border);
            border-radius: 100px;
            padding: 4px;
        }
        .tabs::-webkit-scrollbar { display: none; }
        .tab {
            padding: 8px 18px;
            cursor: pointer;
            color: var(--text-tertiary);
            font-size: 13px;
            font-weight: 500;
            white-space: nowrap;
            border-radius: 100px;
            transition: all 0.5s var(--spring);
            letter-spacing: -0.01em;
        }
        .tab:hover { color: var(--text-secondary); }
        .tab.active {
            color: var(--text-primary);
            background: var(--glass-highlight);
            box-shadow: 0 0 0 1px var(--glass-border), inset 0 1px 0 rgba(255,255,255,0.06);
        }

        /* ---- CONTENT ---- */
        .content {
            max-width: 720px;
            margin: 0 auto;
            padding: 40px 32px 80px;
            position: relative;
            z-index: 1;
        }
        .panel { display: none; animation: panelIn 0.6s var(--spring) both; }
        .panel.active { display: block; }
        @keyframes panelIn {
            from { opacity: 0; transform: translateY(16px); filter: blur(4px); }
            to { opacity: 1; transform: translateY(0); filter: blur(0); }
        }

        /* Double-bezel cards */
        .card-shell {
            padding: 2px;
            background: var(--glass);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-2xl);
            margin-bottom: 24px;
        }
        .card {
            background: var(--surface-1);
            border-radius: calc(var(--radius-2xl) - 2px);
            padding: 32px;
            box-shadow: inset 0 1px 1px rgba(255,255,255,0.03);
        }
        .card h2 {
            font-size: 17px;
            font-weight: 600;
            letter-spacing: -0.02em;
            margin-bottom: 4px;
        }
        .card .desc {
            color: var(--text-tertiary);
            font-size: 12px;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
        }

        label {
            display: block;
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.15em;
            color: var(--text-tertiary);
            margin-bottom: 6px;
            margin-top: 18px;
        }
        label:first-of-type { margin-top: 0; }

        input[type="text"], textarea, select {
            width: 100%;
            padding: 11px 14px;
            background: var(--surface-0);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-lg);
            color: var(--text-primary);
            font-size: 13px;
            font-family: inherit;
            outline: none;
            transition: border-color 0.4s var(--spring);
            appearance: none;
        }
        input[type="text"]:focus, textarea:focus, select:focus { border-color: var(--accent); }
        textarea { min-height: 80px; resize: vertical; line-height: 1.6; }

        input[type="file"] {
            padding: 10px 14px;
            background: var(--surface-0);
            border: 1px dashed rgba(255,255,255,0.1);
            border-radius: var(--radius-lg);
            color: var(--text-tertiary);
            width: 100%;
            cursor: pointer;
            font-family: inherit;
            font-size: 12px;
            transition: border-color 0.4s var(--spring);
        }
        input[type="file"]:hover { border-color: rgba(255,255,255,0.2); }

        /* Button — pill with trailing arrow */
        .btn {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 10px 12px 10px 20px;
            background: var(--accent);
            color: white;
            border: none;
            border-radius: 100px;
            font-size: 13px;
            font-weight: 600;
            font-family: inherit;
            cursor: pointer;
            margin-top: 20px;
            transition: all 0.5s var(--spring);
            box-shadow: 0 4px 20px var(--accent-glow);
            letter-spacing: -0.01em;
        }
        .btn::after {
            content: '';
            display: flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            background: rgba(255,255,255,0.15);
            border-radius: 50%;
            background-image: url("data:image/svg+xml,%3Csvg width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M5 12h14m-7-7l7 7-7 7'/%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: center;
            transition: transform 0.5s var(--spring);
        }
        .btn:hover { transform: scale(1.03); box-shadow: 0 6px 28px var(--accent-glow); }
        .btn:hover::after { transform: translateX(2px); }
        .btn:active { transform: scale(0.98); }
        .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; box-shadow: none; }

        /* Result area */
        .result {
            margin-top: 24px;
            display: none;
            animation: panelIn 0.5s var(--spring) both;
        }
        .result.show { display: block; }
        .result-inner {
            padding: 2px;
            background: var(--glass);
            border: 1px solid var(--glass-border);
            border-radius: var(--radius-xl);
        }
        .result-core {
            padding: 20px;
            background: var(--surface-2);
            border-radius: calc(var(--radius-xl) - 2px);
            box-shadow: inset 0 1px 1px rgba(255,255,255,0.03);
        }
        .result pre {
            white-space: pre-wrap;
            word-break: break-word;
            font-size: 13px;
            color: var(--text-secondary);
            line-height: 1.7;
            font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
        }
        .result img {
            max-width: 100%;
            border-radius: calc(var(--radius-xl) - 8px);
            margin-top: 10px;
        }
        .result audio { width: 100%; margin-top: 10px; }
        .result video { max-width: 100%; border-radius: calc(var(--radius-xl) - 8px); margin-top: 10px; }

        /* Spinner */
        .spinner {
            display: inline-block;
            width: 14px;
            height: 14px;
            border: 2px solid rgba(124,106,239,0.2);
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* Provider badges */
        .provider-badge {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 100px;
            font-size: 9px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .badge-openai { background: rgba(16,163,127,0.1); color: #10a37f; }
        .badge-google { background: rgba(66,133,244,0.1); color: #4285f4; }
        .badge-replicate { background: rgba(255,136,68,0.1); color: #ff8844; }
        .badge-anthropic { background: rgba(212,165,116,0.1); color: #d4a574; }

        @media (max-width: 768px) {
            .header { padding: 16px; flex-direction: column; gap: 12px; align-items: flex-start; }
            .tabs-wrapper { padding: 10px 16px; top: auto; position: static; }
            .content { padding: 24px 16px 60px; }
            .card { padding: 24px 18px; }
            .api-key-status { gap: 4px; }
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="header-left">
            <div class="header-orb">
                <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/></svg>
            </div>
            <div>
                <h1>Multimodal Playground</h1>
                <p>Speech, Image, Video, and Multimodal AI</p>
            </div>
        </div>
        <div class="api-key-status" id="keyStatus"></div>
    </div>

    <div class="tabs-wrapper">
        <div class="tabs">
            <div class="tab active" onclick="switchTab('tts', this)">Text-to-Speech</div>
            <div class="tab" onclick="switchTab('stt', this)">Speech-to-Text</div>
            <div class="tab" onclick="switchTab('imggen', this)">Image Generation</div>
            <div class="tab" onclick="switchTab('vision', this)">Vision</div>
            <div class="tab" onclick="switchTab('videogen', this)">Video</div>
            <div class="tab" onclick="switchTab('chat', this)">Multimodal Chat</div>
            <div class="tab" onclick="switchTab('productsearch', this)">Product Search</div>
        </div>
    </div>

    <div class="content">
        <!-- TEXT-TO-SPEECH -->
        <div class="panel active" id="panel-tts">
            <div class="card-shell"><div class="card">
                <h2>Text-to-Speech</h2>
                <p class="desc">Convert text into spoken audio <span class="provider-badge badge-openai">OpenAI</span> <span class="provider-badge badge-google">Google</span></p>

                <label>Provider</label>
                <select id="tts-provider">
                    <option value="openai">OpenAI TTS (tts-1-hd)</option>
                    <option value="google">Google Gemini TTS</option>
                </select>

                <label>Voice</label>
                <select id="tts-voice">
                    <option value="alloy">Alloy</option>
                    <option value="ash">Ash</option>
                    <option value="coral">Coral</option>
                    <option value="echo">Echo</option>
                    <option value="fable">Fable</option>
                    <option value="nova" selected>Nova</option>
                    <option value="onyx">Onyx</option>
                    <option value="sage">Sage</option>
                    <option value="shimmer">Shimmer</option>
                </select>

                <label>Text</label>
                <textarea id="tts-text" placeholder="Enter text to convert to speech...">Hello! This is a text-to-speech demo. I can read anything you type here.</textarea>

                <button class="btn" onclick="runTTS()">Generate Speech</button>

                <div class="result" id="tts-result"></div>
            </div></div>
        </div>

        <!-- SPEECH-TO-TEXT -->
        <div class="panel" id="panel-stt">
            <div class="card-shell"><div class="card">
                <h2>Speech-to-Text</h2>
                <p class="desc">Transcribe audio into text <span class="provider-badge badge-openai">Whisper</span> <span class="provider-badge badge-google">Google</span></p>

                <label>Provider</label>
                <select id="stt-provider">
                    <option value="openai">OpenAI Whisper</option>
                    <option value="openai-gpt4o">GPT-4o Audio (tone + emotion)</option>
                    <option value="google">Google Gemini</option>
                </select>

                <label>Audio file</label>
                <input type="file" id="stt-file" accept="audio/*">

                <label>Or generate a test sample</label>
                <button class="btn" onclick="generateTestAudio()" style="margin-top: 4px">Generate Test Audio</button>
                <button class="btn" onclick="runSTT()" style="margin-left: 8px">Transcribe</button>

                <div class="result" id="stt-result"></div>
            </div></div>
        </div>

        <!-- IMAGE GENERATION -->
        <div class="panel" id="panel-imggen">
            <div class="card-shell"><div class="card">
                <h2>Image Generation</h2>
                <p class="desc">Generate images from text <span class="provider-badge badge-openai">DALL-E 3</span> <span class="provider-badge badge-openai">GPT Image</span> <span class="provider-badge badge-google">Imagen</span> <span class="provider-badge badge-replicate">Seedream 5.0</span></p>

                <label>Model</label>
                <select id="imggen-provider">
                    <option value="dalle3">OpenAI DALL-E 3</option>
                    <option value="gpt-image">OpenAI GPT Image 1</option>
                    <option value="google">Google Imagen 3</option>
                    <option value="replicate">Replicate Flux 1.1 Pro</option>
                    <option value="seedream">Seedream 5.0 (BytePlus Ark)</option>
                </select>

                <label>Prompt</label>
                <textarea id="imggen-prompt" placeholder="Describe the image you want...">A cozy coffee shop on a rainy day, watercolor style, warm lighting, high detail</textarea>

                <label>Size</label>
                <select id="imggen-size">
                    <option value="1024x1024" selected>1024 x 1024 (Square)</option>
                    <option value="1024x1792">1024 x 1792 (Portrait)</option>
                    <option value="1792x1024">1792 x 1024 (Landscape)</option>
                </select>

                <button class="btn" onclick="runImageGen()">Generate Image</button>

                <div class="result" id="imggen-result"></div>
            </div></div>
        </div>

        <!-- IMAGE UNDERSTANDING -->
        <div class="panel" id="panel-vision">
            <div class="card-shell"><div class="card">
                <h2>Vision</h2>
                <p class="desc">Analyze images with AI <span class="provider-badge badge-openai">GPT-4o</span> <span class="provider-badge badge-anthropic">Claude</span> <span class="provider-badge badge-google">Gemini</span></p>

                <label>Provider</label>
                <select id="vision-provider">
                    <option value="openai">OpenAI GPT-4o</option>
                    <option value="anthropic">Anthropic Claude (Bedrock)</option>
                    <option value="google">Google Gemini</option>
                </select>

                <label>Image</label>
                <input type="file" id="vision-file" accept="image/*">

                <label>Question</label>
                <textarea id="vision-prompt" placeholder="Ask about the image...">Describe this image in detail. What do you see?</textarea>

                <button class="btn" onclick="runVision()">Analyze Image</button>

                <div class="result" id="vision-result"></div>
            </div></div>
        </div>

        <!-- VIDEO GENERATION -->
        <div class="panel" id="panel-videogen">
            <div class="card-shell"><div class="card">
                <h2>Video Generation</h2>
                <p class="desc">Generate videos from text <span class="provider-badge badge-openai">Seedance 2.0</span></p>

                <label>Provider</label>
                <select id="videogen-provider">
                    <option value="seedance">Seedance 2.0 (BytePlus Ark)</option>
                </select>

                <label>Prompt</label>
                <textarea id="videogen-prompt" placeholder="Describe the video you want...">A cat playing with a ball of yarn in slow motion, cinematic lighting</textarea>

                <button class="btn" onclick="runVideoGen()">Generate Video</button>
                <p style="color: var(--text-tertiary); font-size: 11px; margin-top: 10px;">Video generation typically takes 1-5 minutes</p>

                <div class="result" id="videogen-result"></div>
            </div></div>
        </div>

        <!-- MULTIMODAL CHAT -->
        <div class="panel" id="panel-chat">
            <div class="card-shell"><div class="card">
                <h2>Multimodal Chat</h2>
                <p class="desc">Send text + image + audio <span class="provider-badge badge-openai">GPT-4o</span> <span class="provider-badge badge-google">Gemini</span></p>

                <label>Provider</label>
                <select id="chat-provider">
                    <option value="openai">OpenAI GPT-4o</option>
                    <option value="google">Google Gemini 2.5 Flash</option>
                </select>

                <label>Message</label>
                <textarea id="chat-text" placeholder="Your message...">What's in this image? Describe it and also say it as if you're a poet.</textarea>

                <label>Attach image</label>
                <input type="file" id="chat-image" accept="image/*">

                <label>Attach audio</label>
                <input type="file" id="chat-audio" accept="audio/*">

                <label>Response modality</label>
                <select id="chat-modality">
                    <option value="text">Text only</option>
                    <option value="text+audio">Text + Audio (OpenAI)</option>
                </select>

                <button class="btn" onclick="runChat()">Send</button>

                <div class="result" id="chat-result"></div>
            </div></div>
        </div>

        <!-- PRODUCT SEARCH -->
        <div class="panel" id="panel-productsearch">
            <div class="card-shell"><div class="card">
                <h2>Product Search</h2>
                <p class="desc">Search Amazon products and use images for video generation <span class="provider-badge badge-replicate">Amazon</span></p>

                <label>Search Keywords</label>
                <input type="text" id="ps-keywords" placeholder="e.g. wireless headphones, yoga mat, coffee maker...">

                <button class="btn" onclick="runProductSearch()">Search Products</button>

                <div class="result" id="ps-result"></div>

                <div id="ps-selected" style="display:none; margin-top: 24px;">
                    <div class="card-shell"><div class="card" style="padding: 20px;">
                        <h2 style="font-size: 14px; margin-bottom: 12px;">Selected Product</h2>
                        <div style="display: flex; gap: 16px; align-items: center; flex-wrap: wrap;">
                            <img id="ps-selected-img" src="" style="width: 80px; height: 80px; object-fit: contain; border-radius: 8px; background: white;">
                            <div style="flex: 1; min-width: 200px;">
                                <p id="ps-selected-title" style="font-size: 13px; color: var(--text-primary);"></p>
                                <p id="ps-selected-price" style="font-size: 12px; color: var(--emerald); margin-top: 4px;"></p>
                            </div>
                        </div>
                        <label>Video Prompt (edit as needed)</label>
                        <textarea id="ps-video-prompt" placeholder="Describe the video you want..." style="min-height: 60px;"></textarea>
                        <button class="btn" onclick="generateVideoFromProduct()">Generate Video with This Product</button>
                        <div class="result" id="ps-video-result"></div>
                    </div></div>
                </div>
            </div></div>
        </div>
    </div>

    <script>
        function switchTab(name, tabEl) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
            tabEl.classList.add('active');
            document.getElementById('panel-' + name).classList.add('active');
        }

        function showLoading(resultId) {
            const el = document.getElementById(resultId);
            el.innerHTML = '<div class="result-inner"><div class="result-core"><div class="spinner"></div> <span style="color:var(--text-tertiary); margin-left:10px; font-size:13px;">Processing...</span></div></div>';
            el.classList.add('show');
        }

        function showResult(resultId, html) {
            const el = document.getElementById(resultId);
            el.innerHTML = '<div class="result-inner"><div class="result-core">' + html + '</div></div>';
            el.classList.add('show');
        }

        function showError(resultId, msg) {
            showResult(resultId, '<pre style="color:var(--rose)">' + escapeHtml(msg) + '</pre>');
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.appendChild(document.createTextNode(text));
            return div.innerHTML;
        }

        // Check API keys on load
        fetch('/api/status').then(r => r.json()).then(data => {
            let html = '';
            const shortNames = {
                'OPENAI_API_KEY': 'OpenAI',
                'GOOGLE_API_KEY': 'Google',
                'ANTHROPIC_API_KEY': 'Claude',
                'REPLICATE_API_TOKEN': 'Replicate',
                'ARK_API_KEY': 'Ark'
            };
            for (const [key, ok] of Object.entries(data.keys)) {
                const cls = ok ? 'key-ok' : 'key-missing';
                const name = shortNames[key] || key;
                html += `<span class="key-pill ${cls}">${name}</span>`;
            }
            document.getElementById('keyStatus').innerHTML = html;
        });

        // --- TTS ---
        async function runTTS() {
            const provider = document.getElementById('tts-provider').value;
            const voice = document.getElementById('tts-voice').value;
            const text = document.getElementById('tts-text').value;
            if (!text.trim()) return;

            showLoading('tts-result');
            try {
                const resp = await fetch('/api/tts', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ provider, voice, text })
                });
                const data = await resp.json();
                if (data.error) { showError('tts-result', data.error); return; }
                showResult('tts-result',
                    `<audio controls src="data:audio/${data.format};base64,${data.audio}"></audio>
                     <p style="color:#888; font-size:12px; margin-top:8px">Format: ${data.format} | Provider: ${data.provider}</p>`
                );
            } catch (e) { showError('tts-result', e.message); }
        }

        // --- STT ---
        async function generateTestAudio() {
            showLoading('stt-result');
            try {
                const resp = await fetch('/api/generate-test-audio', { method: 'POST' });
                const data = await resp.json();
                if (data.error) { showError('stt-result', data.error); return; }
                showResult('stt-result',
                    `<p>Test audio generated!</p>
                     <audio controls src="data:audio/mp3;base64,${data.audio}"></audio>
                     <p style="color:#888; font-size:12px; margin-top:8px">Now click "Transcribe" — or upload your own file.</p>`
                );
                window._testAudioB64 = data.audio;
            } catch (e) { showError('stt-result', e.message); }
        }

        async function runSTT() {
            const provider = document.getElementById('stt-provider').value;
            const fileInput = document.getElementById('stt-file');
            const formData = new FormData();
            formData.append('provider', provider);

            if (fileInput.files.length > 0) {
                formData.append('audio', fileInput.files[0]);
            } else if (window._testAudioB64) {
                formData.append('audio_b64', window._testAudioB64);
            } else {
                showError('stt-result', 'Please upload an audio file or generate a test sample first.');
                return;
            }

            showLoading('stt-result');
            try {
                const resp = await fetch('/api/stt', { method: 'POST', body: formData });
                const data = await resp.json();
                if (data.error) { showError('stt-result', data.error); return; }
                showResult('stt-result', `<pre>${escapeHtml(data.text)}</pre>`);
            } catch (e) { showError('stt-result', e.message); }
        }

        // --- Image Generation ---
        async function runImageGen() {
            const provider = document.getElementById('imggen-provider').value;
            const prompt = document.getElementById('imggen-prompt').value;
            const size = document.getElementById('imggen-size').value;
            if (!prompt.trim()) return;

            showLoading('imggen-result');
            try {
                const resp = await fetch('/api/image-generate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ provider, prompt, size })
                });
                const data = await resp.json();
                if (data.error) { showError('imggen-result', data.error); return; }
                let html = `<img src="data:image/png;base64,${data.image}" alt="Generated image">`;
                if (data.revised_prompt) {
                    html += `<p style="color:#888; font-size:12px; margin-top:8px"><b>Revised prompt:</b> ${escapeHtml(data.revised_prompt)}</p>`;
                }
                showResult('imggen-result', html);
            } catch (e) { showError('imggen-result', e.message); }
        }

        // --- Vision ---
        async function runVision() {
            const provider = document.getElementById('vision-provider').value;
            const prompt = document.getElementById('vision-prompt').value;
            const fileInput = document.getElementById('vision-file');

            if (fileInput.files.length === 0) {
                showError('vision-result', 'Please upload an image first.');
                return;
            }

            const formData = new FormData();
            formData.append('provider', provider);
            formData.append('prompt', prompt);
            formData.append('image', fileInput.files[0]);

            showLoading('vision-result');
            try {
                const resp = await fetch('/api/vision', { method: 'POST', body: formData });
                const data = await resp.json();
                if (data.error) { showError('vision-result', data.error); return; }
                showResult('vision-result', `<pre>${escapeHtml(data.text)}</pre>`);
            } catch (e) { showError('vision-result', e.message); }
        }

        // --- Video Generation ---
        async function runVideoGen() {
            const provider = document.getElementById('videogen-provider').value;
            const prompt = document.getElementById('videogen-prompt').value;
            if (!prompt.trim()) return;

            showLoading('videogen-result');
            try {
                const resp = await fetch('/api/video-generate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ provider, prompt })
                });
                const data = await resp.json();
                if (data.error) { showError('videogen-result', data.error); return; }
                if (data.video) {
                    showResult('videogen-result',
                        `<video controls autoplay loop src="data:video/mp4;base64,${data.video}"></video>`
                    );
                } else if (data.url) {
                    showResult('videogen-result',
                        `<video controls autoplay loop src="${data.url}"></video>
                         <p style="color:#888; font-size:12px; margin-top:8px"><a href="${data.url}" target="_blank" style="color:#667eea">Download video</a></p>`
                    );
                }
            } catch (e) { showError('videogen-result', e.message); }
        }

        // --- Product Search ---
        async function runProductSearch() {
            const keywords = document.getElementById('ps-keywords').value;
            if (!keywords.trim()) return;

            showLoading('ps-result');
            document.getElementById('ps-selected').style.display = 'none';
            try {
                const resp = await fetch('/api/product-search', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ keywords })
                });
                const data = await resp.json();
                if (data.error) { showError('ps-result', data.error); return; }
                if (!data.products || data.products.length === 0) {
                    showResult('ps-result', '<pre>No products found. Try different keywords.</pre>');
                    return;
                }

                let html = '<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap:14px;">';
                data.products.forEach((p, i) => {
                    const rating = p.rating ? '&#9733; ' + p.rating : '';
                    html += `
                        <div onclick="selectProduct(${i})" style="
                            cursor:pointer; background:var(--surface-0); border:1px solid var(--glass-border);
                            border-radius:var(--radius-lg); padding:14px; transition: border-color 0.3s;
                        " onmouseover="this.style.borderColor='var(--accent)'" onmouseout="this.style.borderColor='var(--glass-border)'">
                            <div style="width:100%; height:140px; display:flex; align-items:center; justify-content:center; background:white; border-radius:8px; margin-bottom:10px; overflow:hidden;">
                                <img src="${p.image_url || ''}" alt="" style="max-width:100%; max-height:100%; object-fit:contain;"
                                     onerror="this.style.display='none'">
                            </div>
                            <p style="font-size:12px; color:var(--text-primary); line-height:1.4; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;">
                                ${escapeHtml(p.title || 'Untitled')}
                            </p>
                            <p style="font-size:13px; color:var(--emerald); font-weight:600; margin-top:6px;">${escapeHtml(p.price || 'N/A')}</p>
                            <p style="font-size:11px; color:var(--amber); margin-top:2px;">${rating}</p>
                        </div>`;
                });
                html += '</div>';
                showResult('ps-result', html);
                window._psProducts = data.products;
            } catch (e) { showError('ps-result', e.message); }
        }

        function selectProduct(index) {
            const p = window._psProducts[index];
            if (!p) return;
            document.getElementById('ps-selected').style.display = 'block';
            document.getElementById('ps-selected-img').src = p.image_url || '';
            document.getElementById('ps-selected-title').textContent = p.title || 'Untitled';
            document.getElementById('ps-selected-price').textContent = p.price || 'N/A';
            document.getElementById('ps-video-prompt').value =
                'A cinematic product showcase video of: ' + (p.title || 'this product') +
                '. Smooth camera rotation around the product, studio lighting, clean white background.';
            window._selectedProduct = p;
        }

        async function generateVideoFromProduct() {
            const p = window._selectedProduct;
            if (!p) return;
            const prompt = document.getElementById('ps-video-prompt').value;
            if (!prompt.trim()) return;

            showLoading('ps-video-result');
            try {
                const body = { provider: 'seedance', prompt };
                if (p.image_url) {
                    body.image_urls = [{ url: p.image_url }];
                }
                const resp = await fetch('/api/video-generate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(body)
                });
                const data = await resp.json();
                if (data.error) { showError('ps-video-result', data.error); return; }
                if (data.video) {
                    showResult('ps-video-result',
                        `<video controls autoplay loop src="data:video/mp4;base64,${data.video}"></video>`
                    );
                } else if (data.url) {
                    showResult('ps-video-result',
                        `<video controls autoplay loop src="${data.url}"></video>`
                    );
                }
            } catch (e) { showError('ps-video-result', e.message); }
        }

        // --- Multimodal Chat ---
        async function runChat() {
            const provider = document.getElementById('chat-provider').value;
            const text = document.getElementById('chat-text').value;
            const modality = document.getElementById('chat-modality').value;
            const imageInput = document.getElementById('chat-image');
            const audioInput = document.getElementById('chat-audio');

            const formData = new FormData();
            formData.append('provider', provider);
            formData.append('text', text);
            formData.append('modality', modality);
            if (imageInput.files.length > 0) formData.append('image', imageInput.files[0]);
            if (audioInput.files.length > 0) formData.append('audio', audioInput.files[0]);

            showLoading('chat-result');
            try {
                const resp = await fetch('/api/chat', { method: 'POST', body: formData });
                const data = await resp.json();
                if (data.error) { showError('chat-result', data.error); return; }
                let html = '';
                if (data.text) html += `<pre>${escapeHtml(data.text)}</pre>`;
                if (data.audio) html += `<audio controls src="data:audio/wav;base64,${data.audio}"></audio>`;
                showResult('chat-result', html);
            } catch (e) { showError('chat-result', e.message); }
        }
    </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# API Status
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/status")
def api_status():
    return jsonify({
        "keys": {
            "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
            "GOOGLE_API_KEY": bool(os.environ.get("GOOGLE_API_KEY")),
            "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "REPLICATE_API_TOKEN": bool(os.environ.get("REPLICATE_API_TOKEN")),
            "ARK_API_KEY": bool(os.environ.get("ARK_API_KEY")),
        }
    })


# ---------------------------------------------------------------------------
# Text-to-Speech
# ---------------------------------------------------------------------------
@app.route("/api/tts", methods=["POST"])
def api_tts():
    data = request.json
    provider = data.get("provider", "openai")
    voice = data.get("voice", "nova")
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Text is required"}), 400

    try:
        if provider == "openai":
            from openai import OpenAI
            client = OpenAI()
            response = client.audio.speech.create(
                model="tts-1-hd",
                voice=voice,
                input=text,
                response_format="mp3",
            )
            audio_bytes = response.content
            return jsonify({
                "audio": base64.b64encode(audio_bytes).decode(),
                "format": "mp3",
                "provider": "OpenAI TTS-1-HD",
            })

        elif provider == "google":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

            response = client.models.generate_content(
                model="gemini-2.5-flash-preview-tts",
                contents=text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name="Kore",
                            )
                        )
                    ),
                ),
            )
            audio_data = response.candidates[0].content.parts[0].inline_data.data

            # Convert raw PCM to WAV
            wav_buf = io.BytesIO()
            import wave
            with wave.open(wav_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(audio_data)
            wav_bytes = wav_buf.getvalue()

            return jsonify({
                "audio": base64.b64encode(wav_bytes).decode(),
                "format": "wav",
                "provider": "Google Gemini TTS",
            })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Generate test audio for STT testing
# ---------------------------------------------------------------------------
@app.route("/api/generate-test-audio", methods=["POST"])
def api_generate_test_audio():
    try:
        from openai import OpenAI
        client = OpenAI()
        response = client.audio.speech.create(
            model="tts-1",
            voice="nova",
            input="Artificial intelligence is transforming how we interact with technology. "
                  "From voice assistants to self-driving cars, AI is reshaping every industry.",
        )
        return jsonify({
            "audio": base64.b64encode(response.content).decode(),
            "format": "mp3",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Speech-to-Text
# ---------------------------------------------------------------------------
@app.route("/api/stt", methods=["POST"])
def api_stt():
    provider = request.form.get("provider", "openai")

    # Get audio data
    if "audio" in request.files:
        audio_file = request.files["audio"]
        audio_bytes = audio_file.read()
        filename = audio_file.filename or "audio.mp3"
    elif "audio_b64" in request.form:
        audio_bytes = base64.b64decode(request.form["audio_b64"])
        filename = "test_audio.mp3"
    else:
        return jsonify({"error": "No audio provided"}), 400

    try:
        if provider == "openai":
            from openai import OpenAI
            client = OpenAI()

            audio_buf = io.BytesIO(audio_bytes)
            audio_buf.name = filename

            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_buf,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
            text = transcript.text
            segments = ""
            if hasattr(transcript, "segments") and transcript.segments:
                for seg in transcript.segments:
                    segments += f"\n[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text}"
            result = f"Transcription:\n{text}"
            if segments:
                result += f"\n\nTimestamped segments:{segments}"
            return jsonify({"text": result})

        elif provider == "openai-gpt4o":
            from openai import OpenAI
            client = OpenAI()

            audio_b64 = base64.b64encode(audio_bytes).decode()
            ext = filename.rsplit(".", 1)[-1] if "." in filename else "mp3"

            response = client.chat.completions.create(
                model="gpt-4o-audio-preview",
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": audio_b64, "format": ext},
                        },
                        {
                            "type": "text",
                            "text": "Transcribe this audio word-for-word. Then describe the speaker's tone, pace, and any notable characteristics.",
                        },
                    ],
                }],
            )
            return jsonify({"text": response.choices[0].message.content})

        elif provider == "google":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

            ext = filename.rsplit(".", 1)[-1] if "." in filename else "mp3"
            mime_map = {"mp3": "audio/mp3", "wav": "audio/wav", "m4a": "audio/mp4", "webm": "audio/webm"}
            mime = mime_map.get(ext, "audio/mp3")

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Content(parts=[
                        types.Part(inline_data=types.Blob(mime_type=mime, data=audio_bytes)),
                        types.Part(text="Transcribe this audio word-for-word. Then summarize the key points."),
                    ]),
                ],
            )
            return jsonify({"text": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Image Generation
# ---------------------------------------------------------------------------
@app.route("/api/image-generate", methods=["POST"])
def api_image_generate():
    data = request.json
    provider = data.get("provider", "dalle3")
    prompt = data.get("prompt", "")
    size = data.get("size", "1024x1024")

    if not prompt.strip():
        return jsonify({"error": "Prompt is required"}), 400

    try:
        if provider == "dalle3":
            from openai import OpenAI
            client = OpenAI()
            response = client.images.generate(
                model="dall-e-3",
                prompt=prompt,
                size=size,
                quality="hd",
                n=1,
            )
            image_url = response.data[0].url
            revised = response.data[0].revised_prompt

            import urllib.request
            with urllib.request.urlopen(image_url) as resp:
                img_bytes = resp.read()
            return jsonify({
                "image": base64.b64encode(img_bytes).decode(),
                "revised_prompt": revised,
            })

        elif provider == "gpt-image":
            from openai import OpenAI
            client = OpenAI()
            response = client.images.generate(
                model="gpt-image-1",
                prompt=prompt,
                size=size,
                quality="high",
                n=1,
            )
            return jsonify({
                "image": response.data[0].b64_json,
            })

        elif provider == "google":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

            response = client.models.generate_content(
                model="gemini-2.0-flash-exp",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE", "TEXT"],
                ),
            )
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                    return jsonify({
                        "image": base64.b64encode(part.inline_data.data).decode(),
                    })
            return jsonify({"error": "No image in response"})

        elif provider == "replicate":
            import replicate
            output = replicate.run(
                "black-forest-labs/flux-1.1-pro",
                input={"prompt": prompt, "aspect_ratio": "1:1"},
            )
            import urllib.request
            with urllib.request.urlopen(str(output)) as resp:
                img_bytes = resp.read()
            return jsonify({
                "image": base64.b64encode(img_bytes).decode(),
            })

        elif provider == "seedream":
            from byteplussdkarkruntime import Ark

            ark_key = os.environ.get("ARK_API_KEY")
            if not ark_key:
                return jsonify({"error": "ARK_API_KEY required for Seedream 5.0 image generation"}), 500

            client = Ark(
                base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
                api_key=ark_key,
            )
            resp = client.images.generate(
                model="seedream-5-0-260128",
                prompt=prompt,
                size="2K",
                response_format="b64_json",
                watermark=False,
            )
            img_b64 = resp.data[0].b64_json
            img_bytes = base64.b64decode(img_b64)
            return jsonify({
                "image": base64.b64encode(img_bytes).decode(),
            })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Image Understanding (Vision)
# ---------------------------------------------------------------------------
@app.route("/api/vision", methods=["POST"])
def api_vision():
    provider = request.form.get("provider", "openai")
    prompt = request.form.get("prompt", "Describe this image.")

    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    image_file = request.files["image"]
    image_bytes = image_file.read()
    image_b64 = base64.b64encode(image_bytes).decode()
    content_type = image_file.content_type or "image/png"

    try:
        if provider == "openai":
            from openai import OpenAI
            client = OpenAI()
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{image_b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
                max_tokens=1024,
            )
            return jsonify({"text": response.choices[0].message.content})

        elif provider == "anthropic":
            import anthropic
            client = anthropic.AnthropicBedrock(aws_region="us-west-2")

            media_type = content_type
            if media_type not in ["image/jpeg", "image/png", "image/gif", "image/webp"]:
                media_type = "image/png"

            response = client.messages.create(
                model="us.anthropic.claude-sonnet-4-20250514-v1:0",
                max_tokens=1024,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": image_b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
            return jsonify({"text": response.content[0].text})

        elif provider == "google":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Content(parts=[
                        types.Part(inline_data=types.Blob(mime_type=content_type, data=image_bytes)),
                        types.Part(text=prompt),
                    ]),
                ],
            )
            return jsonify({"text": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Product Search
# ---------------------------------------------------------------------------
@app.route("/api/product-search", methods=["POST"])
def api_product_search():
    data = request.json
    keywords = data.get("keywords", "")

    if not keywords.strip():
        return jsonify({"error": "Keywords are required"}), 400

    try:
        from amazon_search_helper import search_amazon_products
        products = search_amazon_products(keywords)
        return jsonify({"products": products})
    except ImportError:
        return jsonify({"error": "Product search is not available. amazon_search_helper.py not found."}), 501
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Video Generation
# ---------------------------------------------------------------------------
@app.route("/api/video-generate", methods=["POST"])
def api_video_generate():
    data = request.json
    provider = data.get("provider", "replicate")
    prompt = data.get("prompt", "")

    if not prompt.strip():
        return jsonify({"error": "Prompt is required"}), 400

    try:
        from byteplussdkarkruntime import Ark
        import requests as req
        import time

        ark_key = os.environ.get("ARK_API_KEY")
        if not ark_key:
            return jsonify({"error": "ARK_API_KEY required for Seedance video generation"}), 500

        client = Ark(
            base_url="https://ark.ap-southeast.bytepluses.com/api/v3",
            api_key=ark_key,
        )

        content = [{"type": "text", "text": prompt}]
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

        duration = data.get("duration", 5)
        ratio = data.get("ratio", "16:9")
        generate_audio = data.get("generate_audio", True)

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
                return jsonify({"error": f"Seedance failed: {get_result.error}"}), 500
        else:
            return jsonify({"error": "Seedance generation timed out"}), 500

        video_url = get_result.content.video_url
        video_bytes = req.get(video_url, timeout=120).content
        return jsonify({"video": base64.b64encode(video_bytes).decode()})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Multimodal Chat
# ---------------------------------------------------------------------------
@app.route("/api/chat", methods=["POST"])
def api_chat():
    provider = request.form.get("provider", "openai")
    text = request.form.get("text", "")
    modality = request.form.get("modality", "text")

    try:
        if provider == "openai":
            from openai import OpenAI
            client = OpenAI()

            content_parts = []

            # Add image if provided
            if "image" in request.files:
                img_bytes = request.files["image"].read()
                img_b64 = base64.b64encode(img_bytes).decode()
                ct = request.files["image"].content_type or "image/png"
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{ct};base64,{img_b64}"},
                })

            # Add audio if provided
            if "audio" in request.files:
                audio_bytes = request.files["audio"].read()
                audio_b64 = base64.b64encode(audio_bytes).decode()
                fname = request.files["audio"].filename or "audio.mp3"
                ext = fname.rsplit(".", 1)[-1] if "." in fname else "mp3"
                content_parts.append({
                    "type": "input_audio",
                    "input_audio": {"data": audio_b64, "format": ext},
                })

            content_parts.append({"type": "text", "text": text})

            model = "gpt-4o"
            modalities = ["text"]
            audio_config = None

            if modality == "text+audio":
                model = "gpt-4o-audio-preview"
                modalities = ["text", "audio"]
                audio_config = {"voice": "nova", "format": "wav"}

            if "audio" in request.files:
                model = "gpt-4o-audio-preview"

            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": content_parts}],
                "max_tokens": 1024,
            }
            if modality == "text+audio":
                kwargs["modalities"] = modalities
                kwargs["audio"] = audio_config

            response = client.chat.completions.create(**kwargs)
            msg = response.choices[0].message

            result = {}
            if hasattr(msg, "content") and msg.content:
                result["text"] = msg.content
            if hasattr(msg, "audio") and msg.audio:
                result["audio"] = msg.audio.data
                if msg.audio.transcript:
                    result["text"] = msg.audio.transcript
            return jsonify(result)

        elif provider == "google":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

            parts = []

            if "image" in request.files:
                img_bytes = request.files["image"].read()
                ct = request.files["image"].content_type or "image/png"
                parts.append(types.Part(inline_data=types.Blob(mime_type=ct, data=img_bytes)))

            if "audio" in request.files:
                audio_bytes = request.files["audio"].read()
                fname = request.files["audio"].filename or "audio.mp3"
                ext = fname.rsplit(".", 1)[-1] if "." in fname else "mp3"
                mime_map = {"mp3": "audio/mp3", "wav": "audio/wav", "m4a": "audio/mp4", "webm": "audio/webm"}
                mime = mime_map.get(ext, "audio/mp3")
                parts.append(types.Part(inline_data=types.Blob(mime_type=mime, data=audio_bytes)))

            parts.append(types.Part(text=text))

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[types.Content(parts=parts)],
            )
            return jsonify({"text": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Multimodal AI Playground")
    print("  Open http://localhost:5001 in your browser")
    print("=" * 60 + "\n")

    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True,
    )
