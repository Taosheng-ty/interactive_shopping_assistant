const SLIDER_CSS = `
.cs{position:relative;width:100%;max-width:360px;border-radius:12px;overflow:hidden;background:var(--surface,#111118);border:1px solid var(--border,rgba(255,255,255,.06));font-family:system-ui,sans-serif}
.cs-wrap{position:relative;aspect-ratio:3/4;overflow:hidden;cursor:col-resize;touch-action:none}
.cs-wrap img{position:absolute;top:0;left:0;width:100%;height:100%;object-fit:cover}
.cs-orig{clip-path:inset(0 50% 0 0)}
.cs-line{position:absolute;top:0;bottom:0;left:50%;width:2px;background:var(--accent,#7c6aef);transform:translateX(-50%);pointer-events:none;z-index:2}
.cs-handle{position:absolute;top:50%;left:50%;width:32px;height:32px;border-radius:50%;background:var(--accent,#7c6aef);transform:translate(-50%,-50%);z-index:3;pointer-events:none;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 8px rgba(0,0,0,.4)}
.cs-handle::before{content:'◂ ▸';color:#fff;font-size:10px;letter-spacing:2px}
.cs-lbl{position:absolute;bottom:8px;padding:3px 8px;background:rgba(0,0,0,.6);color:#fff;font-size:11px;border-radius:4px;z-index:2}
.cs-lbl-l{left:8px}.cs-lbl-r{right:8px}
.cs-info{padding:12px;display:flex;align-items:center;justify-content:space-between;gap:8px}
.cs-info h4{margin:0;color:#fff;font-size:13px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cs-info span{color:#aaa;font-size:12px;white-space:nowrap}
.cs-btn{display:block;margin:0 12px 12px;padding:8px;border:none;border-radius:8px;background:var(--accent,#7c6aef);color:#fff;font-size:13px;font-weight:600;cursor:pointer;text-align:center;text-decoration:none}
.cs-btn:hover{opacity:.85}`;

function createComparisonSlider(container, originalUrl, tryOnUrl, productInfo) {
  if (!document.getElementById('cs-style')) {
    const s = document.createElement('style'); s.id = 'cs-style'; s.textContent = SLIDER_CSS; document.head.appendChild(s);
  }
  const el = document.createElement('div'); el.className = 'cs';
  el.innerHTML = `<div class="cs-wrap">
    <img class="cs-tryon" src="${tryOnUrl}" alt="Try-On"><img class="cs-orig" src="${originalUrl}" alt="Original">
    <div class="cs-line"></div><div class="cs-handle"></div>
    <span class="cs-lbl cs-lbl-l">Original</span><span class="cs-lbl cs-lbl-r">Try-On</span>
  </div><div class="cs-info"><h4>${productInfo.title}</h4><span>${productInfo.price}</span></div>
  <a class="cs-btn" href="${productInfo.shopUrl}" target="_blank" rel="noopener">Shop on Amazon</a>`;
  container.appendChild(el);

  const wrap = el.querySelector('.cs-wrap'), orig = el.querySelector('.cs-orig'),
        line = el.querySelector('.cs-line'), handle = el.querySelector('.cs-handle');
  const move = (x) => {
    const r = wrap.getBoundingClientRect(), pct = Math.max(0, Math.min(100, ((x - r.left) / r.width) * 100));
    orig.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    line.style.left = handle.style.left = pct + '%';
  };
  const onPtr = (e) => move(e.touches ? e.touches[0].clientX : e.clientX);
  wrap.addEventListener('pointerdown', (e) => { onPtr(e); wrap.setPointerCapture(e.pointerId); });
  wrap.addEventListener('pointermove', (e) => { if (e.buttons || e.pressure) onPtr(e); });
  return el;
}

if (typeof module !== 'undefined') module.exports = { createComparisonSlider, SLIDER_CSS };
