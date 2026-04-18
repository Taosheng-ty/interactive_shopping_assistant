/* ParallelVideoTracker — grid progress UI for parallel Seedance 2.0 generations */

const TRACKER_CSS = `
.pvt-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;padding:12px}
.pvt-card{background:var(--surface,#111118);border-radius:10px;overflow:hidden;border:1px solid var(--surface2,#1a1a24);transition:border-color .3s}
.pvt-card[data-status="done"]{border-color:var(--green,#34d399)}
.pvt-card[data-status="error"]{border-color:var(--rose,#fb7185)}
.pvt-thumb{position:relative;aspect-ratio:16/9;background:var(--surface2,#1a1a24);display:flex;align-items:center;justify-content:center;overflow:hidden}
.pvt-thumb img,.pvt-thumb video{width:100%;height:100%;object-fit:cover}
.pvt-prompt{position:absolute;inset:0;padding:10px;font-size:11px;color:#aaa;line-height:1.4;overflow:hidden;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical}
.pvt-body{padding:10px}
.pvt-status{display:flex;justify-content:space-between;font-size:11px;margin-bottom:6px}
.pvt-label{text-transform:uppercase;letter-spacing:.05em;font-weight:600}
.pvt-label[data-s="queued"]{color:#888}
.pvt-label[data-s="generating"]{color:var(--accent,#7c6aef)}
.pvt-label[data-s="done"]{color:var(--green,#34d399)}
.pvt-label[data-s="error"]{color:var(--rose,#fb7185)}
.pvt-time{color:#666;font-variant-numeric:tabular-nums}
.pvt-bar{height:3px;border-radius:2px;background:var(--surface2,#1a1a24);overflow:hidden}
.pvt-fill{height:100%;border-radius:2px;background:var(--accent,#7c6aef);transition:width .4s ease}
.pvt-card[data-status="done"] .pvt-fill{background:var(--green,#34d399)}
.pvt-card[data-status="error"] .pvt-fill{background:var(--rose,#fb7185)}
`;

class ParallelVideoTracker {
  constructor(container) {
    if (!document.getElementById('pvt-styles')) {
      const s = document.createElement('style');
      s.id = 'pvt-styles';
      s.textContent = TRACKER_CSS;
      document.head.appendChild(s);
    }
    this.grid = document.createElement('div');
    this.grid.className = 'pvt-grid';
    container.appendChild(this.grid);
    this.cards = new Map();       // id -> {el, startTime, timerId}
  }

  addVideo({ id, prompt, thumbnail }) {
    const card = document.createElement('div');
    card.className = 'pvt-card';
    card.dataset.status = 'queued';
    card.innerHTML = `
      <div class="pvt-thumb">
        ${thumbnail ? `<img src="${thumbnail}" alt="">` : `<span class="pvt-prompt">${this._esc(prompt)}</span>`}
      </div>
      <div class="pvt-body">
        <div class="pvt-status">
          <span class="pvt-label" data-s="queued">Queued</span>
          <span class="pvt-time">0:00</span>
        </div>
        <div class="pvt-bar"><div class="pvt-fill" style="width:0%"></div></div>
      </div>`;
    this.grid.appendChild(card);
    const startTime = Date.now();
    const timerId = setInterval(() => this._tick(id), 1000);
    this.cards.set(id, { el: card, startTime, timerId });
  }

  updateStatus(id, status, progress = 0) {
    const c = this.cards.get(id);
    if (!c) return;
    c.el.dataset.status = status;
    const label = c.el.querySelector('.pvt-label');
    label.dataset.s = status;
    label.textContent = status.charAt(0).toUpperCase() + status.slice(1);
    c.el.querySelector('.pvt-fill').style.width = `${Math.min(progress, 100)}%`;
    if (status === 'error') clearInterval(c.timerId);
  }

  complete(id, videoUrl) {
    const c = this.cards.get(id);
    if (!c) return;
    clearInterval(c.timerId);
    this.updateStatus(id, 'done', 100);
    const thumb = c.el.querySelector('.pvt-thumb');
    thumb.innerHTML = `<video src="${videoUrl}" controls playsinline></video>`;
  }

  _tick(id) {
    const c = this.cards.get(id);
    if (!c) return;
    const s = Math.floor((Date.now() - c.startTime) / 1000);
    c.el.querySelector('.pvt-time').textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  }

  _esc(t) { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; }

  destroy() {
    this.cards.forEach(c => clearInterval(c.timerId));
    this.grid.remove();
  }
}

/* ── Integration example ─────────────────────────────────────────────
const chatArea = document.querySelector('.chat-messages');
const tracker = new ParallelVideoTracker(chatArea);

const jobs = [
  { id: 'v1', prompt: 'A cat surfing on a rainbow wave at sunset' },
  { id: 'v2', prompt: 'Drone shot over cyberpunk Tokyo at night', thumbnail: '/thumbs/tokyo.jpg' },
  { id: 'v3', prompt: 'Timelapse of flowers blooming in a field' },
];
jobs.forEach(j => tracker.addVideo(j));

// Poll your backend (or wire up SSE) to drive updates:
async function pollStatus() {
  for (const { id } of jobs) {
    const res = await fetch(`/api/video-status/${id}`);
    const { status, progress, url } = await res.json();
    if (status === 'done') tracker.complete(id, url);
    else tracker.updateStatus(id, status, progress);
  }
}
const poll = setInterval(async () => {
  await pollStatus();
  if ([...tracker.cards.values()].every(c => c.el.dataset.status === 'done'))
    clearInterval(poll);
}, 2000);
──────────────────────────────────────────────────────────────────── */

export default ParallelVideoTracker;
