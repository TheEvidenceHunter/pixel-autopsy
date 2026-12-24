'use strict';
// Decorative motion only: a circuit background and the radar shown while tests run.
const FX = (() => {
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const bg = document.getElementById('bg'), radar = document.getElementById('radar');
  let traces = [], blips = [], running = false;
  function layout() {
    bg.width = innerWidth; bg.height = innerHeight;
    // circuit traces leave the right edge, like the logo
    traces = Array.from({ length: 26 }, () => {
      let x = innerWidth, y = Math.random() * innerHeight;
      const pts = [[x, y]];
      for (let i = 0; i < 4; i++) {
        x -= 40 + Math.random() * 130; pts.push([x, y]);
        const d = (Math.random() < .5 ? -1 : 1) * (14 + Math.random() * 40); x -= Math.abs(d); y += d; pts.push([x, y]);
      }
      return { pts, phase: Math.random(), speed: .03 + Math.random() * .07 };
    });
  }
  function paintBg(time) {
    const g = bg.getContext('2d');
    g.clearRect(0, 0, bg.width, bg.height);
    for (const tr of traces) {
      g.strokeStyle = 'rgba(239,68,68,.13)'; g.lineWidth = 1; g.beginPath(); tr.pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
      const [ex, ey] = tr.pts[tr.pts.length - 1];
      g.fillStyle = 'rgba(239,68,68,.35)'; g.fillRect(ex - 3, ey - 3, 6, 6);
      const at = ((time / 1000) * tr.speed + tr.phase) % 1 * (tr.pts.length - 1), i = Math.floor(at), k = at - i;
      const [ax, ay] = tr.pts[i], [bx, by] = tr.pts[i + 1];
      g.fillStyle = '#EF4444'; g.fillRect(ax + (bx - ax) * k - 2, ay + (by - ay) * k - 2, 4, 4);
    }
  }
  function paintRadar(time) {
    const w = radar.clientWidth, h = radar.clientHeight, g = radar.getContext('2d');
    if (radar.width !== w || radar.height !== h) { radar.width = w; radar.height = h; }
    g.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) * .42, sweep = calm ? 0 : (time / 700) % (Math.PI * 2);
    g.strokeStyle = 'rgba(239,68,68,.55)'; g.lineWidth = 1;
    for (const f of [1, .72, .44, .16]) { g.beginPath(); g.arc(cx, cy, R * f, 0, 7); g.stroke(); }
    g.beginPath(); g.moveTo(cx - R * 1.1, cy); g.lineTo(cx + R * 1.1, cy); g.moveTo(cx, cy - R * 1.1); g.lineTo(cx, cy + R * 1.1); g.stroke();
    for (let a = 0; a < 72; a++) { const t = a / 72 * Math.PI * 2, r = a % 6 ? R * 1.03 : R * 1.07; g.beginPath(); g.moveTo(cx + Math.cos(t) * R, cy + Math.sin(t) * R); g.lineTo(cx + Math.cos(t) * r, cy + Math.sin(t) * r); g.stroke(); }
    for (let i = 0; i < 40; i++) { g.fillStyle = `rgba(239,68,68,${.28 * (1 - i / 40)})`; g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, R, sweep - (i + 1) * .03, sweep - i * .03); g.fill(); }
    for (const b of blips) {
      const x = cx + Math.cos(b.a) * R * b.r, y = cy + Math.sin(b.a) * R * b.r;
      g.fillStyle = b.color; g.shadowColor = b.color; g.shadowBlur = 14; g.beginPath(); g.arc(x, y, 6, 0, 7); g.fill(); g.shadowBlur = 0;
    }
  }
  function frame(time) {
    if (!document.hidden) { paintBg(calm ? 0 : time); if (running) paintRadar(time); }
    if (!calm || running) requestAnimationFrame(frame);
  }
  addEventListener('resize', layout); layout(); requestAnimationFrame(frame);
  return {
    calm,
    start() { blips = []; running = true; radar.hidden = false; if (calm) requestAnimationFrame(frame); },
    stop() { running = false; radar.hidden = true; },
    blip(status, level) {
      const n = blips.length;
      blips.push({ a: n * 2.4, r: .3 + (n % 4) * .2, color: status !== 'ok' ? '#64748B' : level === 'flag' ? '#EF4444' : level === 'review' ? '#F59E0B' : '#F8FAFC' });
    },
  };
})();
