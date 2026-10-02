// 极简 canvas 折线图组件（无依赖；v0.9.0：渐变面积 + 发光折线 + 精修网格）。
// 用法：const c = new LineChart(canvasEl, {color}); c.setData([{x, y}...]); c.render();

export class LineChart {
  constructor(canvas, { color = "#4cc2ff" } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.color = color;
    this.points = [];
    this.hover = -1;
    canvas.addEventListener("mousemove", (e) => this._onMove(e));
    canvas.addEventListener("mouseleave", () => { this.hover = -1; this.render(); });
  }

  setData(points) {
    this.points = points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    this.hover = -1;
  }

  _onMove(e) {
    if (!this.points.length) return;
    const g = this._geo();
    const rect = this.canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    let best = -1;
    let bestD = Infinity;
    for (let i = 0; i < this.points.length; i++) {
      const d = Math.abs(g.X(this.points[i].x) - mx);
      if (d < bestD) { bestD = d; best = i; }
    }
    this.hover = best;
    this.render();
  }

  _geo() {
    const dpr = window.devicePixelRatio || 1;
    const cssW = this.canvas.clientWidth;
    const cssH = this.canvas.clientHeight;
    const W = Math.max(1, Math.round(cssW * dpr));
    const H = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas.width !== W || this.canvas.height !== H) {
      this.canvas.width = W;
      this.canvas.height = H;
    }
    const pad = { l: 52, r: 10, t: 8, b: 20 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const p of this.points) {
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      if (p.y < yMin) yMin = p.y;
      if (p.y > yMax) yMax = p.y;
    }
    if (!isFinite(xMin)) { xMin = 0; xMax = 1; yMin = 0; yMax = 1; }
    const xr = (xMax - xMin) || 1;
    const yr = (yMax - yMin) || 1;
    xMin -= xr * 0.02; xMax += xr * 0.02;
    yMin -= yr * 0.05; yMax += yr * 0.05;
    const X = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * w;
    const Y = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * h;
    return { pad, w, h, cssW, cssH, xMin, xMax, yMin, yMax, X, Y };
  }

  render() {
    const ctx = this.ctx;
    const g = this._geo();
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, g.cssW, g.cssH);
    ctx.shadowBlur = 0;

    if (!this.points.length) {
      ctx.fillStyle = "#5b6472";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("暂无数据", g.cssW / 2, g.cssH / 2);
      return;
    }

    const { pad, w, h, X, Y, xMin, xMax, yMin, yMax } = g;
    ctx.font = "11px Consolas, monospace";

    // 横向网格 + y 刻度
    ctx.strokeStyle = "#1b2027";
    ctx.fillStyle = "#8b94a3";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const v = yMin + ((yMax - yMin) * i) / yTicks;
      const y = Y(v);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
      ctx.stroke();
      ctx.fillText(fmtNum(v), pad.l - 6, y);
    }

    // x 刻度（首 / 中 / 尾）
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of [xMin, (xMin + xMax) / 2, xMax]) {
      ctx.fillText(String(Math.round(v)), X(v), pad.t + h + 4);
    }

    // 渐变面积填充
    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + h);
    grad.addColorStop(0, hexToRgba(this.color, 0.22));
    grad.addColorStop(1, hexToRgba(this.color, 0));
    ctx.beginPath();
    this.points.forEach((p, i) => {
      const px = X(p.x), py = Y(p.y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.lineTo(X(this.points[this.points.length - 1].x), pad.t + h);
    ctx.lineTo(X(this.points[0].x), pad.t + h);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // 折线（发光层 + 主线）
    ctx.save();
    ctx.shadowColor = hexToRgba(this.color, 0.55);
    ctx.shadowBlur = 7;
    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    this.points.forEach((p, i) => {
      const px = X(p.x), py = Y(p.y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();

    // 点（点数较少时）
    if (this.points.length <= 80) {
      ctx.fillStyle = this.color;
      for (const p of this.points) {
        ctx.beginPath();
        ctx.arc(X(p.x), Y(p.y), 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // hover：竖线 + 高亮点 + 数值标签
    if (this.hover >= 0 && this.hover < this.points.length) {
      const p = this.points[this.hover];
      const px = X(p.x), py = Y(p.y);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(139, 148, 163, 0.6)";
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + h);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = this.color;
      ctx.shadowColor = hexToRgba(this.color, 0.7);
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      const label = `${fmtNum(p.x)} · ${fmtNum(p.y)}`;
      ctx.font = "12px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const tw = ctx.measureText(label).width;
      const lx = Math.min(Math.max(px, pad.l + tw / 2 + 6), pad.l + w - tw / 2 - 6);
      ctx.fillStyle = "rgba(12, 14, 18, 0.9)";
      ctx.fillRect(lx - tw / 2 - 6, pad.t, tw + 12, 18);
      ctx.fillStyle = "#dbe2ea";
      ctx.fillText(label, lx, pad.t + 3);
    }
  }
}

function hexToRgba(hex, alpha) {
  let h = String(hex).replace("#", "");
  if (h.length === 3) {
    h = h.split("").map((c) => c + c).join("");
  }
  const n = parseInt(h, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function fmtNum(v) {
  if (!isFinite(v)) return "-";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(0) + "k";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(1);
}
