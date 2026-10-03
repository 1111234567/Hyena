// 极简 canvas 折线图组件（无依赖；v0.9.0：渐变面积 + 发光折线 + 精修网格）。
// 用法：const c = new LineChart(canvasEl, {color});
//   单序列：c.setData([{x, y}...]); c.render();
//   多序列：c.setSeries([{name, color, points: [{x,y}]}...]); c.render();

export class LineChart {
  constructor(canvas, { color = "#4cc2ff" } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.color = color;
    this.points = [];
    this.series = null;
    this.hover = -1;
    this.hoverX = null;
    canvas.addEventListener("mousemove", (e) => this._onMove(e));
    canvas.addEventListener("mouseleave", () => {
      this.hover = -1;
      this.hoverX = null;
      this.render();
    });
  }

  setData(points) {
    this.series = null;
    this.points = points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    this.hover = -1;
    this.hoverX = null;
  }

  setSeries(series) {
    this.series = (series || []).map((s) => ({
      name: s.name,
      color: s.color,
      points: (s.points || []).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y)),
    }));
    this.points = [];
    this.hover = -1;
    this.hoverX = null;
  }

  _allPoints() {
    if (this.series) {
      const all = [];
      for (const s of this.series) all.push(...s.points);
      return all;
    }
    return this.points;
  }

  _onMove(e) {
    const all = this._allPoints();
    if (!all.length) return;
    const g = this._geo();
    const rect = this.canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (this.series) {
      let bestX = null;
      let bestD = Infinity;
      for (const p of all) {
        const d = Math.abs(g.X(p.x) - mx);
        if (d < bestD) { bestD = d; bestX = p.x; }
      }
      this.hoverX = bestX;
      this.hover = -1;
    } else {
      let best = -1;
      let bestD = Infinity;
      for (let i = 0; i < this.points.length; i++) {
        const d = Math.abs(g.X(this.points[i].x) - mx);
        if (d < bestD) { bestD = d; best = i; }
      }
      this.hover = best;
    }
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
    for (const p of this._allPoints()) {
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

  _drawAxes(g) {
    const ctx = this.ctx;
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
  }

  render() {
    const ctx = this.ctx;
    const g = this._geo();
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, g.cssW, g.cssH);
    ctx.shadowBlur = 0;

    const all = this._allPoints();
    if (!all.length) {
      ctx.fillStyle = "#5b6472";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("暂无数据", g.cssW / 2, g.cssH / 2);
      return;
    }

    this._drawAxes(g);
    if (this.series) this._renderSeries(g);
    else this._renderSingle(g);
  }

  _renderSingle(g) {
    const ctx = this.ctx;
    const { pad, w, h, X, Y } = g;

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

  _renderSeries(g) {
    const ctx = this.ctx;
    const { pad, w, h, X, Y } = g;
    const visible = this.series.filter((s) => s.points.length);

    // 折线（每序列一条；轻发光，无面积）
    for (const s of visible) {
      ctx.save();
      ctx.shadowColor = hexToRgba(s.color, 0.35);
      ctx.shadowBlur = 5;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      s.points.forEach((p, i) => {
        const px = X(p.x), py = Y(p.y);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // 图例（顶部横排）
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    let lx = pad.l + 2;
    const ly = pad.t + 6;
    for (const s of visible) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, ly - 2, 10, 4);
      ctx.fillStyle = "#8b94a3";
      ctx.fillText(s.name, lx + 15, ly);
      lx += 15 + ctx.measureText(s.name).width + 16;
    }

    // hover：竖直虚线 + 各序列最近点 + 数值列表
    if (this.hoverX != null) {
      const px = X(this.hoverX);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(139, 148, 163, 0.6)";
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + h);
      ctx.stroke();
      ctx.restore();

      const rows = [];
      for (const s of visible) {
        let best = s.points[0];
        let bestD = Infinity;
        for (const p of s.points) {
          const d = Math.abs(p.x - this.hoverX);
          if (d < bestD) { bestD = d; best = p; }
        }
        rows.push({ color: s.color, text: `${s.name}: ${fmtNum(best.y)}` });
        ctx.fillStyle = s.color;
        ctx.shadowColor = hexToRgba(s.color, 0.7);
        ctx.shadowBlur = 6;
        ctx.beginPath();
        ctx.arc(X(best.x), Y(best.y), 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
      }
      if (rows.length) {
        ctx.font = "12px Consolas, monospace";
        let tw = 0;
        for (const r of rows) tw = Math.max(tw, ctx.measureText(r.text).width);
        const boxW = tw + 30;
        const boxH = rows.length * 18 + 10;
        let bx = px + 10;
        if (bx + boxW > pad.l + w) bx = px - 10 - boxW;
        const by = pad.t + 2;
        ctx.fillStyle = "rgba(12, 14, 18, 0.92)";
        ctx.fillRect(bx, by, boxW, boxH);
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        rows.forEach((r, i) => {
          const yy = by + 14 + i * 18;
          ctx.fillStyle = r.color;
          ctx.fillRect(bx + 8, yy - 2, 8, 3);
          ctx.fillStyle = "#dbe2ea";
          ctx.fillText(r.text, bx + 22, yy);
        });
      }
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
