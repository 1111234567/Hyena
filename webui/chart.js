// 轻量 Canvas 折线图组件（零依赖；支持大序列降采样、EMA 平滑、P2-P98 去尖峰、进度对齐与 CSS 主题令牌）。
// 用法：const c = new LineChart(canvasEl, { color, nonNegative, clipOutliers, smoothAlpha, xPctMode, formatX, formatY });
//   单序列：c.setData([{ x, y }, ...]); c.render();
//   多序列：c.setSeries([{ name, color, maxX?, points: [{ x, y }, ...] }, ...]); c.render();
//   动态项：c.setOptions({ smoothAlpha: 0.9, clipOutliers: true }); c.render();

const MAX_DRAW_POINTS = 2000;
const QUANTILE_SAMPLE = 4096;
const OUTLIER_MIN_POINTS = 20;

export class LineChart {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas ? canvas.getContext("2d") : null;
    this.opts = {
      color: "#4cc2ff",
      nonNegative: true,
      clipOutliers: false,
      smoothAlpha: 0,
      xPctMode: false,
      formatX: null,
      formatY: null,
      emptyText: "暂无数据",
      ...opts,
    };
    this.color = this.opts.color;
    this.points = [];
    this.series = null;
    this._rawSeries = null;
    this._singleCache = null;
    this.hover = -1;
    this.hoverX = null;
    this._pointerInside = false;
    this._lastW = 0;
    this._lastH = 0;
    this._rafResize = 0;
    this._ro = null;

    if (canvas) {
      canvas.addEventListener("mousemove", (e) => this._onMove(e));
      canvas.addEventListener("mouseleave", () => {
        this._pointerInside = false;
        this.hover = -1;
        this.hoverX = null;
        this.render();
      });
      if (typeof ResizeObserver !== "undefined") {
        this._ro = new ResizeObserver(() => {
          const w = canvas.clientWidth;
          const h = canvas.clientHeight;
          if (w <= 0 || h <= 0) return;
          if (w === this._lastW && h === this._lastH) return;
          if (this._rafResize) cancelAnimationFrame(this._rafResize);
          this._rafResize = requestAnimationFrame(() => {
            this._rafResize = 0;
            this.render();
          });
        });
        this._ro.observe(canvas);
      }
    }
  }

  destroy() {
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
    if (this._rafResize) {
      cancelAnimationFrame(this._rafResize);
      this._rafResize = 0;
    }
  }

  setOptions(patch) {
    if (!patch || typeof patch !== "object") return;
    this.opts = { ...this.opts, ...patch };
    this.color = this.opts.color;
    this._rebuildCache();
    this._relocateHover();
  }

  setData(points) {
    this._rawSeries = null;
    this.series = null;
    this.points = cleanPoints(points);
    this._rebuildCache();
    if (!this.points.length) {
      this.hover = -1;
      this.hoverX = null;
    } else {
      this._relocateHover();
    }
  }

  setSeries(series) {
    this.points = [];
    this._singleCache = null;
    const list = [];
    if (Array.isArray(series)) {
      for (let i = 0; i < series.length; i++) {
        const s = series[i];
        if (!s) continue;
        const pts = cleanPoints(s.points);
        let rawXMax = pts.length ? pts[pts.length - 1].x : 0;
        if (typeof s.maxX === "number" && Number.isFinite(s.maxX) && s.maxX > rawXMax) {
          rawXMax = s.maxX;
        }
        list.push({
          name: String(s.name ?? ""),
          color: s.color || "#4cc2ff",
          rawPoints: pts,
          rawXMax,
        });
      }
    }
    this._rawSeries = list;
    this._rebuildCache();
    if (!this._hasAnyPoints()) {
      this.hover = -1;
      this.hoverX = null;
    } else {
      this._relocateHover();
    }
  }

  _hasAnyPoints() {
    if (this.series) {
      for (let i = 0; i < this.series.length; i++) {
        if (this.series[i].points.length > 0) return true;
      }
      return false;
    }
    return this.points.length > 0;
  }

  _rebuildCache() {
    const alpha = clampSmooth(this.opts.smoothAlpha);
    if (this._rawSeries) {
      const pctMode = Boolean(this.opts.xPctMode);
      const built = [];
      for (let i = 0; i < this._rawSeries.length; i++) {
        const src = this._rawSeries[i];
        const raw = src.rawPoints;
        let pts;
        if (pctMode) {
          const denom = src.rawXMax > 0 ? src.rawXMax : (raw.length ? raw[raw.length - 1].x : 0);
          pts = new Array(raw.length);
          for (let j = 0; j < raw.length; j++) {
            const p = raw[j];
            const px = denom > 0 ? Math.max(0, Math.min(100, (p.x / denom) * 100)) : 0;
            pts[j] = { x: px, y: p.y, rawX: p.x };
          }
        } else {
          pts = raw;
        }
        built.push({
          name: src.name,
          color: src.color,
          points: pts,
          ...buildSeriesStats(pts, alpha),
        });
      }
      this.series = built;
      this._singleCache = null;
    } else {
      this.series = null;
      this._singleCache = buildSeriesStats(this.points, alpha);
    }
  }

  _relocateHover() {
    if (!this._pointerInside || this.hoverX == null) {
      this.hover = -1;
      return;
    }
    if (this.series) {
      this.hover = -1;
    } else if (this.points.length) {
      this.hover = binarySearchNearestX(this.points, this.hoverX);
    } else {
      this.hover = -1;
      this.hoverX = null;
    }
  }

  _onMove(e) {
    if (!this._hasAnyPoints()) return;
    const g = this._geo();
    if (!g) return;
    const rect = this.canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    this._pointerInside = true;

    const clampedMx = Math.max(g.pad.l, Math.min(g.pad.l + g.w, mx));
    const dataX = g.xMin + ((clampedMx - g.pad.l) / g.w) * (g.xMax - g.xMin);

    if (this.series) {
      let bestX = dataX;
      let bestDist = Infinity;
      for (let i = 0; i < this.series.length; i++) {
        const s = this.series[i];
        if (!s.points.length) continue;
        const idx = binarySearchNearestX(s.points, dataX);
        if (idx >= 0) {
          const px = s.points[idx].x;
          const dist = Math.abs(g.X(px) - mx);
          if (dist < bestDist) {
            bestDist = dist;
            bestX = px;
          }
        }
      }
      this.hoverX = bestX;
      this.hover = -1;
    } else {
      const idx = binarySearchNearestX(this.points, dataX);
      this.hover = idx;
      this.hoverX = idx >= 0 ? this.points[idx].x : null;
    }
    this.render();
  }

  _theme() {
    const cs = typeof getComputedStyle === "function"
      ? getComputedStyle(document.documentElement)
      : null;
    const read = (vars, fallback) => {
      if (!cs) return fallback;
      for (let i = 0; i < vars.length; i++) {
        const v = cs.getPropertyValue(vars[i]).trim();
        if (v) return v;
      }
      return fallback;
    };
    return {
      grid: read(["--border-subtle", "--border-default", "--border"], "rgba(255, 255, 255, 0.06)"),
      axis: read(["--border-default", "--border"], "#252c39"),
      tick: read(["--text-secondary", "--muted"], "#98a3b5"),
      empty: read(["--text-tertiary", "--gray"], "#758094"),
      text: read(["--text-primary", "--text"], "#e6edf6"),
      tipBg: read(["--bg-inset", "--bg-elevated"], "rgba(13, 16, 23, 0.94)"),
      tipBorder: read(["--border-strong", "--border"], "#384256"),
      surface: read(["--bg-surface", "--panel"], "#151a23"),
      mono: read(["--font-mono", "--mono"], "Consolas, monospace"),
      sans: read(["--font-sans"], "system-ui, sans-serif"),
    };
  }

  _fmtX(v, isHover = false) {
    if (typeof this.opts.formatX === "function") return this.opts.formatX(v, isHover);
    if (this.opts.xPctMode) {
      return isHover ? `${Number(v).toFixed(1)}%` : `${Math.round(v)}%`;
    }
    return isHover ? fmtStepExact(v) : fmtStepAxis(v);
  }

  _fmtY(v, isHover = false) {
    if (typeof this.opts.formatY === "function") return this.opts.formatY(v, isHover);
    return fmtYDefault(v, isHover);
  }

  _computeBounds() {
    const nonNeg = this.opts.nonNegative !== false;
    const clip = Boolean(this.opts.clipOutliers);

    let xMin = Infinity, xMax = -Infinity;
    let yMin = Infinity, yMax = -Infinity;
    let clipMin = Infinity, clipMax = -Infinity;
    let totalPts = 0;
    let hasClip = false;

    const visit = (st) => {
      if (!st || !st.count) return;
      totalPts += st.count;
      if (st.xMin < xMin) xMin = st.xMin;
      if (st.xMax > xMax) xMax = st.xMax;
      if (st.yMin < yMin) yMin = st.yMin;
      if (st.yMax > yMax) yMax = st.yMax;
      if (st.count >= OUTLIER_MIN_POINTS && st.p2 != null && st.p98 != null) {
        hasClip = true;
        const low = st.tailMin != null ? Math.min(st.p2, st.tailMin) : st.p2;
        if (low < clipMin) clipMin = low;
        if (st.p98 > clipMax) clipMax = st.p98;
      } else {
        if (st.yMin < clipMin) clipMin = st.yMin;
        if (st.yMax > clipMax) clipMax = st.yMax;
      }
    };

    if (this.series) {
      for (let i = 0; i < this.series.length; i++) visit(this.series[i]);
    } else {
      visit(this._singleCache);
    }

    if (!Number.isFinite(xMin)) {
      return { xMin: 0, xMax: 1, yMin: 0, yMax: 1, totalPts: 0 };
    }

    if (this.opts.xPctMode) {
      xMin = 0;
      xMax = 100;
    } else {
      if (nonNeg && xMin < 0) xMin = 0;
      if (xMax <= xMin) {
        if (xMin === 0) {
          xMax = 1;
        } else {
          xMin = nonNeg ? Math.max(0, xMin - 1) : xMin - 1;
          xMax = xMax + 1;
        }
      }
    }

    let lo = yMin;
    let hi = yMax;
    if (clip && hasClip && Number.isFinite(clipMin) && Number.isFinite(clipMax) && clipMax > clipMin) {
      lo = clipMin;
      hi = clipMax;
    }

    const span = hi - lo;
    if (span <= 0) {
      const padVal = Math.max(Math.abs(lo) * 0.1, 1e-4);
      lo -= padVal;
      hi += padVal;
    } else {
      lo -= span * 0.06;
      hi += span * 0.08;
    }

    if (nonNeg && lo < 0) lo = 0;
    if (hi <= lo) hi = lo + 1;

    return { xMin, xMax, yMin: lo, yMax: hi, totalPts };
  }

  _geo() {
    if (!this.canvas || !this.ctx) return null;
    const cssW = this.canvas.clientWidth;
    const cssH = this.canvas.clientHeight;
    if (cssW <= 0 || cssH <= 0) return null;

    this._lastW = cssW;
    this._lastH = cssH;

    const dpr = window.devicePixelRatio || 1;
    const W = Math.max(1, Math.round(cssW * dpr));
    const H = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas.width !== W || this.canvas.height !== H) {
      this.canvas.width = W;
      this.canvas.height = H;
    }

    const theme = this._theme();
    const ctx = this.ctx;
    const bounds = this._computeBounds();
    const { xMin, xMax, yMin, yMax } = bounds;

    // 测量 Y 轴刻度宽度以动态决定左留白
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = `11px ${theme.mono}`;
    const yTickCount = 4;
    let maxYW = 0;
    const yTickVals = [];
    const yTickLabels = [];
    for (let i = 0; i <= yTickCount; i++) {
      const v = yMin + ((yMax - yMin) * i) / yTickCount;
      const lbl = this._fmtY(v, false);
      yTickVals.push(v);
      yTickLabels.push(lbl);
      const tw = ctx.measureText(lbl).width;
      if (tw > maxYW) maxYW = tw;
    }

    // 规划 X 轴刻度并动态计算右留白（确保 6 位步数右端永不裁切）
    const xTicks = buildXTicks(xMin, xMax, Boolean(this.opts.xPctMode), (v) => this._fmtX(v, false));
    let rightLabelW = 0;
    if (xTicks.length) {
      rightLabelW = ctx.measureText(xTicks[xTicks.length - 1].label).width;
    }

    const padL = Math.max(52, Math.min(Math.floor(cssW * 0.35), Math.ceil(maxYW) + 14));
    const padR = Math.max(14, Math.ceil(rightLabelW / 2) + 8);
    const padB = 22;

    // 多序列图例置于上方留白区（自动折行，绝不遮挡曲线）
    let legendItems = null;
    let padT = 10;
    if (this.series) {
      const visible = [];
      for (let i = 0; i < this.series.length; i++) {
        if (this.series[i].points.length > 0) visible.push(this.series[i]);
      }
      if (visible.length) {
        ctx.font = `11px ${theme.sans}`;
        const maxRight = Math.max(padL + 60, cssW - 10);
        legendItems = [];
        let lx = padL;
        let row = 0;
        const rowH = 17;
        for (let i = 0; i < visible.length; i++) {
          const s = visible[i];
          const textW = ctx.measureText(s.name).width;
          const itemW = 14 + textW + 14;
          if (lx > padL && lx + itemW > maxRight) {
            lx = padL;
            row += 1;
          }
          legendItems.push({ name: s.name, color: s.color, x: lx, y: 10 + row * rowH });
          lx += itemW;
        }
        padT = (row + 1) * rowH + 10;
      }
    }
    ctx.restore();

    const pad = { l: padL, r: padR, t: padT, b: padB };
    const w = Math.max(10, cssW - pad.l - pad.r);
    const h = Math.max(10, cssH - pad.t - pad.b);
    const xSpan = xMax - xMin || 1;
    const ySpan = yMax - yMin || 1;
    const X = (v) => pad.l + ((v - xMin) / xSpan) * w;
    const Y = (v) => pad.t + (1 - (v - yMin) / ySpan) * h;

    return {
      pad, w, h, cssW, cssH, dpr,
      xMin, xMax, yMin, yMax,
      yTickVals, yTickLabels, xTicks,
      legendItems, theme, X, Y,
    };
  }

  _drawAxes(g) {
    const ctx = this.ctx;
    const { pad, w, h, cssW, X, Y, yTickVals, yTickLabels, xTicks, theme } = g;
    ctx.font = `11px ${theme.mono}`;
    ctx.lineWidth = 1;

    // 横向网格 + Y 刻度
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i < yTickVals.length; i++) {
      const y = Math.round(Y(yTickVals[i])) + 0.5;
      ctx.strokeStyle = i === 0 ? theme.axis : theme.grid;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
      ctx.stroke();
      ctx.fillStyle = theme.tick;
      ctx.fillText(yTickLabels[i], pad.l - 7, y);
    }

    // X 刻度（真数据边界，动态防裁切与防碰撞）
    ctx.fillStyle = theme.tick;
    ctx.textBaseline = "top";
    const ty = pad.t + h + 5;
    let lastLeftLimit = Infinity;
    if (xTicks.length >= 2) {
      const lastTk = xTicks[xTicks.length - 1];
      const lastW = ctx.measureText(lastTk.label).width;
      const lastTx = Math.min(X(lastTk.v), cssW - 4 - lastW / 2);
      lastLeftLimit = lastTx - lastW / 2 - 8;
    }
    let prevRightEdge = -Infinity;
    for (let i = 0; i < xTicks.length; i++) {
      const tk = xTicks[i];
      const tw = ctx.measureText(tk.label).width;
      let tx = X(tk.v);
      let align = "center";
      if (i === 0 && tx - tw / 2 < pad.l - 2) {
        tx = pad.l;
        align = "left";
      } else if (i === xTicks.length - 1 && tx + tw / 2 > cssW - 4) {
        tx = cssW - 4;
        align = "right";
      }
      const leftEdge = align === "left" ? tx : (align === "right" ? tx - tw : tx - tw / 2);
      const rightEdge = leftEdge + tw;
      const isMiddle = i > 0 && i < xTicks.length - 1;
      if (isMiddle && (leftEdge < prevRightEdge + 8 || rightEdge > lastLeftLimit)) continue;
      if (i === xTicks.length - 1 && leftEdge < prevRightEdge + 4) continue;
      ctx.textAlign = align;
      ctx.fillText(tk.label, tx, ty);
      prevRightEdge = rightEdge;
    }
  }

  render() {
    if (!this.canvas || !this.ctx) return;
    const g = this._geo();
    if (!g) return;
    const ctx = this.ctx;
    ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
    ctx.clearRect(0, 0, g.cssW, g.cssH);

    if (!this._hasAnyPoints()) {
      ctx.fillStyle = g.theme.empty;
      ctx.font = `12px ${g.theme.sans}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(this.opts.emptyText || "暂无数据", g.cssW / 2, g.cssH / 2);
      return;
    }

    this._drawAxes(g);
    if (this.series) this._renderSeries(g);
    else this._renderSingle(g);
  }

  _renderSingle(g) {
    const ctx = this.ctx;
    const { pad, w, h, X, Y, theme } = g;
    const st = this._singleCache;
    if (!st || !st.drawRaw.length) return;

    const mainPts = st.drawSmooth || st.drawRaw;

    // 绘图区裁切（防止被 P2-P98 裁掉的极高尖峰溢出到标题或坐标轴外）
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, w, h);
    ctx.clip();

    // 轻柔渐变面积填充
    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + h);
    grad.addColorStop(0, hexToRgba(this.color, 0.16));
    grad.addColorStop(1, hexToRgba(this.color, 0));
    ctx.beginPath();
    for (let i = 0; i < mainPts.length; i++) {
      const px = X(mainPts[i].x);
      const py = Y(mainPts[i].y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.lineTo(X(mainPts[mainPts.length - 1].x), pad.t + h);
    ctx.lineTo(X(mainPts[0].x), pad.t + h);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // 开启平滑时：先绘淡色原始折线，再叠清晰平滑主线
    if (st.drawSmooth) {
      ctx.strokeStyle = hexToRgba(this.color, 0.25);
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < st.drawRaw.length; i++) {
        const px = X(st.drawRaw[i].x);
        const py = Y(st.drawRaw[i].y);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.8;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i < mainPts.length; i++) {
      const px = X(mainPts[i].x);
      const py = Y(mainPts[i].y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // 稀疏点标记（点数 <= 60 时）
    if (this.points.length <= 60) {
      ctx.fillStyle = this.color;
      for (let i = 0; i < this.points.length; i++) {
        const p = this.points[i];
        ctx.beginPath();
        ctx.arc(X(p.x), Y(p.y), 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();

    // hover：双十字准星 + 高亮点 + 精准数值胶囊
    if (this.hover >= 0 && this.hover < this.points.length) {
      const rawP = this.points[this.hover];
      const smP = st.smoothPoints ? st.smoothPoints[this.hover] : null;
      const showY = smP ? smP.y : rawP.y;
      const px = X(rawP.x);
      const py = Math.max(pad.t, Math.min(pad.t + h, Y(showY)));

      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(152, 163, 181, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + h);
      ctx.moveTo(pad.l, py);
      ctx.lineTo(pad.l + w, py);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = this.color;
      ctx.strokeStyle = theme.surface;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      const xStr = this._fmtX(rawP.x, true);
      const yStr = smP
        ? `${this._fmtY(smP.y, true)} (原 ${this._fmtY(rawP.y, true)})`
        : this._fmtY(rawP.y, true);
      const label = `${xStr} · ${yStr}`;
      ctx.font = `11px ${theme.mono}`;
      const tw = ctx.measureText(label).width;
      const boxW = tw + 14;
      const boxH = 20;
      const lx = Math.min(Math.max(px - boxW / 2, pad.l + 2), pad.l + w - boxW - 2);
      const ly = pad.t + 2;

      ctx.fillStyle = theme.tipBg;
      ctx.strokeStyle = theme.tipBorder;
      ctx.lineWidth = 1;
      roundRect(ctx, lx, ly, boxW, boxH, 5);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = theme.text;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx + boxW / 2, ly + boxH / 2);
    }
  }

  _renderSeries(g) {
    const ctx = this.ctx;
    const { pad, w, h, X, Y, legendItems, theme } = g;

    // 绘图区裁切绘制多条序列
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, w, h);
    ctx.clip();

    const visible = [];
    for (let i = 0; i < this.series.length; i++) {
      const s = this.series[i];
      if (!s.drawRaw.length) continue;
      visible.push(s);
      if (s.drawSmooth) {
        ctx.strokeStyle = hexToRgba(s.color, 0.18);
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let j = 0; j < s.drawRaw.length; j++) {
          const px = X(s.drawRaw[j].x);
          const py = Y(s.drawRaw[j].y);
          if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      const linePts = s.drawSmooth || s.drawRaw;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.8;
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (let j = 0; j < linePts.length; j++) {
        const px = X(linePts[j].x);
        const py = Y(linePts[j].y);
        if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.restore();

    // 顶部自动折行图例（位于 pad.t 上方留白区，绝不遮挡曲线）
    if (legendItems && legendItems.length) {
      ctx.font = `11px ${theme.sans}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      for (let i = 0; i < legendItems.length; i++) {
        const it = legendItems[i];
        ctx.fillStyle = it.color;
        ctx.fillRect(it.x, it.y - 2, 10, 4);
        ctx.fillStyle = theme.tick;
        ctx.fillText(it.name, it.x + 14, it.y);
      }
    }

    // hover：竖直准星 + 序列最近点（超出短跑范围显示 —）+ 浮层读数
    if (this.hoverX != null && visible.length) {
      const px = X(this.hoverX);
      if (px >= pad.l - 1 && px <= pad.l + w + 1) {
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(152, 163, 181, 0.5)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px, pad.t);
        ctx.lineTo(px, pad.t + h);
        ctx.stroke();
        ctx.restore();
      }

      const tol = (g.xMax - g.xMin) * 0.005;
      const rows = [];
      for (let i = 0; i < visible.length; i++) {
        const s = visible[i];
        const inRange = this.hoverX >= s.xMin - tol && this.hoverX <= s.xMax + tol;
        if (!inRange) {
          rows.push({ color: s.color, text: `${s.name}: —`, muted: true });
          continue;
        }
        const idx = binarySearchNearestX(s.points, this.hoverX);
        if (idx < 0) {
          rows.push({ color: s.color, text: `${s.name}: —`, muted: true });
          continue;
        }
        const rawP = s.points[idx];
        const smP = s.smoothPoints ? s.smoothPoints[idx] : null;
        const valY = smP ? smP.y : rawP.y;
        const stepNote = this.opts.xPctMode && rawP.rawX != null
          ? ` (step ${fmtStepExact(rawP.rawX)})`
          : "";
        rows.push({
          color: s.color,
          text: `${s.name}: ${this._fmtY(valY, true)}${stepNote}`,
          muted: false,
        });

        const dotX = X(rawP.x);
        const dotY = Y(valY);
        if (dotY >= pad.t - 2 && dotY <= pad.t + h + 2) {
          ctx.fillStyle = s.color;
          ctx.strokeStyle = theme.surface;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(dotX, dotY, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }

      if (rows.length) {
        const header = this.opts.xPctMode
          ? `进度 ${this._fmtX(this.hoverX, true)}`
          : `step ${this._fmtX(this.hoverX, true)}`;
        ctx.font = `11px ${theme.mono}`;
        let tw = ctx.measureText(header).width;
        for (let i = 0; i < rows.length; i++) {
          const rw = ctx.measureText(rows[i].text).width + 16;
          if (rw > tw) tw = rw;
        }
        const boxW = tw + 20;
        const lineH = 17;
        const boxH = 10 + lineH + rows.length * lineH + 4;
        let bx = px + 12;
        if (bx + boxW > pad.l + w - 2) bx = px - 12 - boxW;
        bx = Math.max(pad.l + 2, Math.min(pad.l + w - boxW - 2, bx));
        const by = pad.t + 4;

        ctx.fillStyle = theme.tipBg;
        ctx.strokeStyle = theme.tipBorder;
        ctx.lineWidth = 1;
        roundRect(ctx, bx, by, boxW, boxH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillStyle = theme.tick;
        ctx.fillText(header, bx + 10, by + 13);

        for (let i = 0; i < rows.length; i++) {
          const r = rows[i];
          const yy = by + 13 + (i + 1) * lineH;
          ctx.fillStyle = r.color;
          ctx.fillRect(bx + 10, yy - 2, 8, 3);
          ctx.fillStyle = r.muted ? theme.empty : theme.text;
          ctx.fillText(r.text, bx + 24, yy);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 纯工具函数（全循环实现，严禁对大数组使用 spread / Math.min(...arr)）
// ---------------------------------------------------------------------------

function cleanPoints(points) {
  if (!Array.isArray(points) || !points.length) return [];
  const out = [];
  let sorted = true;
  let prevX = -Infinity;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (!p) continue;
    const x = p.x;
    const y = p.y;
    if (typeof x === "number" && typeof y === "number" && Number.isFinite(x) && Number.isFinite(y)) {
      if (x < prevX) sorted = false;
      prevX = x;
      out.push({ x, y, rawX: p.rawX != null ? p.rawX : x });
    }
  }
  if (!sorted && out.length > 1) {
    out.sort((a, b) => a.x - b.x);
  }
  return out;
}

function clampSmooth(v) {
  if (typeof v !== "number" || !Number.isFinite(v) || v <= 0) return 0;
  return Math.min(0.995, v);
}

function computeEMA(pts, alpha) {
  const n = pts.length;
  if (!n || alpha <= 0) return null;
  const out = new Array(n);
  let ema = pts[0].y;
  out[0] = { x: pts[0].x, y: ema, rawX: pts[0].rawX };
  const oneMinus = 1 - alpha;
  for (let i = 1; i < n; i++) {
    ema = alpha * ema + oneMinus * pts[i].y;
    out[i] = { x: pts[i].x, y: ema, rawX: pts[i].rawX };
  }
  return out;
}

function downsampleMinMax(pts, maxPoints = MAX_DRAW_POINTS) {
  const n = pts.length;
  if (n <= maxPoints) return pts;
  const out = [pts[0]];
  const middle = n - 2;
  const buckets = Math.max(1, Math.floor((maxPoints - 2) / 2));
  for (let b = 0; b < buckets; b++) {
    const start = 1 + Math.floor((b * middle) / buckets);
    const end = 1 + Math.floor(((b + 1) * middle) / buckets);
    if (start >= end) continue;
    let minIdx = start;
    let maxIdx = start;
    let minY = pts[start].y;
    let maxY = pts[start].y;
    for (let i = start + 1; i < end; i++) {
      const y = pts[i].y;
      if (y < minY) { minY = y; minIdx = i; }
      if (y > maxY) { maxY = y; maxIdx = i; }
    }
    if (minIdx === maxIdx) {
      out.push(pts[minIdx]);
    } else if (minIdx < maxIdx) {
      out.push(pts[minIdx], pts[maxIdx]);
    } else {
      out.push(pts[maxIdx], pts[minIdx]);
    }
  }
  out.push(pts[n - 1]);
  return out;
}

function buildSeriesStats(pts, alpha) {
  const n = pts.length;
  if (!n) {
    return {
      count: 0,
      xMin: Infinity, xMax: -Infinity,
      yMin: Infinity, yMax: -Infinity,
      p2: null, p98: null, tailMin: null,
      smoothPoints: null,
      drawRaw: [], drawSmooth: null,
    };
  }
  let xMin = pts[0].x;
  let xMax = pts[n - 1].x;
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = pts[i].x;
    const y = pts[i].y;
    if (x < xMin) xMin = x;
    if (x > xMax) xMax = x;
    if (y < yMin) yMin = y;
    if (y > yMax) yMax = y;
  }

  let p2 = null;
  let p98 = null;
  if (n >= OUTLIER_MIN_POINTS) {
    const sampleLen = Math.min(n, QUANTILE_SAMPLE);
    const vals = new Float64Array(sampleLen);
    const stride = sampleLen === n ? 1 : n / sampleLen;
    for (let i = 0; i < sampleLen; i++) {
      const idx = sampleLen === n ? i : Math.min(n - 1, Math.floor(i * stride));
      vals[i] = pts[idx].y;
    }
    vals.sort();
    p2 = vals[Math.floor(0.02 * (sampleLen - 1))];
    p98 = vals[Math.ceil(0.98 * (sampleLen - 1))];
  }

  const smoothPoints = alpha > 0 && n >= 2 ? computeEMA(pts, alpha) : null;
  // 保留真实收敛低点（如 30 万步 WSD cooldown 末端从 3.1 降至 2.68），
  // 确保「去尖峰纵轴」只滤除异常尖峰/单步掉零，绝不裁切真实收敛尾部
  let tailMin = null;
  if (n >= OUTLIER_MIN_POINTS) {
    // 1) 参考低延迟平滑线（alpha<=0.85）的全局最小：滤除单步掉零毛刺，同时紧跟真实收敛低谷
    let refMin = Infinity;
    if (n < 200) {
      // 稀疏曲线（如 bpb 评估点）：直接使用真实最小值，永不裁切最佳评估值
      refMin = yMin;
    } else {
      const refAlpha = 0.85;
      let refEma = pts[0].y;
      refMin = refEma;
      const oneMinus = 1 - refAlpha;
      for (let i = 1; i < n; i++) {
        refEma = refAlpha * refEma + oneMinus * pts[i].y;
        if (refEma < refMin) refMin = refEma;
      }
      // 若用户平滑线存在，同样纳入其最小值
      if (smoothPoints) {
        for (let i = 0; i < n; i++) {
          if (smoothPoints[i].y < refMin) refMin = smoothPoints[i].y;
        }
      }
    }
    // 2) 末段小窗口（最后 16 点均值）与末点值（排除相对 P2 骤降 >50% 的掉零毛刺）
    const winLen = Math.min(16, n);
    let tailSum = 0;
    for (let i = n - winLen; i < n; i++) tailSum += pts[i].y;
    const tailMean = tailSum / winLen;

    tailMin = Math.min(refMin, tailMean);
    const lastY = pts[n - 1].y;
    if (p2 == null || p2 <= 0 || lastY >= p2 * 0.5) {
      if (lastY < tailMin) tailMin = lastY;
    }
  }

  const drawRaw = downsampleMinMax(pts, MAX_DRAW_POINTS);
  const drawSmooth = smoothPoints ? downsampleMinMax(smoothPoints, MAX_DRAW_POINTS) : null;

  return {
    count: n,
    xMin, xMax, yMin, yMax,
    p2, p98, tailMin,
    smoothPoints,
    drawRaw, drawSmooth,
  };
}

function binarySearchNearestX(pts, targetX) {
  const n = pts.length;
  if (!n) return -1;
  if (targetX <= pts[0].x) return 0;
  if (targetX >= pts[n - 1].x) return n - 1;
  let lo = 0;
  let hi = n - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const mx = pts[mid].x;
    if (mx === targetX) return mid;
    if (mx < targetX) lo = mid + 1;
    else hi = mid - 1;
  }
  const dLo = Math.abs(pts[lo].x - targetX);
  const dHi = Math.abs(pts[hi].x - targetX);
  return dLo < dHi ? lo : hi;
}

function buildXTicks(xMin, xMax, pctMode, fmtFn) {
  if (pctMode) {
    return [0, 25, 50, 75, 100].map((v) => ({ v, label: fmtFn(v) }));
  }
  const span = xMax - xMin;
  const rawVals = span <= 2
    ? [xMin, xMax]
    : [xMin, xMin + span * 0.25, xMin + span * 0.5, xMin + span * 0.75, xMax];
  const out = [];
  let prevInt = null;
  for (let i = 0; i < rawVals.length; i++) {
    const isEdge = i === 0 || i === rawVals.length - 1;
    const v = isEdge ? rawVals[i] : Math.round(rawVals[i]);
    const iv = Math.round(v);
    if (!isEdge && iv === prevInt) continue;
    if (i === rawVals.length - 1 && out.length && iv === Math.round(out[out.length - 1].v)) {
      continue;
    }
    prevInt = iv;
    out.push({ v: iv, label: fmtFn(iv) });
  }
  return out;
}

function fmtStepExact(v) {
  if (!Number.isFinite(v)) return "—";
  return Math.round(v).toLocaleString("en-US");
}

function fmtStepAxis(v) {
  if (!Number.isFinite(v)) return "—";
  const iv = Math.round(v);
  const a = Math.abs(iv);
  if (a >= 1e6) return `${(iv / 1e6).toFixed(1)}M`;
  return String(iv);
}

function fmtYDefault(v, isHover = false) {
  if (!Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return isHover ? Math.round(v).toLocaleString("en-US") : `${(v / 1e3).toFixed(1)}k`;
  if (a >= 100) return isHover ? v.toFixed(1) : v.toFixed(0);
  if (a >= 1) return isHover ? v.toFixed(4) : v.toFixed(3);
  if (a >= 0.01) return v.toFixed(4);
  return v.toExponential(2);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function hexToRgba(hex, alpha) {
  const raw = String(hex || "").trim();
  if (raw.startsWith("rgb")) {
    const m = raw.match(/\d+/g);
    if (m && m.length >= 3) return `rgba(${m[0]}, ${m[1]}, ${m[2]}, ${alpha})`;
  }
  let h = raw.replace("#", "");
  if (h.length === 3) {
    h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  }
  const n = parseInt(h, 16);
  if (!Number.isFinite(n)) return `rgba(76, 194, 255, ${alpha})`;
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
