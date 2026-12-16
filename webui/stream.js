// 推送流：每客户端一条消息序列（SSE 下行长流）。
// 协议：消息 payload 带 id（per-客户端单调递增）；客户端维护 last（已收最大 id）——
// 跳号（id > last+1）时丢弃本条并 POST /api/stream/resync 请求服务端重发缺口；
// 重复（id <= last）丢弃；心跳（ping）不编号。
// 重连与重建容错：
// - 服务端重启或 30 分钟会话清理后会从 id=1 重发 snapshot：识别为新会话首帧，
//   重置 last=obj.id 并先通知 app.js rebuild 再交付 snapshot（杜绝假在线卡死）；
// - rebuild 帧允许跳号/新会话重置序号（杜绝 rebuild 被跳号拦截导致 resync 死循环）。
// 命令仍走 REST——本流只负责下行推送。

const RETRY_DELAYS = [1000, 2000, 5000];      // 重连退避序列（上限 5s）
const RESYNC_COOLDOWN_MS = 1000;              // 缺口上报最小间隔（防高频突发刷屏）

let onFrame = () => {};
let onStatus = () => {};
let retryIdx = 0;
let everConnected = false;
let connSeq = 0;                              // 连接代际（防止旧连接的退避重连叠加）

// 客户端标识与序列位置：内存态——页面刷新即新客户端（从零重建）。
const clientId = makeClientId();
let last = 0;
let resyncInFlight = false;                   // 缺口上报去抖
let lastResyncAt = 0;

function makeClientId() {
  const arr = new Uint8Array(8);
  crypto.getRandomValues(arr);
  return Array.from(arr, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** 启动推送连接循环（onFrame(event, data) / onStatus(status, meta)）。 */
export function initStream(options) {
  onFrame = (options && options.onFrame) || onFrame;
  onStatus = (options && options.onStatus) || onStatus;
  void connect();
}

async function connect() {
  const seq = ++connSeq;
  onStatus(everConnected ? "reconnecting" : "connecting");
  let resp;
  try {
    resp = await fetch(`/api/stream?client=${clientId}&last=${last}`,
                       { headers: { "Accept": "text/event-stream" } });
    if (!resp.ok || !resp.body) throw new Error("HTTP " + resp.status);
  } catch {
    scheduleRetry(seq);
    return;
  }
  const reconnect = everConnected;            // 本次连接前是否曾经连过（重连校正用）
  everConnected = true;
  retryIdx = 0;
  lastResyncAt = 0;
  onStatus("connected", { reconnect });

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        dispatch(buf.slice(0, idx));
        buf = buf.slice(idx + 2);
      }
    }
  } catch { /* 读中断：走重连 */ }
  scheduleRetry(seq);
}

/** 解析一条 SSE 帧块（event / data 行；空块忽略）。 */
function dispatch(block) {
  let event = "message";
  let data = null;
  for (const rawLine of block.split("\n")) {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line.startsWith("event: ")) event = line.slice(7);
    else if (line.startsWith("data: ")) data = line.slice(6);
  }
  if (data == null) return;
  if (event === "ping") return;              // 心跳：仅保活，不参与序列
  let obj;
  try { obj = JSON.parse(data); } catch { return; }

  const hasId = typeof obj.id === "number";

  // 1) rebuild 帧：可能跳号（缺口超窗时服务端发 rebuild）或以 id=1 开启新会话，
  //    绝不可被跳号检查拦截造成 resync 死循环。
  if (event === "rebuild") {
    if (hasId) {
      if (obj.id <= last && obj.id !== 1) return;   // 已消费过的重复 rebuild：忽略
      last = obj.id;
      lastResyncAt = 0;
    }
    onFrame(event, obj);
    return;
  }

  // 2) 新会话首帧兜底：服务端重启或 30 分钟会话过期后创建新 _Client 从 id=1 发 snapshot，
  //    此时客户端仍有旧 last > 0；重置 last 并先触发 rebuild 清缓存，再应用 snapshot。
  if (event === "snapshot" && hasId && obj.id === 1 && last > 0) {
    last = obj.id;
    lastResyncAt = 0;
    onFrame("rebuild", { reason: "session-reset", id: obj.id });
    onFrame(event, obj);
    return;
  }

  // 3) 常规序列帧：去重与跳号补传。
  if (hasId) {
    if (obj.id <= last) return;              // 已收（重发重叠 / 重复帧）：丢弃
    if (obj.id > last + 1) {                 // 跳号：丢弃本条 + 请求重发缺口
      requestResync();
      return;
    }
    last = obj.id;                           // 连续：推进
    lastResyncAt = 0;
  }
  onFrame(event, obj);
}

/** 缺口上报（去抖 + 短冷却：同刻只发一个请求；失败静默——等重连对账）。 */
async function requestResync() {
  const now = Date.now();
  if (resyncInFlight || now - lastResyncAt < RESYNC_COOLDOWN_MS) return;
  resyncInFlight = true;
  lastResyncAt = now;
  try {
    await fetch("/api/stream/resync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ client: clientId, last }),
    });
  } catch { /* 发送失败：建连参数携带 last，重连时对账 */ }
  finally { resyncInFlight = false; }
}

function scheduleRetry(seq) {
  if (seq !== connSeq) return;               // 已被更新的连接取代：不重连
  const delay = RETRY_DELAYS[Math.min(retryIdx, RETRY_DELAYS.length - 1)];
  retryIdx += 1;
  onStatus("reconnecting");
  setTimeout(() => void connect(), delay);
}
