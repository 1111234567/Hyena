// 推送流：每客户端一条消息序列（SSE 下行长流）。
// 协议：消息 payload 带 id（per-客户端单调递增）；客户端只维护一个数字 last
//（已收最大 id）——跳号（id > last+1）时丢弃本条并 POST /api/stream/resync
//（带 last）请求服务端重发缺口；重复（id <= last）丢弃；心跳（ping）不编号。
// 帧模型：snapshot（域快照）/ update（域更新）/ rebuild（全量重建标记）/
//         run-static / run-files / run-metrics / run-log / run-sample / ping。
// 命令仍走 REST——本流只负责下行推送。

const RETRY_DELAYS = [1000, 2000, 5000];      // 重连退避序列（上限 5s）

let onFrame = () => {};
let onStatus = () => {};
let retryIdx = 0;
let everConnected = false;
let connSeq = 0;                              // 连接代际（防止旧连接的退避重连叠加）

// 客户端标识与序列位置：内存态——页面刷新即新客户端（从零重建）。
const clientId = makeClientId();
let last = 0;
let resyncInFlight = false;                   // 缺口上报去抖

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
  for (const line of block.split("\n")) {
    if (line.startsWith("event: ")) event = line.slice(7);
    else if (line.startsWith("data: ")) data = line.slice(6);
  }
  if (data == null) return;
  if (event === "ping") return;              // 心跳：仅保活，不参与序列
  let obj;
  try { obj = JSON.parse(data); } catch { return; }
  if (typeof obj.id === "number") {
    if (obj.id <= last) return;              // 已收（重发重叠 / 重复帧）：丢弃
    if (obj.id > last + 1) {                 // 跳号：丢弃本条 + 请求重发缺口
      requestResync();
      return;
    }
    last = obj.id;                           // 连续：推进
  }
  onFrame(event, obj);
}

/** 缺口上报（去抖：同刻只发一个请求；失败静默——等重连对账）。 */
async function requestResync() {
  if (resyncInFlight) return;
  resyncInFlight = true;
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
