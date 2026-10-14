// 推送流：SSE 下行长流（连接 / 帧解析 / 退避重连 / 状态通知）。
// 帧模型：snapshot（连接建立——全域快照）/ update（域更新）/ run-*（详情增量）/ ping。
// 命令仍走 REST——本流只负责下行推送。

const RETRY_DELAYS = [1000, 2000, 5000];      // 重连退避序列（上限 5s）

let onFrame = () => {};
let onStatus = () => {};
let retryIdx = 0;
let everConnected = false;

/** 启动推送连接循环（onFrame(event, data) / onStatus(status, meta)）。 */
export function initStream(options) {
  onFrame = (options && options.onFrame) || onFrame;
  onStatus = (options && options.onStatus) || onStatus;
  void connect();
}

async function connect() {
  onStatus(everConnected ? "reconnecting" : "connecting");
  let resp;
  try {
    resp = await fetch("/api/stream", { headers: { "Accept": "text/event-stream" } });
    if (!resp.ok || !resp.body) throw new Error("HTTP " + resp.status);
  } catch {
    scheduleRetry();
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
  scheduleRetry();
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
  if (event === "ping") return;              // 心跳：仅保活，不上抛
  let obj;
  try { obj = JSON.parse(data); } catch { return; }
  onFrame(event, obj);
}

function scheduleRetry() {
  const delay = RETRY_DELAYS[Math.min(retryIdx, RETRY_DELAYS.length - 1)];
  retryIdx += 1;
  onStatus("reconnecting");
  setTimeout(() => void connect(), delay);
}
