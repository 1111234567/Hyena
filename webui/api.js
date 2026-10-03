// fetch 封装：统一 JSON 请求与错误消息提取（后端错误形如 {"error": "..."}）。

async function errText(r) {
  let msg = `HTTP ${r.status}`;
  try {
    const obj = await r.json();
    if (obj && typeof obj.error === "string") msg = obj.error;
  } catch { /* 响应体非 JSON：保留状态码 */ }
  return msg;
}

export async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await errText(r));
  return r.json();
}

export async function postJSON(url, body = null) {
  const r = await fetch(url, {
    method: "POST",
    headers: body == null ? {} : { "Content-Type": "application/json" },
    body: body == null ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await errText(r));
  return r.json();
}

export async function putJSON(url, body) {
  const r = await fetch(url, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await errText(r));
  return r.json();
}

export async function delJSON(url) {
  const r = await fetch(url, { method: "DELETE" });
  if (!r.ok) throw new Error(await errText(r));
  return r.json();
}

// 流式请求：POST 后逐行读取 NDJSON 响应（每行一个 JSON 对象交 onLine 回调）。
export async function postStream(url, body, onLine) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
  if (!r.ok) throw new Error(await errText(r));
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (line) onLine(JSON.parse(line));
    }
  }
  const tail = (buf + decoder.decode()).trim();
  if (tail) onLine(JSON.parse(tail));
}
