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
