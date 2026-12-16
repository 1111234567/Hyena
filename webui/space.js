// 全局缓存空间：六域 + run 详情缓存（数据与显示分离——视图只从空间渲染）。
// 数据来源：连接建立（snapshot 帧 → 全域替换）+ 推送帧（域级替换 / 详情追加）；
// 切页与切换 run 只从空间读取，不重新请求。

const DOMAINS = ["activity", "runs", "overview", "queue", "gpu", "monitor"];

const domains = {};
const details = new Map();                     // run -> 详情缓存（结构见 newDetail）
const listeners = new Map();                   // domain -> Set<fn>

/** 域级替换（帧到达入口）并通知订阅者。 */
export function setDomain(name, data) {
  domains[name] = data;
  emit(name);
}

/** 读取域数据（未到达时 undefined）。 */
export function getDomain(name) {
  return domains[name];
}

/** 判断该域是否已抵达（区分「尚未收到快照」与「空数组 / 空对象」）。 */
export function hasDomain(name) {
  return Object.prototype.hasOwnProperty.call(domains, name)
    && domains[name] !== undefined;
}

/** 订阅域变化（fn 立即幂等——重渲全从空间读）。 */
export function onDomain(name, fn) {
  if (!listeners.has(name)) listeners.set(name, new Set());
  listeners.get(name).add(fn);
}

/** 快照帧应用（连接建立时的全域替换：先原子写入全部域，再统一派发订阅者）。 */
export function applyDomains(map) {
  const keys = Object.keys(map || {});
  for (const name of keys) {
    domains[name] = map[name];
  }
  for (const name of keys) {
    emit(name);
  }
}

function emit(name) {
  const set = listeners.get(name);
  if (!set) return;
  for (const fn of [...set]) {
    try { fn(domains[name]); } catch (e) { console.error("[space]", e); }
  }
}

// ---------------------------------------------------------------------------
// run 详情缓存（打开过的 run：首拉填充 / 推送帧追加；切回零请求）
// ---------------------------------------------------------------------------

/** 详情缓存结构（每个 run 一份）。 */
function newDetail(run) {
  return {
    run,
    ready: false,          // 冷首拉是否完成（运行中数据由推送流入，恒 false）
    metrics: [], steps: [], evals: [],
    offset: null, mtime: null,
    static: {},            // config / env / intent
    low: {},               // checkpoints / samples / files / manualLog
    sample: null,          // 最新样本文本（{name, text}）
    logs: { stdout: [], launch: [] },   // 日志行缓冲（尾部窗口）
    logOffsets: { stdout: null, launch: null },   // 日志增量段位置（防重）
  };
}

/** 读取详情缓存（不存在时 null）。 */
export function getDetail(run) {
  return details.get(run) || null;
}

/** 取或建详情缓存。 */
export function ensureDetail(run) {
  let d = details.get(run);
  if (!d) { d = newDetail(run); details.set(run, d); }
  return d;
}

/** 丢弃详情缓存（冷 run 关闭 / run 被删除时）。 */
export function dropDetail(run) {
  details.delete(run);
}

/** 全量重建（服务端 rebuild 标记）：清全部详情缓存（域由随后快照替换）。 */
export function resetAll() {
  details.clear();
}
