import { bindHistory } from "./history.js";

export const el = (id) => document.getElementById(id);
const percent = (n) => (100 * n).toFixed(1) + "%";
export const policyPercent = (n) => (n > 0 && n < 0.0005 ? "<0.1%" : percent(n));
export function span(value, className = "") {
  const node = document.createElement("span");
  node.className = className;
  node.textContent = value;
  return node;
}

export function error(message = "") {
  el("error").hidden = !message;
  el("error").textContent = message;
}

// 局面操作传 JSON，权重文件直接发送给本机工作台。
export async function request(path, body) {
  const options = {};
  if (body !== undefined) {
    const file = body instanceof File;
    options.method = "POST";
    options.headers = { "Content-Type": file ? "application/octet-stream" : "application/json" };
    options.body = file ? body : JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "请求失败（" + response.status + "）");
  }
  return payload;
}

export function bindModelPicker(onLoad) {
  const button = el("load-model");
  const input = el("model-file");
  const ruleset = document.documentElement.dataset.ruleset + "-v1";
  button.disabled = false;
  button.onclick = () => input.click();
  input.onchange = async () => {
    const file = input.files[0];
    if (!file) return;
    input.value = "";
    button.disabled = true;
    button.textContent = "正在载入…";
    error();
    try {
      const query = new URLSearchParams({ name: file.name });
      const model = await request("/api/models/" + ruleset + "?" + query, file);
      await onLoad(model);
    } catch (exception) {
      error(exception.message);
    } finally {
      button.textContent = "选择模型";
      button.disabled = false;
    }
  };
}

export function showValue(title, values, score = null) {
  el("value-box").hidden = !values && score == null;
  el("value-title").textContent = title;
  el("value-score").textContent = values
    ? percent(values[0])
    : score == null
      ? ""
      : score.toFixed(2);
  el("value-bar").hidden = el("value-labels").hidden = !values;
  if (!values) return;
  el("value-labels").replaceChildren(
    ...values.map((p, i) => span(["胜", "和", "负"][i] + " " + percent(p))),
  );
  [...el("value-bar").children].forEach((bar, i) => {
    bar.style.width = percent(values[i]);
  });
}

export function candidateButton(label, probability) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "policy-move";
  button.style.setProperty("--mass", percent(probability));
  button.append(span(label), span(policyPercent(probability), "numbers"));
  return button;
}

// 勾选状态和显示条数由控件自身保存；每种玩法只负责重绘或请求所需分析。
export function bindCandidateOverlay(initiallyVisible, onToggle, onCount) {
  const toggle = el("move-overlay");
  const count = el("move-count");
  toggle.checked = initiallyVisible;
  el("move-count-option").hidden = !initiallyVisible;
  toggle.onchange = () => {
    el("move-count-option").hidden = !toggle.checked;
    onToggle(toggle.checked);
  };
  count.oninput = () => {
    el("move-count-value").value = count.value + " 条";
    onCount();
  };
}

export function showCandidates(buttons) {
  el("policy-moves").replaceChildren(...buttons.slice(0, 4));
  el("extra-moves").replaceChildren(...buttons.slice(4));
  el("more-moves").hidden = buttons.length <= 4;
}

// 列表从新到旧。仅当棋谱内容变化时重建行，回看时保留键盘焦点和滚动位置。
export function moveHistory(select) {
  const list = el("history");
  let record;
  bindHistory(list, select);

  return (key, length, ply, describe) => {
    const focused = list.contains(document.activeElement);
    if (key !== record) {
      const rows = [];
      for (let i = length; i >= 0; i--) {
        const row = document.createElement("button");
        row.type = "button";
        row.dataset.ply = i;
        const [label, detail] = describe(i);
        row.append(span(String(i), "muted numbers"), span(label), span(detail || "", "muted"));
        rows.push(row);
      }
      list.replaceChildren(...rows);
      record = key;
    }
    el("position").textContent = "第 " + ply + " / " + length + " 步";
    const active = list.children[length - ply];
    list.querySelector("[aria-current]")?.removeAttribute("aria-current");
    active.setAttribute("aria-current", "step");
    if (focused) active.focus({ preventScroll: true });
    const box = list.getBoundingClientRect(),
      item = active.getBoundingClientRect();
    if (item.top < box.top) list.scrollTop += item.top - box.top;
    if (item.bottom > box.bottom) list.scrollTop += item.bottom - box.bottom;
  };
}
