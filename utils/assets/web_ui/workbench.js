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

export async function openLiveGame(path, options, previous, current) {
  const settings = JSON.stringify(options);
  // 预览本身就是裁判的第零步。同一盘尚未落子且配置相同时，直接在这盘棋上开始。
  if (previous && previous.state === current && previous.settings === settings) return previous;

  const state = await request(
    path,
    previous ? { ...options, opening_id: previous.state.id } : options,
  );
  const pieces = state.perspectives
    ? state.perspectives.map((seat) => seat.kinds)
    : state.cells.map((cell) => [cell.owner, cell.face]);
  const setup = JSON.stringify(pieces);
  // 早期服务会忽略 opening_id；保留当前棋局，避免把新抽出的阵误作原阵。
  if (previous && setup !== previous.setup)
    throw new Error("当前服务未沿用原布阵。请重启工作台服务后刷新页面。");
  return { state, settings, setup };
}

export function bindModelPicker(models, onLoad) {
  const button = el("load-model");
  const input = el("model-file");
  const ruleset = document.documentElement.dataset.ruleset + "-v1";
  const list = el("loaded-models");
  function listModel({ id, label }) {
    if (id === "strong" || id === "random") return;
    const item = document.createElement("li");
    item.textContent = label;
    list.append(item);
    list.hidden = false;
  }
  models.forEach(listModel);
  button.disabled = false;
  button.onclick = () => input.click();
  input.onchange = async () => {
    const files = [...input.files];
    if (!files.length) return;
    input.value = "";
    button.disabled = true;
    button.textContent = "正在载入…";
    try {
      for (const file of files) {
        try {
          const query = new URLSearchParams({ name: file.name });
          if (ruleset === "two-dark-v1" && el("two-coordinate-format").value)
            query.set("coordinate_format", el("two-coordinate-format").value);
          const model = await request("/api/models/" + ruleset + "?" + query, file);
          listModel(model);
          onLoad(model);
        } catch (exception) {
          // 单个文件不适用时，继续载入同批的其他模型。
          console.warn(file.name, exception);
        }
      }
    } finally {
      button.textContent = "添加模型";
      button.disabled = false;
    }
  };
}

export function showValue(values, score = null) {
  el("value-box").hidden = !values && score == null;
  el("value-title").textContent = values ? "本方胜率" : "局面评分";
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

export function candidateRow(label, probability, preview) {
  const row = document.createElement("div");
  row.className = "policy-move";
  row.style.setProperty("--mass", percent(probability));
  row.append(span(label), span(policyPercent(probability), "numbers"));
  row.onpointerenter = (event) => {
    if (event.pointerType !== "touch") preview(true);
  };
  row.onpointerleave = () => preview(false);
  return row;
}

// 勾选状态和显示条数由控件自身保存；每种玩法只负责重绘或请求所需分析。
export function bindCandidateOverlay(onToggle, onCount) {
  const toggle = el("move-overlay");
  const count = el("move-count");
  toggle.checked = true;
  toggle.onchange = () => {
    onToggle(toggle.checked);
  };
  count.oninput = () => {
    el("move-count-value").value = count.value + " 条";
    showCandidates();
    onCount();
  };
}

let candidateRows = [];
export function showCandidates(buttons = candidateRows) {
  candidateRows = buttons;
  el("policy-moves").replaceChildren(...buttons.slice(0, el("move-count").valueAsNumber));
}

export function playerSettings(names, models) {
  const options = [
    { id: "human", label: "真人" },
    { id: "strong", label: "强启发式" },
    { id: "random", label: "随机策略" },
    ...models.filter((model) => !["strong", "random"].includes(model.id)),
  ];
  const fields = names.map((name, i) => {
    const row = document.createElement("label");
    row.className = "player-setting";
    const select = document.createElement("select");
    select.setAttribute("aria-label", name + "方执棋");
    for (const model of options) select.add(new Option(model.label, model.id));
    select.value = i === 0 ? "human" : (models[0]?.id ?? "strong");
    row.append(span(name), select);
    el("players").append(row);
    return select;
  });
  return {
    values: () =>
      fields.map(({ value }) =>
        value === "human" ? { human: true, model: null } : { human: false, model: value },
      ),
    add(model) {
      for (const select of fields) select.add(new Option(model.label, model.id));
    },
  };
}

// 拖过阈值才接管指针；普通点选、键盘点击仍走原来的处理路径。
export function bindPieceDrag(canStart, select, drop) {
  const board = el("board");
  let drag,
    ghost,
    swallowClick = false;
  function finish() {
    ghost?.remove();
    ghost = null;
    if (drag && board.hasPointerCapture(drag.id)) board.releasePointerCapture(drag.id);
    drag = null;
  }
  board.addEventListener("pointerdown", (event) => {
    const cell = event.target.closest(".cell");
    if (!event.isPrimary || event.button !== 0 || !cell || !canStart(+cell.dataset.position))
      return;
    drag = {
      id: event.pointerId,
      src: +cell.dataset.position,
      x: event.clientX,
      y: event.clientY,
      cell,
    };
  });
  board.addEventListener("pointermove", (event) => {
    if (!drag || drag.id !== event.pointerId) return;
    if (!ghost) {
      if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) return;
      const box = drag.cell.getBoundingClientRect();
      ghost = drag.cell.cloneNode(true);
      ghost.classList.add("drag-piece");
      ghost.setAttribute("aria-hidden", "true");
      ghost.style.width = box.width + "px";
      ghost.style.height = box.height + "px";
      ghost.style.fontSize = getComputedStyle(drag.cell).fontSize;
      document.body.append(ghost);
      board.setPointerCapture(drag.id);
      select(drag.src);
    }
    ghost.style.left = event.clientX + "px";
    ghost.style.top = event.clientY + "px";
    event.preventDefault();
  });
  board.addEventListener("pointerup", (event) => {
    if (!drag || drag.id !== event.pointerId) return;
    const { src } = drag;
    const dest = document.elementFromPoint(event.clientX, event.clientY)?.closest(".cell");
    const moved = Boolean(ghost);
    finish();
    if (!moved) return;
    swallowClick = true;
    setTimeout(() => {
      swallowClick = false;
    }, 0);
    if (dest && board.contains(dest) && src !== +dest.dataset.position)
      drop(src, +dest.dataset.position);
  });
  board.addEventListener("pointercancel", finish);
  board.addEventListener("pointerleave", () => {
    if (!ghost) finish();
  });
  board.addEventListener(
    "click",
    (event) => {
      if (swallowClick) {
        event.preventDefault();
        event.stopImmediatePropagation();
      }
    },
    true,
  );
}

// 列表从新到旧。仅当棋谱内容变化时重建行，回看时保留键盘焦点和滚动位置。
export function moveHistory(select) {
  const list = el("history");
  let record, lastView, interactive;
  bindHistory(list, select, () => interactive);

  return (key, length, ply, view, canSeek, describe) => {
    const focused = list.contains(document.activeElement);
    if (key !== record || lastView !== view || interactive !== canSeek) {
      interactive = canSeek;
      lastView = view;
      const rows = [];
      for (let i = length; i >= 0; i--) {
        const row = document.createElement(interactive ? "button" : "div");
        if (interactive) row.type = "button";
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
    if (focused && interactive) active.focus({ preventScroll: true });
    const box = list.getBoundingClientRect(),
      item = active.getBoundingClientRect();
    if (item.top < box.top) list.scrollTop += item.top - box.top;
    if (item.bottom > box.bottom) list.scrollTop += item.bottom - box.bottom;
  };
}
