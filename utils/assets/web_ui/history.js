// 从列表实际顺序选择相邻手，在线对局和离线棋谱可各自决定顺排或倒排。
export function bindHistory(list, select) {
  const current = () => list.querySelector('[aria-current="step"]');
  function choose(row) {
    if (row && row !== current()) select(Number(row.dataset.ply));
  }

  list.addEventListener("click", (event) => choose(event.target.closest("button[data-ply]")));
  list.addEventListener("keydown", (event) => {
    const active = current();
    if (!active) return;
    const targets = {
      ArrowUp: active.previousElementSibling,
      ArrowDown: active.nextElementSibling,
      Home: list.firstElementChild,
      End: list.lastElementChild,
    };
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    choose(targets[event.key]);
  });

  let wheel = 0;
  list.addEventListener(
    "wheel",
    (event) => {
      if (event.ctrlKey || !event.deltaY || list.childElementCount < 2) return;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? list.clientHeight : 1;
      const delta = event.deltaY * unit;
      if (Math.sign(delta) !== Math.sign(wheel)) wheel = 0;
      wheel += delta;
      event.preventDefault();
      if (Math.abs(wheel) >= 40) {
        const active = current();
        choose(wheel > 0 ? active?.nextElementSibling : active?.previousElementSibling);
        wheel = 0;
      }
    },
    { passive: false },
  );
}
