import assert from "node:assert/strict";
import test from "node:test";
import { openLiveGame } from "../utils/assets/web_ui/workbench.js";

for (const [path, pieces] of [
  ["/api/games", (rank) => ({ perspectives: [{ kinds: [rank] }] })],
  ["/api/two-dark/live", (rank) => ({ cells: [{ owner: 0, face: rank }] })],
]) {
  test(path + " 直接启用预览，重开时核对布阵", async (t) => {
    const replies = ["司令", "司令", "排长"];
    const fetchGame = t.mock.method(globalThis, "fetch", (url) => {
      assert.equal(url, path);
      return Response.json({ id: String(replies.length), ply: 0, ...pieces(replies.shift()) });
    });
    const options = { players: [{ human: true }] };
    const preview = await openLiveGame(path, options);
    assert.equal(await openLiveGame(path, options, preview, preview.state), preview);
    assert.equal(fetchGame.mock.callCount(), 1);

    const changed = { players: [{ human: false, model: "random" }] };
    const active = await openLiveGame(path, changed, preview, preview.state);
    const body = JSON.parse(fetchGame.mock.calls[1].arguments[1].body);
    assert.deepEqual(body, { ...changed, opening_id: preview.state.id });
    await assert.rejects(openLiveGame(path, changed, active, { ply: 1 }), /未沿用原布阵/);
  });
}
