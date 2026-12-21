// Optional renderer checks. Run with node --test 12_forecast_atlas/tests/test_map.js
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {AtlasMap, footprints, worldX, worldY, edges, west, pitch} = require('../website/map.js');

test('native cell boundaries use the same longitude and latitude centres as Step 10', () => {
  const cells = footprints([0, 1, 3, 8999, 9000, 61199999], null, false);
  assert.deepEqual(cells[0], [0, 2, 3, 4, 8999, 9000]);
  assert.deepEqual(cells[1], [0, 1]);
  assert.deepEqual(cells[6799], [8999, 9000]);
  assert.ok(Math.abs(west + pitch * 9000 - worldX(154.9975)) < 1e-12);
  assert.ok(Math.abs(edges[0] - worldY(-44.0025)) < 1e-12);
  assert.ok(Math.abs(edges[6800] - worldY(-10.0025)) < 1e-12);
  assert.ok(edges.every((y, i) => !i || y < edges[i - 1]));
});

test('block masks retain each eligible slot including the last block in the grid', () => {
  const masks = Array.from({length: 16}, (_, i) => 1 << i);
  const blocks = footprints(masks.map((_, i) => i), masks, true);
  for (let r = 0; r < 4; r++) {
    const starts = [0, 1, 2, 3].map(c => 16 * r + 5 * c);
    assert.deepEqual(blocks[r], starts.flatMap(x => [x, x + 1]));
  }
  const coast = footprints([0, 1, 3824999], [0xffff, 0x000b, 0x8000], true);
  assert.deepEqual(coast[0], [0, 6, 7, 8]);
  assert.deepEqual(coast[6799], [8999, 9000]);
  assert.deepEqual(coast[6798], []);
});

test('malformed IDs, repeated locations and invalid land masks are rejected', () => {
  for (const ids of [[-1], [1, 0], [1, 1], [61200000], [1.1]]) {
    assert.throws(() => footprints(ids, null, false), /ID/);
  }
  for (const bits of [[], [0], [-1], [1.5], [65536]]) {
    assert.throws(() => footprints([2], bits, true), /footprint/);
  }
});

test('zoom in either panel keeps the same geographic point under the pointer', () => {
  const map = Object.create(AtlasMap.prototype);
  map.canvas = {clientWidth: 970, clientHeight: 510};
  map.schedule = () => {};
  map.options = {view: 'compare'};
  for (const side of [0, 1]) {
    map.reset();
    const before = map.view();
    const x = 190 + before.width * side, y = 310;
    const coord = v => [(x - side * v.width - v.ox) / v.scale, (y - v.oy) / v.scale];
    map.move(x, y, x, y, 2);
    const after = map.view();
    assert.equal(after.scale, before.scale * 2);
    assert.ok(coord(before).every((p, i) => Math.abs(p - coord(after)[i]) < 1e-12));
    map.reset();
    assert.deepEqual(map.view(), before);
  }
});

test('an observation-free forecast differs from an observed year with zero burns', () => {
  const map = Object.create(AtlasMap.prototype);
  map.schedule = () => {};
  map.setData({cells: {predicted: [3], observed: null}}, 'cells');
  assert.equal(map.layers.observed, null);
  assert.deepEqual(map.layers.predicted[0], [3, 4]);
  map.setData({cells: {predicted: [3], observed: []}}, 'cells');
  assert.equal(map.layers.observed.length, 6800);
  assert.ok(map.layers.observed.every(a => !a.length));
});
