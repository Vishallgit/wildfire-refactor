// Run the browser entry point with a small offline catalogue and no external packages.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const code = readFileSync(require.resolve('../website/atlas.js'), 'utf8');
const html = readFileSync(require.resolve('../website/index.html'), 'utf8');

function element() {
  return {
    dataset: {}, classList: {toggle() {}}, setAttribute() {}, focus() {},
    insertRow: element, insertCell: element, appendChild() {},
    replaceChildren(...items) {
      this.options = items;
      this.value = items[0]?.value;
    }
  };
}

function open(query) {
  const nodes = {};
  for (const [tag, id] of html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)) {
    nodes[id] = {...element(), disabled: /\bdisabled\b/.test(tag), hidden: /\bhidden\b/.test(tag)};
  }
  const loads = [], changes = [];
  const issues = [202502, 202701, 202512, 202612].map(date => {
    const layer = date === 202701 ? {predicted: 1, observed: null, hits: null} :
      {predicted: 1, observed: 1, hits: [0, 0, 0, 1, 1, 1]};
    return {date, blocks: layer, cells: layer};
  });
  const document = {
    getElementById: id => nodes[id], createElement: element,
    querySelectorAll: selector => selector.includes('#forecast') ? [nodes.forecast] : [],
    head: {appendChild(script) { loads.push(script.src); }}
  };
  runInNewContext(code, {
    URL, document, location: {href: 'file:///atlas/index.html' + query},
    Option: class { constructor(label, value) { this.label = label; this.value = String(value); } },
    history: {replaceState(state, title, url) { changes.push(url.searchParams); }},
    window: {CATALOG: {issues, radii: [0, 5, 8, 10, 12, 15]}, AtlasMap: class { setOptions() {} }}
  });
  assert.equal(nodes.error.hidden, true, nodes.error.textContent);
  return {nodes, loads, changes};
}

test('unavailable, conflicting and malformed links never silently open another issue', () => {
  for (const query of [
    '?month=2&year=2027', '?month=9&year=2027', '?month=9', '?year=2024',
    '?month=13', '?month=1.0', '?year=', '?year=2025&year=2027', '?month=2&month=1'
  ]) {
    const {nodes, loads, changes} = open(query);
    assert.equal(nodes.forecast.hidden, true, query);
    assert.equal(nodes['date-picker'].hidden, false);
    assert.equal(nodes['available-date'].value, '');
    assert.equal(nodes['open-forecast'].disabled, true);
    assert.equal(nodes.png.href, undefined);
    assert.equal(nodes.csv.href, undefined);
    assert.deepEqual(loads, []);
    assert.deepEqual(changes, []);
  }
});

test('a valid, confirmed selection restores map, links and normal date controls', () => {
  const {nodes, loads, changes} = open('?year=2027&month=2&scale=cells');
  assert.match(nodes['unavailable-message'].textContent, /February 2027/);
  const picker = nodes['available-date'], button = nodes['open-forecast'];
  assert.deepEqual(picker.options.map(o => o.value), ['', '202701', '202612', '202512', '202502']);
  picker.value = '202502';
  picker.onchange();
  assert.equal(button.disabled, false);
  assert.deepEqual(loads, []);
  button.onclick();
  assert.equal(nodes['date-picker'].hidden, true);
  assert.equal(nodes.forecast.hidden, false);
  assert.equal(nodes['date-title'].textContent, 'February 2025');
  assert.deepEqual(loads, ['data/202502.js']);
  assert.equal(changes[0].get('year'), '2025');
  assert.equal(nodes.png.href, 'exports/202502/cells.png');
  assert.equal(nodes.csv.href, 'exports/202502/cells.csv');
  nodes.month.value = '12';
  nodes.month.onchange();
  assert.equal(nodes.csv.href, 'exports/202512/cells.csv');
  nodes.year.value = '2026';
  nodes.year.onchange();
  assert.equal(nodes.csv.href, 'exports/202612/cells.csv');
});

test('undated links use the latest issue, partial dates the latest match and exact dates the requested issue', () => {
  for (const [query, date] of [
    ['', 202701], ['?year=2025', 202512], ['?month=12', 202612], ['?year=2025&month=02', 202502]
  ]) {
    const {nodes, loads} = open(query);
    assert.deepEqual(loads, ['data/' + date + '.js']);
    assert.equal(nodes.csv.href, 'exports/' + date + '/blocks.csv');
    assert.equal(nodes.radius.disabled, date === 202701);
    assert.equal(nodes['recall-value'].textContent, date === 202701 ? 'Not available yet' : '100.00%');
  }
});
