"""Build the offline Step 11 recall report from monthly counts."""

import json
from operator import index
from pathlib import Path


def write_report(path, rows):
    """Write a self-contained interactive HTML file beside results.csv.

    Embed only integers. The report pools the underlying counts and does not
    use rounded percentages, labels supplied by the user or individual IDs.
    """
    records = []
    seen = set()
    for row in rows:
        year = index(row["year"])
        month = index(row["month"])
        scale = ("blocks", "cells").index(row["scale"])
        distance = index(row["distance_km"])
        key = year, month, scale, distance
        if key in seen or not 1 <= month <= 12 or distance < 0:
            raise ValueError(f"Invalid or repeated report entry {key}")
        seen.add(key)
        predicted = index(row["predicted"])
        observed = index(row["observed"])
        matched = index(row["matched"])
        if predicted < 0 or not 0 <= matched <= observed:
            raise ValueError(f"Invalid counts for {key}")
        records.append((*key, predicted, observed, matched))
    if not records:
        raise ValueError("The report needs at least one monthly result")
    data = json.dumps(sorted(records), separators=(",", ":"))
    with Path(path).open("x", encoding="utf-8", newline="\n") as output:
        output.write(_PAGE.replace("__RECORDS__", data))


_PAGE = """<!doctype html>
<html lang="en-AU">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Step 11 · National wildfire recall</title>
<style>
* {box-sizing:border-box}
body {margin:0;background:#f2f5f3;color:#0b3040;font:16px/1.5 "Segoe UI",sans-serif}
header {background:#0a2d3c;color:white}
header div,main {max-width:1160px;margin:auto;padding:24px 32px}
header b {color:#ffba60;letter-spacing:2px;font-size:12px}
header p {color:#d2e5e9}
h1,h2 {font:normal 26px/1.2 Georgia,serif;margin:0}
h1 {font-size:clamp(32px,5vw,46px);margin:6px 0}
p {margin:6px 0}
section,button {background:white;border:1px solid #cadad9;border-radius:8px;padding:20px}
section {margin:18px 0}
nav,.line {display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav a {margin-left:auto;color:#0d5d59}
label,a,select {font-size:15px;font-weight:600}
select {padding:7px 10px;border:1px solid #a5baba;border-radius:5px;background:white;color:inherit}
.cards {display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin:18px 0}
button {font:inherit;cursor:pointer;text-align:left;color:inherit}
button:hover {background:#ecf6f4}
button[aria-pressed=true] {background:#e4f4ef;border-color:#0e756c;box-shadow:inset 0 4px #0e756c}
button strong {font-size:34px;display:block}
.note,small {font-size:14px;color:#445e69}
.line {justify-content:space-between}
.key {font-size:13px;display:flex;align-items:center;gap:8px}
.key i {width:125px;height:12px;background:linear-gradient(90deg,#eff7f4,#9adaca,#217674,#0b4552)}
.scroll {overflow:auto;margin:15px 0 0}
table {width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;
       white-space:nowrap;text-align:right}
th,td {padding:8px 10px;border-bottom:1px solid #e2e8e9}
th {color:#365866;font-weight:600}
th:first-child {text-align:left}
tfoot {background:#e8f1ee;font-weight:700}
tbody tr:hover {background:#f1f7f5}
#heat {border-collapse:separate;border-spacing:2px;text-align:center}
#heat th,#heat td {padding:10px 6px;border:none}
#heat td {font-weight:600;border-radius:2px}
li {margin:8px 0}
@media(max-width:700px){
  main,header div,section,button {padding:14px}
  .cards {grid-template-columns:1fr;gap:8px}
  button strong {float:right;font-size:23px}
  button small {display:block}
  nav a {margin:0}
}
@media print{
  body {background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}
  main,header div,section,button {padding:8px}
  section,.cards {break-inside:avoid;margin:10px 0}
  .scroll {overflow:visible}
  #heat td,#heat th,td,th {padding:4px 2px;font-size:11px}
  nav a {display:none}
}
</style>
</head>
<body>
<header><div>
  <b>STEP 11 · AUSTRALIA</b>
  <h1>National wildfire recall</h1>
  <p>How many observed fire locations had a forecast alert nearby in the same month?</p>
</div></header>
<main>
<nav aria-label="Report controls">
  <label>Distance <select id="distance"></select></label>
  <label>Year <select id="year"></select></label>
  <a href="results.csv" download>Download all results as CSV</a>
</nav>
<noscript>Enable JavaScript to explore the tables or open results.csv.</noscript>
<p class="note">Choose a card to view the monthly breakdown for that scale.</p>
<div class="cards">
  <button id="blocks" type="button" aria-pressed="true"></button>
  <button id="cells" type="button" aria-pressed="false"></button>
</div>
<section>
  <div class="line">
    <h2 id="title" aria-live="polite"></h2>
    <span class="key">0% <i></i> 100%</span>
  </div>
  <p class="note">Recall in per cent. N/A means no observed positives. A dash means no evaluation.</p>
  <div class="scroll"><table id="heat" aria-labelledby="title"></table></div>
</section>
<section>
  <h2 id="subtitle"></h2>
  <div class="scroll"><table id="counts" aria-labelledby="subtitle"></table></div>
</section>
<section>
  <h2>Reading the results</h2>
  <ul>
    <li>Recall is the percentage of observed fire locations matched to an alert.
      Pooled recall divides total matches by total observed positives. Each location counts
      once per month at each scale and distance. One alert can match several locations.</li>
    <li>Step 10C supplies block alerts. A block counts as observed if any eligible cell burned.
      Step 10D supplies representative cell alerts, including gap helpers. At cell scale each
      confirmed burned cell counts separately. Unknown observations and excluded land or water
      do not count as positives.</li>
    <li>Exact matches use the same location ID. Other distances measure centre to centre
      on WGS84, including the radius boundary. Region borders do not restrict matching.</li>
    <li>Forecasts awaiting observations have no recall score. Step 10D checks coverage of
      the original alerts. Step 11 compares alerts with observed burns. Recall alone
      cannot measure false alarms.</li>
    <li>Each regional policy uses fire observations for the same calendar month in the preceding five years.
      Recall compares alerts with fires observed in the forecast month.</li>
    <li id="october" hidden>The October 2021–2025 forecasts include the year-specific V6 national adjustments
      applied after regional selection.</li>
  </ul>
</section>
</main>
<script>
'use strict';
const data = __RECORDS__;
const names = 'January February March April May June July August September October November December'.split(' ');
const colours = ['#eff7f4','#dfefea','#cae9de','#bae5d6','#9adaca','#7bcbbb','#5bb3a6','#247970','#206d70','#104857'];
const byId = id => document.getElementById(id);
const fmt = n => n.toLocaleString('en-AU');
const distinct = col => [...new Set(data.map(r => r[col]))].sort((a,b) => a-b);
const years = distinct(0), months = distinct(1), distances = distinct(3);
const year = byId('year'), distance = byId('distance');
const cards = [byId('blocks'), byId('cells')];
let scale = 0;
if (years.length > 1) year.add(new Option('All years', 0));
years.forEach(y => year.add(new Option(y, y)));
distances.forEach(d => distance.add(new Option(d ? d + ' km' : 'Exact', d)));
distance.value = String(distances.includes(10) ? 10 : distances[0]);
byId('october').hidden = !data.some(([y,m]) => m === 10 && y >= 2021 && y <= 2025);

function totals(s, y, m=0) {
  let n=0, predicted=0, observed=0, matched=0;
  for (const [yr,mo,type,km,p,o,h] of data) {
    if (s !== type || +distance.value !== km || (y && yr !== y) || (m && mo !== m)) continue;
    n++;
    predicted += p;
    observed += o;
    matched += h;
  }
  if (!n) return null;
  return {predicted, observed, matched, recall:observed ? 100 * matched / observed : null};
}
function percent(row) {
  if (!row) return '—';
  return row.recall === null ? 'N/A' : row.recall.toFixed(2) + '%';
}
function tile(row) {
  if (!row || row.recall === null) return '<td>' + percent(row) + '</td>';
  const level = Math.min(9, Math.floor(row.recall/10));
  const ink = level >= 7 ? 'white' : '#082d37';
  return '<td style="background:' + colours[level] + ';color:' + ink + '" title="' +
    fmt(row.matched) + ' / ' + fmt(row.observed) + '">' + row.recall.toFixed(1) + '</td>';
}
function heatRow(y) {
  return '<tr><th scope="row">' + (y || 'Pooled') + '</th>' +
    months.map(m => tile(totals(scale,y,m))).join('') + '</tr>';
}
function countRow(y, m) {
  const row = totals(scale,y,m);
  const values = row ? [row.predicted,row.observed,row.matched,row.observed-row.matched].map(fmt)
                     : ['—','—','—','—'];
  return '<tr><th scope="row">' + (m ? names[m-1] : 'Pooled') + '</th><td>' +
    values.join('</td><td>') + '</td><td><strong>' + percent(row) + '</strong></td></tr>';
}
function render() {
  const y = +year.value;
  const label = scale ? '500 m cell' : 'Block';
  const radius = +distance.value ? 'within ' + distance.value + ' km' : 'at the exact location';
  cards.forEach((card,i) => {
    const row = totals(i,y);
    card.setAttribute('aria-pressed', String(i === scale));
    const detail = !row ? 'No results at this scale' : !row.observed ? 'No observed positives'
      : fmt(row.matched) + ' of ' + fmt(row.observed) + ' observed locations matched';
    card.innerHTML = '<b>' + (i ? '500 m cell' : 'Block') + ' recall</b><strong>' +
      percent(row) + '</strong><small>' + detail + '</small>';
  });
  byId('title').textContent = label + ' recall ' + radius;
  byId('heat').innerHTML = '<thead><tr><th>Year</th>' +
    months.map(m => '<th>' + names[m-1].slice(0,3) + '</th>').join('') + '</tr></thead><tbody>' +
    (y ? [y] : years).map(heatRow).join('') + '</tbody>' +
    (!y ? '<tfoot>' + heatRow(0) + '</tfoot>' : '');
  byId('subtitle').textContent = label + ' counts · ' + (y || 'All years');
  byId('counts').innerHTML = '<thead><tr><th>Month</th><th>Predicted</th><th>Observed</th>' +
    '<th>Matched</th><th>Missed</th><th>Recall</th></tr></thead><tbody>' +
    months.map(m => countRow(y,m)).join('') + '</tbody><tfoot>' + countRow(y,0) + '</tfoot>';
}
cards.forEach((card,i) => {card.onclick = () => {scale = i; render();};});
year.onchange = distance.onchange = render;
render();
</script>
</body>
</html>
"""
