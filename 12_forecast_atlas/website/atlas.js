/* A file-based atlas. Local classic scripts work without a web server. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const all = selector => document.querySelectorAll(selector);
  const names = 'January February March April May June July August September October November December'.split(' ');
  const grouped = new Intl.NumberFormat('en-AU');
  const format = value => value == null ? 'Pending' : grouped.format(value);
  const count = value => Number.isSafeInteger(value) && value >= 0;
  const text = (id, value) => { $(id).textContent = value; };
  const pad = n => String(n).padStart(2, '0');
  const monthOf = row => row.date % 100;
  const yearOf = row => Math.floor(row.date / 100);
  const query = new URL(location.href).searchParams;
  const assets = new Map();
  const preferred = {};
  let map, issues, radii, current, sequence = 0;
  let scale = query.get('scale') === 'cells' ? 'cells' : 'blocks';
  let view = query.get('view') === 'compare' ? 'compare' : 'overlay';

  function load(path) {
    if (!assets.has(path)) {
      assets.set(path, new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = path;
        script.onload = resolve;
        script.onerror = () => {
          assets.delete(path);
          reject(new Error('Could not open ' + path + '. Keep the exported folders together.'));
        };
        document.head.appendChild(script);
      }));
    }
    return assets.get(path);
  }

  function options(id, values, label, selected) {
    const input = $(id);
    input.replaceChildren(...values.map(v => new Option(label(v), v)));
    if (values.map(String).includes(String(selected))) input.value = String(selected);
  }

  function sync() {
    const available = current[scale].observed != null;
    if (!available) view = 'overlay';
    all('[data-view]').forEach(button => {
      button.disabled = !available && button.dataset.view === 'compare';
      button.setAttribute('aria-pressed', String(view === button.dataset.view));
    });
    all('[data-scale],[data-table-scale]').forEach(button => {
      button.setAttribute('aria-pressed', String(scale === (button.dataset.scale || button.dataset.tableScale)));
    });
    $('observed').disabled = !available;
    $('radius').disabled = !available;
    $('osm').hidden = !$('streets').checked;
    if (!$('streets').checked) text('street-status', '');
    map.setOptions({
      view, predicted: $('predicted').checked,
      observed: available && $('observed').checked, streets: $('streets').checked
    });
    const url = new URL(location.href);
    const state = {year: yearOf(current), month: monthOf(current), scale, view, km: $('radius').value};
    for (const [key, value] of Object.entries(state)) url.searchParams.set(key, value);
    // Some browsers prohibit changing the query on file:// pages.
    try { history.replaceState(null, '', url); } catch { /* Navigation stays local. */ }
  }

  function percentage(row, index) {
    if (row.observed == null) return 'Pending';
    return row.observed ? (100 * row.hits[index] / row.observed).toFixed(2) + '%' : '—';
  }

  function metrics() {
    const row = current[scale], index = radii.indexOf(Number($('radius').value));
    const missing = row.observed == null;
    $('recall-value').classList.toggle('pending', missing);
    text('recall-value', missing ? 'Not available yet' : percentage(row, index));
    text('hit-count', missing ? 'Forecast only. Observations are pending.' :
      !row.observed ? 'No observed fires. Recall is undefined.' :
      format(row.hits[index]) + ' of ' + format(row.observed) +
      (scale === 'blocks' ? ' observed fire blocks matched.' : ' observed burned cells matched.'));
    all('#recall tr').forEach(tr => Array.from(tr.cells).forEach((cell, i) => {
      cell.classList.toggle('highlight', i === index + 3);
    }));
  }

  function tableRow(table, label, values, selected) {
    const row = $(table).insertRow();
    if (selected) row.setAttribute('aria-current', 'true');
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = label;
    row.appendChild(th);
    for (const value of values) row.insertCell().textContent = value;
  }

  function results() {
    const month = monthOf(current), word = scale === 'blocks' ? 'block' : '500 m cell';
    text('recall-title', names[month - 1] + ' ' + word + ' recall');
    text('recall-note', 'How many observed locations had a matching alert in each ' + names[month - 1] + '?' +
      (month === 10 ? ' The October 2021–2025 forecasts include the V6 national adjustments.' : ''));
    $('results-rows').replaceChildren();
    $('results-total').replaceChildren();
    const pool = {predicted: 0, observed: 0, hits: radii.map(() => 0)};
    const columns = r => [format(r.predicted), format(r.observed), ...radii.map((_, i) => percentage(r, i))];
    let evaluated = 0;
    for (const issue of issues.filter(r => monthOf(r) === month)) {
      const row = issue[scale];
      tableRow('results-rows', yearOf(issue), columns(row), issue === current);
      if (row.observed == null) continue;
      evaluated++;
      pool.predicted += row.predicted;
      pool.observed += row.observed;
      row.hits.forEach((n, i) => { pool.hits[i] += n; });
    }
    if (evaluated) tableRow('results-total', 'Pooled', columns(pool));
    metrics();
  }

  function chart(id, rows) {
    const target = $(id);
    target.replaceChildren();
    if (!rows.length) {
      target.textContent = 'No comparable years available.';
      return;
    }
    const maximum = Math.max(1, ...rows.flatMap(r => [r.observed || 0, r.forecast || 0]));
    const unit = 10 ** Math.floor(Math.log10(maximum / 4));
    const step = Math.max(1, Math.ceil(maximum / (unit * 4)) * unit);
    for (let i = 0; i <= 4; i++) {
      const line = document.createElement('div');
      line.className = 'gridline';
      line.style.bottom = (25 * i) + '%';
      const label = document.createElement('span');
      label.textContent = format(step * i);
      line.append(label);
      target.append(line);
    }
    const interval = Math.ceil(rows.length / 7);
    rows.forEach((row, i) => {
      const bar = document.createElement('div');
      bar.className = 'bar';
      const last = rows.length - 1;
      if (i === last || i % interval === 0 && last - i >= interval) {
        const year = document.createElement('span');
        if (i !== last && i % (2 * interval)) year.className = 'crowded';
        year.textContent = row.year;
        bar.append(year);
      }
      for (const key of ['observed', 'forecast']) {
        if (row[key] == null) continue;
        const column = document.createElement('i');
        if (key === 'forecast') column.className = 'alert';
        column.style.height = (row[key] * 25 / step) + '%';
        column.title = row.year + ' · ' + (key === 'forecast' ? 'Alerts ' : 'Observed ') + format(row[key]);
        bar.append(column);
      }
      target.append(bar);
    });
  }

  function historyTable(id, rows) {
    $(id).replaceChildren();
    for (const row of rows) {
      tableRow(id, row.year, ['observed', 'forecast'].map(key =>
        row[key] == null ? '—' : format(row[key])), row.year === yearOf(current));
    }
  }

  function areaHistory() {
    const geography = $('geography').value;
    const group = window.ATLAS_HISTORY[monthOf(current)].geographies[geography];
    const area = group.find(item => String(item.id) === $('area').value);
    const year = yearOf(current), month = names[monthOf(current) - 1];
    const forecast = area?.forecast?.[year];
    preferred[geography] = $('area').value;
    $('history-content').hidden = true;
    if (!area || area.comparableBlockCount === 0 || !count(forecast)) {
      text('history-status', 'No comparable block history is available for this area and forecast.');
      return;
    }
    text('history-status', '');
    const years = (area.comparableYears || Object.keys(area.observed)).map(Number)
      .filter(y => y < year && count(area.observed[y])).sort((a, b) => a - b);
    const earlier = years.map(y => ({year: y, observed: area.observed[y]}));
    earlier.push({year, forecast});
    const paired = [2021, 2022, 2023, 2024, 2025]
      .filter(y => count(area.observed[y]) && count(area.forecast[y]))
      .map(y => ({year: y, observed: area.observed[y], forecast: area.forecast[y]}));
    text('history-note', area.name + ' · ' + format(area.comparableBlockCount) +
      ' comparable blocks. Both charts use only blocks with consistent observation coverage. Their counts can differ from the full forecast above, even in the 500 m view.');
    text('chart-title', month + ' ' + year + ' and earlier years');
    const lower = years.filter(y => area.observed[y] < forecast).length;
    text('chart-description', format(forecast) + ' alert blocks. ' + (years.length ?
      'The observed count was lower in ' + lower + ' of ' + years.length + ' earlier years.' :
      'No earlier observations are available.'));
    chart('chart', earlier);
    chart('paired', paired);
    historyTable('history-rows', earlier);
    historyTable('paired-rows', paired);
    $('history-content').hidden = false;
  }

  function selectGeography() {
    const key = $('geography').value;
    const group = window.ATLAS_HISTORY[monthOf(current)].geographies[key];
    const areas = new Map(group.map(area => [String(area.id), area.name]));
    options('area', [...areas.keys()], code => areas.get(code), preferred[key]);
    $('area-label').hidden = group.length < 2;
    areaHistory();
  }

  async function historyPanel(seq) {
    const m = monthOf(current);
    delete $('history').dataset.ready;
    text('history-title', names[m - 1] + ' block history');
    $('area-controls').hidden = $('history-content').hidden = true;
    if (!current.history) {
      text('history-status', 'Comparable counts are unavailable for this forecast. The map and full forecast totals are independent of the historical charts.');
      return;
    }
    text('history-status', 'Loading historical counts…');
    try {
      await load('history/' + pad(m) + '.js');
      if (seq !== sequence) return;
      const data = window.ATLAS_HISTORY[m].geographies;
      const choices = [...$('geography').options];
      choices.forEach(option => { option.disabled = !data[option.value]?.length; });
      if (!data[$('geography').value]?.length) $('geography').value = choices.find(o => !o.disabled).value;
      $('area-controls').hidden = false;
      selectGeography();
      $('history').dataset.ready = current.date;
    } catch (e) {
      if (seq !== sequence) return;
      $('area-controls').hidden = true;
      text('history-status', 'Historical counts could not be loaded. ' + e.message);
    }
  }

  async function render() {
    const seq = ++sequence;
    const row = current[scale], blocks = scale === 'blocks', date = current.date;
    const name = names[monthOf(current) - 1] + ' ' + yearOf(current);
    text('date-title', name);
    document.title = name + ' · Australian Fire Forecast';
    text('regions', current.regions + ' regions');
    text('scale-heading', blocks ? 'Block layers' : '500 m layers');
    text('pred-label', blocks ? 'Alert blocks' : 'Alert cells');
    text('obs-label', blocks ? 'Fire blocks' : 'Burned cells');
    text('pred-count', format(row.predicted));
    text('obs-count', format(row.observed));
    text('scale-note', blocks ? 'Coloured areas show eligible land within each block.' :
      'Representative alert cells preserve 5 km coverage of the original alerts.');
    $('png').href = 'exports/' + date + '/' + scale + '.png';
    $('csv').href = 'exports/' + date + '/' + scale + '.csv';
    $('png').setAttribute('aria-label', 'Open ' + name + ' ' + scale + ' map PNG in a new tab');
    $('csv').download = date + '-' + scale + '.csv';
    delete $('map').dataset.ready;
    $('loading').hidden = false;
    text('loading', 'Loading map…');
    sync();
    results();
    historyPanel(seq);
    try {
      await load('data/' + date + '.js');
      if (seq !== sequence) return;
      const data = window.ATLAS_DATA[date];
      for (const layer of ['blocks','cells']) {
        const stats = current[layer], points = data[layer];
        if (points.predicted.length !== stats.predicted ||
            (stats.observed == null ? points.observed != null : points.observed?.length !== stats.observed)) {
          throw new Error('Map location counts differ from this forecast.');
        }
      }
      map.setData(data, scale);
      $('map').setAttribute('aria-label', name + '. ' + format(row.predicted) + ' predicted ' + scale +
        ' in blue. ' + (row.observed == null ? 'Observations pending.' : format(row.observed) + ' observed ' + scale + ' in red.'));
      $('loading').hidden = true;
      $('map').dataset.ready = date + '-' + scale;
    } catch (e) {
      if (seq === sequence) text('loading', 'This map could not be displayed. ' + e.message);
    }
  }

  function selectDate() {
    const month = Number($('month').value), year = Number($('year').value);
    const available = issues.filter(row => monthOf(row) === month);
    const chosen = available.find(row => yearOf(row) === year) || available.at(-1);
    options('year', available.map(yearOf), String, yearOf(chosen));
    if (current?.blocks.observed == null && chosen.blocks.observed != null) $('observed').checked = true;
    if (chosen.blocks.observed == null) {
      $('predicted').checked = true;
      $('observed').checked = false;
    }
    current = chosen;
    render();
  }

  function start() {
    radii = window.CATALOG.radii;
    issues = [...window.CATALOG.issues].sort((a, b) => a.date - b.date);
    if (!issues.length || radii.join() !== '0,5,8,10,12,15') throw new Error('Invalid atlas catalogue.');
    const dates = new Set();
    for (const issue of issues) {
      if (!Number.isInteger(issue.date) || !names[monthOf(issue) - 1] || dates.has(issue.date)) throw new Error('Invalid forecast date.');
      dates.add(issue.date);
      for (const layer of ['blocks','cells']) {
        const {observed, predicted, hits} = issue[layer];
        const invalid = observed == null ? hits != null : !count(observed) || !Array.isArray(hits) ||
          hits.length !== radii.length || hits.some((n, i) => !count(n) || n > observed || (i && n < hits[i - 1]));
        if (!count(predicted) || invalid || (observed == null) !== (issue.blocks.observed == null))
          throw new Error('Invalid forecast counts for ' + issue.date + '.');
      }
    }
    // A shared link may refer to an issue outside this copy of the atlas.
    const years = query.getAll('year'), months = query.getAll('month');
    const valid = (!years.length || (years.length === 1 && /^\d{4}$/.test(years[0]))) &&
      (!months.length || (months.length === 1 && /^(0?[1-9]|1[0-2])$/.test(months[0])));
    const initial = valid && issues.filter(row =>
      (!years.length || yearOf(row) === Number(years[0])) &&
      (!months.length || monthOf(row) === Number(months[0]))).at(-1);
    if (initial) return openIssue(initial);

    const requested = valid ? [names[Number(months[0]) - 1], years[0]].filter(Boolean).join(' ') : 'The requested date';
    text('unavailable-message', requested + ' is unavailable in this atlas. Choose another forecast.');
    const content = all('#forecast, header nav, .top-download, .skip');
    content.forEach(node => { node.hidden = true; });
    $('date-picker').hidden = false;
    const picker = $('available-date'), button = $('open-forecast');
    const choices = new Map([...issues].reverse().map(row => [String(row.date), row]));
    options('available-date', ['', ...choices.keys()], date => {
      const row = choices.get(date);
      return row ? names[monthOf(row) - 1] + ' ' + yearOf(row) : 'Choose a forecast';
    }, '');
    picker.onchange = () => { button.disabled = !choices.has(picker.value); };
    button.onclick = () => {
      const chosen = choices.get(picker.value);
      if (!chosen) return;
      $('date-picker').hidden = true;
      content.forEach(node => { node.hidden = false; });
      openIssue(chosen);
      $('month').focus();
    };
  }

  function openIssue(initial) {
    const months = [...new Set(issues.map(monthOf))].sort((a, b) => a - b);
    options('month', months, m => names[m - 1], monthOf(initial));
    options('radius', radii, km => km ? km + ' km' : 'Exact ID',
      query.has('km') && radii.includes(Number(query.get('km'))) ? Number(query.get('km')) : 10);
    options('year', [yearOf(initial)], String);
    $('streets').checked = false;
    map = new window.AtlasMap($('map'), window.GEOGRAPHY, status => text('street-status', status));
    $('month').onchange = $('year').onchange = selectDate;
    $('radius').onchange = () => { metrics(); sync(); };
    $('geography').onchange = selectGeography;
    $('area').onchange = areaHistory;
    $('predicted').onchange = $('observed').onchange = $('streets').onchange = sync;
    $('zoom-in').onclick = () => map.zoomBy(1.5);
    $('zoom-out').onclick = () => map.zoomBy(1 / 1.5);
    $('reset').onclick = () => map.reset();
    all('[data-scale],[data-table-scale]').forEach(button => {
      button.onclick = () => { scale = button.dataset.scale || button.dataset.tableScale; render(); };
    });
    all('[data-view]').forEach(button => {
      button.onclick = () => { view = button.dataset.view; sync(); };
    });
    selectDate();
  }

  try { start(); } catch (e) {
    $('error').hidden = false;
    text('error', 'Atlas unavailable. ' + e.message);
    text('loading', 'Map unavailable');
    text('date-title', 'Forecast atlas');
  }
})();
