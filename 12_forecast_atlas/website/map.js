/* Standalone map for the national 0.005 degree grid. No tile fetches in simple mode. */
(() => {
  'use strict';

  const COLOURS = {predicted: '#147cf0', observed: '#e85b4c'};
  const LABELS = {
    WA: [122, -25], NT: [133.1, -19.6], SA: [135.4, -30.6], QLD: [144.4, -22.1],
    NSW: [146.5, -32], VIC: [144, -36.8], TAS: [146.4, -42], ACT: [149.05, -35.45]
  };
  const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
  const worldX = lon => (lon + 180) / 360;
  const worldY = lat => 0.5 - Math.asinh(Math.tan(lat * Math.PI / 180)) / (2 * Math.PI);
  const west = worldX(110 - 0.0025);
  const pitch = 0.005 / 360;
  const edges = Float64Array.from({length: 6801}, (_, i) => worldY(-44.0025 + i * 0.005));
  const home = [(worldX(110) + worldX(155)) / 2, (worldY(-44) + worldY(-10)) / 2];

  // Store runs of adjacent native cells in [start, end) order. A partial block
  // contributes only those of its sixteen positions present in the land mask.
  function footprints(ids, masks, blocks) {
    if (!Array.isArray(ids) || (blocks && masks?.length !== ids.length)) {
      throw new Error('Missing map locations or block footprints');
    }
    const rows = Array.from({length: 6800}, () => []);
    function append(y, left, right) {
      const row = rows[y];
      if (row[row.length - 1] === left) row[row.length - 1] = right;
      else row.push(left, right);
    }
    const limit = blocks ? 1700 * 2250 : 6800 * 9000;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (!Number.isInteger(id) || id < 0 || id >= limit || (i && id <= ids[i - 1])) {
        throw new Error('Expected unique, increasing map IDs inside the national grid');
      }
      if (!blocks) {
        append(Math.floor(id / 9000), id % 9000, id % 9000 + 1);
        continue;
      }
      const bits = masks[i], x = (id % 2250) * 4, y = Math.floor(id / 2250) * 4;
      if (!Number.isInteger(bits) || bits < 1 || bits > 65535) {
        throw new Error('Invalid block footprint');
      }
      for (let r = 0; r < 4; r++) {
        const mask = (bits >> (4 * r)) & 15;
        if (mask === 15) append(y + r, x, x + 4);
        else for (let c = 0; c < 4; c++) {
          if (mask & (1 << c)) append(y + r, x + c, x + c + 1);
        }
      }
    }
    return rows;
  }

  // Make a single-colour mask in device pixels. Dense fire clusters can
  // contain millions of cells. No DOM node or canvas path per cell is needed.
  function raster(rows, layer, view, ratio, blocks) {
    const {width, height, scale, ox, oy} = view;
    const surface = document.createElement('canvas');
    const w = surface.width = Math.ceil(width * ratio);
    const h = surface.height = Math.ceil(height * ratio);
    const ctx = surface.getContext('2d');
    const image = ctx.createImageData(w, h);
    const pixels = new Uint32Array(image.data.buffer);
    const hex = COLOURS[layer];
    const ink = new Uint32Array(new Uint8Array([
      parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16),
      parseInt(hex.slice(5, 7), 16), 255
    ]).buffer)[0];
    const offset = (ox + west * scale) * ratio, step = pitch * scale * ratio;
    // At national scale individual cells are smaller than a display pixel.
    // Keep them visible, then converge to the true edges as the user zooms.
    const minimum = Math.max(1, Math.round((blocks ? 1.55 : 1.3) * ratio));
    const padY = Math.max(0, minimum - step) / 2;
    for (let y = 0; y < rows.length; y++) {
      const row = rows[y];
      if (!row.length) continue;
      const top = Math.max(0, Math.round((oy + edges[y + 1] * scale) * ratio - padY));
      const bottom = Math.min(h, Math.round((oy + edges[y] * scale) * ratio + padY));
      if (top >= bottom) continue;
      for (let i = 0; i < row.length; i += 2) {
        const padX = Math.max(0, minimum - (row[i + 1] - row[i]) * step) / 2;
        const left = Math.max(0, Math.round(offset + row[i] * step - padX));
        const right = Math.min(w, Math.round(offset + row[i + 1] * step + padX));
        if (left >= w) break;
        if (right <= left) continue;
        for (let line = top * w; line < bottom * w; line += w) {
          for (let p = line + left; p < line + right; p++) pixels[p] = ink;
        }
      }
    }
    ctx.putImageData(image, 0, 0);
    return surface;
  }

  // Request only currently visible OSM tiles, after the user enables streets.
  // A missing tile leaves the packaged geography visible below it.
  class Streets {
    constructor(update) {
      this.cache = new Map();
      this.update = update;
      this.inFlight = 0;
    }

    draw(ctx, view) {
      const {scale, ox, oy, width, height} = view;
      const zoom = clamp(Math.round(Math.log2(scale / 256)), 0, 18);
      const n = 2 ** zoom, size = scale / n;
      let failed = false, loading = false;
      const firstX = Math.max(0, Math.floor(-ox / size));
      const firstY = Math.max(0, Math.floor(-oy / size));
      for (let x = firstX; x < n && ox + x * size < width; x++) {
        for (let y = firstY; y < n && oy + y * size < height; y++) {
          const key = zoom + '/' + x + '/' + y;
          let tile = this.cache.get(key);
          if (!tile && this.inFlight < 4) {
            const image = new Image();
            tile = {image, state: 'loading'};
            this.inFlight++;
            const done = state => {
              tile.state = state;
              this.inFlight--;
              this.update();
            };
            image.onload = () => done('ready');
            image.onerror = () => done('failed');
            image.src = 'https://tile.openstreetmap.org/' + key + '.png';
          }
          if (!tile) { loading = true; continue; }
          this.cache.delete(key);
          this.cache.set(key, tile);
          if (tile.state === 'ready') {
            ctx.drawImage(tile.image, ox + x * size, oy + y * size, size + 0.5, size + 0.5);
          } else if (tile.state === 'failed') failed = true;
          else loading = true;
        }
      }
      while (this.cache.size > 160) this.cache.delete(this.cache.keys().next().value);
      return failed ? 'Some streets are unavailable. The offline map remains visible.'
        : loading ? 'Loading streets…' : '';
    }
  }

  class AtlasMap {
    constructor(canvas, geography, onStatus = () => {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d', {alpha: false});
      this.onStatus = onStatus;
      this.status = '';
      this.streets = new Streets(() => this.schedule());
      this.options = {view: 'overlay', predicted: true, observed: true, streets: false};
      this.layers = {};
      this.land = new Path2D();
      for (const state of geography.states) {
        for (const ring of state.rings) {
          ring.forEach(([lon, lat], i) => {
            if (i) this.land.lineTo(worldX(lon), worldY(lat));
            else this.land.moveTo(worldX(lon), worldY(lat));
          });
          this.land.closePath();
        }
      }
      this.cities = geography.cities || [];
      this.pointers = new Map();
      this.bind();
      this.resize = new ResizeObserver(() => this.schedule());
      this.resize.observe(canvas);
      this.reset();
    }

    setData(payload, scale) {
      if (scale !== 'blocks' && scale !== 'cells') throw new Error('Unknown map scale');
      const data = payload[scale], blocks = scale === 'blocks';
      this.layers = {
        predicted: footprints(data.predicted, data.predicted_bits, blocks),
        observed: data.observed == null ? null : footprints(data.observed, data.observed_bits, blocks)
      };
      this.blocks = blocks;
      this.cache = {};
      this.schedule();
    }

    setOptions(options) {
      Object.assign(this.options, options);
      this.schedule();
    }

    reset() {
      this.zoom = 1;
      this.centre = home.slice();
      this.schedule();
    }

    view() {
      const width = this.canvas.clientWidth / (this.options.view === 'compare' ? 2 : 1);
      const height = this.canvas.clientHeight;
      const pad = this.options.view === 'compare' ? 33 : 9;
      const scale = Math.max(1, Math.min(width * 0.96 / (worldX(155) - worldX(110)),
        (height - 2 * pad) / (worldY(-44) - worldY(-10)))) * this.zoom;
      return {width, height, scale, ox: width / 2 - this.centre[0] * scale,
        oy: height / 2 - this.centre[1] * scale};
    }

    // Keep the same world point under the mouse or the moving pinch midpoint.
    move(fromX, fromY, toX, toY, factor) {
      const v = this.view();
      const middle = (this.options.view === 'compare' && fromX >= v.width ? 1.5 : 0.5) * v.width;
      const old = v.scale;
      this.zoom = clamp(this.zoom * factor, 1, 240);
      const next = this.view().scale;
      const dx = (fromX - middle) / old - (toX - middle) / next;
      const dy = (fromY - v.height / 2) / old - (toY - v.height / 2) / next;
      this.centre = [
        clamp(this.centre[0] + dx, worldX(110), worldX(155)),
        clamp(this.centre[1] + dy, worldY(-10), worldY(-44))
      ];
      if (this.zoom === 1 && factor < 1) this.reset();
      else this.schedule();
    }

    zoomBy(factor) {
      const {width, height} = this.view();
      this.move(width / 2, height / 2, width / 2, height / 2, factor);
    }

    bind() {
      const el = this.canvas;
      el.style.touchAction = 'none';
      el.style.cursor = 'grab';
      const position = e => {
        const box = el.getBoundingClientRect();
        return [e.clientX - box.left, e.clientY - box.top];
      };
      el.addEventListener('wheel', e => {
        e.preventDefault();
        const p = position(e);
        const delta = e.deltaY * (e.deltaMode ? 16 : 1);
        this.move(...p, ...p, Math.exp(-clamp(delta, -120, 120) * 0.003));
      }, {passive: false});
      el.addEventListener('dblclick', e => {
        const p = position(e);
        this.move(...p, ...p, 1.7);
      });
      const pointers = this.pointers;
      el.addEventListener('pointerdown', e => {
        if (e.button !== 0 || pointers.size >= 2) return;
        el.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId, position(e));
        el.style.cursor = 'grabbing';
      });
      el.addEventListener('pointermove', e => {
        if (!pointers.has(e.pointerId)) return;
        const prev = pointers.get(e.pointerId), point = position(e);
        pointers.set(e.pointerId, point);
        if (pointers.size === 1) this.move(...prev, ...point, 1);
        else {
          const other = [...pointers.entries()].find(([id]) => id !== e.pointerId)[1];
          const mid = p => [(p[0] + other[0]) / 2, (p[1] + other[1]) / 2];
          const dist = p => Math.hypot(p[0] - other[0], p[1] - other[1]);
          if (dist(prev) > 0) this.move(...mid(prev), ...mid(point), dist(point) / dist(prev));
        }
      });
      for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
        el.addEventListener(event, e => {
          pointers.delete(e.pointerId);
          if (!pointers.size) el.style.cursor = 'grab';
        });
      }
      el.addEventListener('keydown', e => {
        const d = Math.min(this.view().width, el.clientHeight) / 8;
        const arrows = {ArrowLeft: [d, 0], ArrowRight: [-d, 0], ArrowUp: [0, d], ArrowDown: [0, -d]};
        if (Object.hasOwn(arrows, e.key)) this.move(0, 0, ...arrows[e.key], 1);
        else if (e.key === 'Home') this.reset();
        else if (['+', '='].includes(e.key)) this.zoomBy(1.5);
        else if (e.key === '-') this.zoomBy(1 / 1.5);
        else return;
        e.preventDefault();
      });
    }

    schedule() {
      if (!this.frame) this.frame = requestAnimationFrame(() => {
        this.frame = null;
        this.draw();
      });
    }

    labels(ctx, v) {
      const {width, height, ox, oy, scale} = v;
      const placed = [];
      ctx.lineJoin = 'round';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(255,255,255,0.92)';
      function print(text, lon, lat, state) {
        const x = ox + worldX(lon) * scale, y = oy + worldY(lat) * scale;
        if (x < 0 || y < 8 || x >= width || y > height - 8) return;
        const w = ctx.measureText(text).width;
        const left = state ? x - w / 2 : (x + w + 9 <= width ? x + 5 : x - w - 5);
        const end = left + w;
        if (left < 2 || end >= width - 2 || placed.some(([a, b, c]) =>
          end + 7 > a && left - 7 < b && Math.abs(c - y) < 16)) return;
        placed.push([left, end, y]);
        ctx.fillStyle = state ? '#596f77' : '#223e47';
        if (!state) {
          ctx.beginPath();
          ctx.arc(x, y, 2.4, 0, 2 * Math.PI);
          ctx.stroke();
          ctx.fill();
        }
        ctx.strokeText(text, left, y);
        ctx.fillText(text, left, y);
      }
      if (this.zoom <= 5 && (width > 250 || this.zoom > 1.5)) {
        ctx.font = '600 11px system-ui, sans-serif';
        for (const [abbr, point] of Object.entries(LABELS)) print(abbr, ...point, true);
      }
      if (width * this.zoom > 285) {
        ctx.font = '500 11px system-ui, sans-serif';
        for (const city of this.cities) print(city.name, city.lon, city.lat, false);
      }
    }

    panel(ctx, v, side) {
      const {width, height, ox, oy, scale} = v;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, width, height);
      ctx.clip();
      ctx.save();
      ctx.translate(ox, oy);
      ctx.scale(scale, scale);
      ctx.fillStyle = '#fbfaf3';
      ctx.fill(this.land, 'evenodd');
      ctx.restore();
      const status = this.options.streets ? this.streets.draw(ctx, v) : '';
      if (status !== this.status) {
        this.status = status;
        this.onStatus(status);
      }
      ctx.save();
      ctx.translate(ox, oy);
      ctx.scale(scale, scale);
      ctx.lineWidth = 0.85 / scale;
      ctx.strokeStyle = '#80999b';
      ctx.stroke(this.land);
      ctx.restore();
      const draw = name => {
        if (!this.options[name] || !this.layers[name]) return;
        const image = this.cache[name] ||= raster(this.layers[name], name, v, this.ratio, this.blocks);
        ctx.globalAlpha = side ? 0.92 : 0.77;
        ctx.drawImage(image, 0, 0, image.width / this.ratio, image.height / this.ratio);
        ctx.globalAlpha = 1;
      };
      if (side) draw(side);
      else { draw('predicted'); draw('observed'); }
      if (!this.options.streets || status) this.labels(ctx, v);
      if (side) {
        const title = (side === 'predicted' ? 'Predicted' : 'Observed') +
          (this.layers[side] === null ? ' · pending' : this.options[side] ? '' : ' · hidden');
        ctx.font = '600 12px system-ui, sans-serif';
        const w = ctx.measureText(title).width, left = (width - w) / 2;
        ctx.fillStyle = '#ffffffee';
        ctx.fillRect(left - 14, 6, w + 28, 24);
        ctx.fillStyle = COLOURS[side];
        ctx.fillRect(left - 8, 14, 7, 7);
        ctx.fillStyle = '#173640';
        ctx.textBaseline = 'middle';
        ctx.fillText(title, left + 4, 18);
      }
      ctx.restore();
    }

    draw() {
      const {canvas, ctx} = this;
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      this.ratio = clamp(window.devicePixelRatio || 1, 1, 2);
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * this.ratio) || canvas.height !== Math.round(h * this.ratio)) {
        canvas.width = Math.round(w * this.ratio);
        canvas.height = Math.round(h * this.ratio);
      }
      ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
      ctx.fillStyle = '#e4f1f3';
      ctx.fillRect(0, 0, w, h);
      const view = this.view();
      const key = [view.width, view.height, view.scale, view.ox, view.oy, this.ratio].join(',');
      if (key !== this.cacheKey) {
        this.cacheKey = key;
        this.cache = {};
      }
      if (this.options.view === 'compare') {
        this.panel(ctx, view, 'predicted');
        ctx.save();
        ctx.translate(view.width, 0);
        this.panel(ctx, view, 'observed');
        ctx.restore();
        ctx.fillStyle = '#9eb8bf';
        ctx.fillRect(Math.floor(view.width), 0, 1, h);
      } else this.panel(ctx, view);
    }
  }

  if (typeof window !== 'undefined') window.AtlasMap = AtlasMap;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {AtlasMap, footprints, worldX, worldY, edges, west, pitch};
  }
})();
