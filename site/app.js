"use strict";

const state = { data: {}, charts: {}, renders: [], stock: null, event: 0, kmSector: null, regOutcome: "crash_return", volModels: ["har", "garch", "lgbm", "lstm"], warnZoom: "all" };

const LABEL = {
  har: "HAR",
  harx: "HAR with VIX and news",
  garch: "GARCH",
  gjr: "GJR-GARCH",
  ewma: "EWMA",
  naive: "Last week's volatility",
  lgbm: "LightGBM",
  lgbm_covid: "LightGBM with COVID data",
  lstm: "LSTM",
  ridge: "Ridge",
  mom: "Momentum",
  rev: "Reversal",
  logit: "Logistic",
  vix_only: "VIX only",
};

const SLOT = { har: "--s1", ridge: "--s1", logit: "--s1", garch: "--s2", mom: "--s2", vix_only: "--s2", lgbm: "--s3", lstm: "--s4", rev: "--s4", harx: "--s5", gjr: "--s6", lgbm_covid: "--s7" };

const WINDOW = {
  before: "2018 to 2019",
  covid: "2020 to 2022",
  crash: "Crash weeks",
  rest_2020: "Rest of 2020",
  y2021: "2021",
  y2022: "2022",
  after: "2023 to 2025",
  aug_2024: "Aug 2024 spike",
  tariff: "Apr 2025 tariffs",
};

const TRAIT = {
  beta: "Market beta",
  vol: "Volatility",
  momentum: "12 month momentum",
  log_assets: "Size (log assets)",
  cash_to_assets: "Cash to assets",
  liabilities_to_assets: "Debt to assets",
  roa: "Return on assets",
};

const OUTCOME = {
  crash_return: "Crash",
  rebound_return: "Rebound",
  covid_total: "2020 to 2022",
  bear_2022: "2022 bear market",
};

const REGIME = ["Calm", "Normal", "Stress"];

function $(sel, root) {
  return (root || document).querySelector(sel);
}

function el(tag, attrs, kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") node.textContent = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const kid of [].concat(kids || [])) {
    if (kid === null || kid === undefined) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function colors() {
  const out = {};
  for (const k of ["ink", "ink-2", "muted", "grid", "rule", "surface", "paper", "calm", "normal", "stress", "pos", "neg", "s1", "s2", "s3", "s4", "s5", "s6", "s7"]) out[k] = css("--" + k);
  return out;
}

function color(model) {
  return css(SLOT[model] || "--muted");
}

const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const clean = (t) => (/^-0(\.0+)?%?$/.test(t) ? t.slice(1) : t);
const pct = (x, d = 1) => (isNum(x) ? clean((x * 100).toFixed(d) + "%") : "-");
const spct = (x, d = 1) => (isNum(x) ? (x > 0 && Number((x * 100).toFixed(d)) !== 0 ? "+" : "") + clean((x * 100).toFixed(d) + "%") : "-");
const fix = (x, d = 2) => (isNum(x) ? clean(x.toFixed(d)) : "-");
const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");

function fade(hex, a) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((x) => x + x).join("") : h, 16);
  return "rgba(" + ((n >> 16) & 255) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")";
}

function runs(days) {
  const all = state.data.warn.dates;
  const pos = new Map(all.map((d, i) => [d, i]));
  const out = [];
  let prev = -2;
  for (const d of days) {
    const k = pos.get(d);
    if (k !== prev + 1) out.push(d);
    prev = k;
  }
  return out;
}

function day(s, opts) {
  const d = new Date(s + "T00:00:00");
  return d.toLocaleDateString("en-US", opts || { month: "short", day: "numeric", year: "numeric" });
}

function pairs(dates, values) {
  const out = [];
  for (let i = 0; i < dates.length; i++) out.push([dates[i], values[i]]);
  return out;
}

async function load(name) {
  const r = await fetch("data/" + name + ".json");
  if (!r.ok) throw new Error(name + ".json returned " + r.status);
  return r.json();
}

function chart(id) {
  const node = document.getElementById(id);
  if (state.charts[id]) state.charts[id].dispose();
  const c = echarts.init(node, null, { renderer: "canvas" });
  state.charts[id] = c;
  return c;
}

function tooltipBox(c) {
  return {
    backgroundColor: c.surface,
    borderColor: c.rule,
    borderWidth: 1,
    padding: [8, 10],
    textStyle: { color: c.ink, fontSize: 13, fontFamily: "Barlow, system-ui, sans-serif" },
    extraCssText: "box-shadow:0 6px 20px rgba(0,0,0,.08);border-radius:6px;",
  };
}

function row(key, value, label) {
  return '<div style="display:flex;align-items:center;gap:8px;line-height:1.6">' + (key ? '<span style="display:inline-block;width:12px;height:3px;border-radius:2px;background:' + key + '"></span>' : "") + "<b>" + esc(value) + '</b><span style="opacity:.75">' + esc(label) + "</span></div>";
}

function axisTip(fmt) {
  return (items) => {
    if (!items.length) return "";
    const head = '<div style="margin-bottom:4px;opacity:.75">' + esc(day(String(items[0].value[0]).slice(0, 10))) + "</div>";
    return head + items.filter((p) => p.value && p.value[1] !== null && p.value[1] !== undefined).map((p) => row(p.color, fmt(p.value[1], p.seriesName), p.seriesName)).join("");
  };
}

function narrow() {
  return window.innerWidth < 560;
}

function base(c, opt) {
  if (opt && opt.legend && opt.grid && narrow()) opt.grid = Object.assign({}, opt.grid, { top: (opt.grid.top || 28) + 26 });
  return Object.assign(
    {
      animationDuration: 400,
      textStyle: { fontFamily: "Barlow, system-ui, sans-serif", color: c["ink-2"] },
      grid: { left: 56, right: 28, top: 28, bottom: 36 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted, width: 1 } } }, tooltipBox(c)),
      xAxis: { type: "time", axisLine: { lineStyle: { color: c.rule } }, axisTick: { show: false }, axisLabel: { color: c.muted, hideOverlap: true }, splitLine: { show: false } },
      yAxis: { type: "value", axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: c.muted }, splitLine: { lineStyle: { color: c.grid, width: 1 } } },
    },
    opt || {}
  );
}

function legend(c, show) {
  return { show: show !== false, top: 0, left: 0, icon: "roundRect", itemWidth: 14, itemHeight: 3, itemGap: 16, textStyle: { color: c["ink-2"], fontSize: 13 } };
}

function line(name, data, col, extra) {
  return Object.assign({ name, type: "line", data, showSymbol: false, symbol: "circle", symbolSize: 8, lineStyle: { width: 2, color: col, cap: "round", join: "round" }, itemStyle: { color: col }, emphasis: { focus: "series" } }, extra || {});
}

function chips(id, items, isOn, onClick) {
  const box = document.getElementById(id);
  box.replaceChildren();
  for (const it of items) {
    const b = el("button", { type: "button", "aria-pressed": String(isOn(it.key)), onclick: () => onClick(it.key) }, [it.color ? el("i", { style: "background:" + it.color }) : null, it.label]);
    box.append(b);
  }
}

function table(id, head, rows) {
  const t = document.getElementById(id);
  t.replaceChildren();
  const thead = el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col", text: h }))));
  const tbody = el("tbody");
  for (const r of rows) tbody.append(el("tr", {}, r));
  t.append(thead, tbody);
}

function cell(text, cls, extra) {
  return el("td", { class: cls || null }, [text, extra || null]);
}

function keyCell(model) {
  return el("td", {}, [el("span", { class: "key", style: "background:" + color(model) }), LABEL[model] || model]);
}

function drawSeis(upto) {
  const d = state.data.overview;
  const c = colors();
  const canvas = $("#seis");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = c.surface;
  ctx.fillRect(0, 0, w, h);
  const n = d.dates.length;
  const left = 8;
  const right = 8;
  const top = 26;
  const bottom = 26;
  const mid = top + (h - top - bottom) / 2;
  const amp = (h - top - bottom) / 2;
  const cap = 0.1;
  const span = w - left - right;
  const last = upto === undefined ? n - 1 : upto;
  state.seis = { left, span, n, w, h };
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, Math.round(mid) + 0.5);
  ctx.lineTo(w - right, Math.round(mid) + 0.5);
  ctx.stroke();
  const cols = Math.max(1, Math.floor(span));
  const hi = new Float64Array(cols);
  const lo = new Float64Array(cols);
  const st = new Int8Array(cols).fill(-1);
  for (let i = 1; i <= last; i++) {
    const r = d.ret[i];
    if (!isNum(r)) continue;
    const k = Math.min(cols - 1, Math.floor(((i / (n - 1)) * span)));
    if (r > hi[k]) hi[k] = r;
    if (r < lo[k]) lo[k] = r;
    if (d.state[i] > st[k]) st[k] = d.state[i];
  }
  const tone = [c.calm, c.normal, c.stress];
  for (let k = 0; k < cols; k++) {
    if (st[k] < 0) continue;
    const x = left + k + 0.5;
    ctx.strokeStyle = tone[st[k]];
    ctx.beginPath();
    ctx.moveTo(x, mid - (Math.min(hi[k], cap) / cap) * amp);
    ctx.lineTo(x, mid - (Math.max(lo[k], -cap) / cap) * amp);
    ctx.stroke();
  }
  ctx.fillStyle = c.muted;
  ctx.font = "12px Barlow, system-ui, sans-serif";
  ctx.textAlign = "center";
  const every = w < 600 ? 5 : w < 900 ? 2 : 1;
  let lastYear = null;
  for (let i = 0; i < n; i++) {
    const y = d.dates[i].slice(0, 4);
    if (y !== lastYear) {
      lastYear = y;
      if (Number(y) % every === 0) {
        const x = left + (i / (n - 1)) * span;
        ctx.textAlign = x < 24 ? "left" : x > w - 24 ? "right" : "center";
        ctx.fillText(y, x, h - 8);
        ctx.fillStyle = c.grid;
        ctx.fillRect(Math.round(x), h - bottom + 2, 1, 5);
        ctx.fillStyle = c.muted;
      }
    }
  }
  const marks = [["2008-10-01", "2008-12-31", "Fall 2008"], ["2020-02-20", "2020-04-30", "March 2020"], ["2025-04-01", "2025-04-30", "April 2025"]];
  ctx.fillStyle = c.ink;
  ctx.font = "600 13px 'Barlow Semi Condensed', Barlow, system-ui, sans-serif";
  let edge = -Infinity;
  for (const [a, b, label] of marks) {
    let best = -1;
    let bi = -1;
    for (let i = 0; i <= last; i++) {
      if (d.dates[i] < a || d.dates[i] > b || !isNum(d.ret[i])) continue;
      if (Math.abs(d.ret[i]) > best) {
        best = Math.abs(d.ret[i]);
        bi = i;
      }
    }
    if (bi < 0) continue;
    const x = left + (bi / (n - 1)) * span;
    const tw = ctx.measureText(label).width;
    const align = x > w - 80 ? "right" : x < 80 ? "left" : "center";
    const x0 = align === "right" ? x - tw : align === "center" ? x - tw / 2 : x;
    if (x0 < edge + 12) continue;
    edge = x0 + tw;
    ctx.textAlign = align;
    ctx.fillText(label, x, 16);
  }
}

function readout(i) {
  const d = state.data.overview;
  if (i === null || i === undefined) {
    $("#readout").textContent = "";
    return;
  }
  $("#readout").textContent = day(d.dates[i]) + "   S&P 500 " + fix(d.spx[i], 0) + "   VIX " + fix(d.vix[i], 1) + "   " + REGIME[d.state[i]] + " regime";
}

function seisHover(ev) {
  const s = state.seis;
  const d = state.data.overview;
  if (!s || !d) return;
  const rect = $("#seis").getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const i = Math.max(0, Math.min(s.n - 1, Math.round(((x - s.left) / s.span) * (s.n - 1))));
  let pick = i;
  for (let j = Math.max(1, i - 3); j <= Math.min(s.n - 1, i + 3); j++) {
    if (isNum(d.ret[j]) && Math.abs(d.ret[j]) > Math.abs(d.ret[pick] || 0)) pick = j;
  }
  const tip = $("#seis-tip");
  tip.replaceChildren(el("b", { text: spct(d.ret[pick], 2) }), el("div", { text: day(d.dates[pick]) }), el("div", { text: "VIX " + fix(d.vix[pick], 1) + ", " + REGIME[d.state[pick]].toLowerCase() + " regime" }));
  tip.hidden = false;
  const left = Math.min(Math.max(x + 14, 0), rect.width - 190);
  tip.style.left = left + "px";
  tip.style.top = "36px";
}

function replay() {
  const d = state.data.overview;
  const n = d.dates.length;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    drawSeis();
    readout(n - 1);
    return;
  }
  const t0 = performance.now();
  const dur = 7000;
  const btn = $("#replay");
  btn.disabled = true;
  const step = (t) => {
    const k = Math.min(n - 1, Math.floor(((t - t0) / dur) * (n - 1)));
    drawSeis(k);
    readout(k);
    if (k < n - 1) requestAnimationFrame(step);
    else btn.disabled = false;
  };
  requestAnimationFrame(step);
}

function renderHero() {
  const d = state.data.overview;
  const c = colors();
  const states = state.data.regimes.states;
  $("#seis-legend").replaceChildren(...[0, 1, 2].map((s) => el("span", {}, [el("i", { style: "background:" + [c.calm, c.normal, c.stress][s] }), REGIME[s] + " (VIX about " + Math.round(states[s].mean_vix) + ")"])));
  const k = d.crash;
  const facts = [
    [spct(k.crash_pct, 1), "S&P 500 fall from " + day(k.peak, { month: "short", day: "numeric" }) + " to " + day(k.trough, { month: "short", day: "numeric" }) + ", 2020"],
    [String(k.crash_trading_days), "trading days from the top to the bottom"],
    [fix(k.vix_max, 2), "VIX close on " + day(k.vix_max_date) + ", the highest on record"],
    [String(k.recovery_trading_days), "trading days to get back to the old high, on " + day(k.recovery)],
  ];
  $("#facts").replaceChildren(...facts.map(([v, t]) => el("div", {}, [el("dd", { text: v }), el("dt", { text: t })])));
  drawSeis();
}

function renderRegimes() {
  const d = state.data.regimes;
  const s = d.summary;
  const c = colors();
  $("#regimes-lead").textContent = "A three state hidden Markov model on daily S&P 500 returns and the VIX puts the start of the COVID stress regime on " + day(s.hmm_crisis_start) + ". A Markov switching model that only sees returns agrees on the start date and ends its high volatility state on " + day(s.ms_crisis_end) + ". The calm regime did not come back for a full month until " + day(s.first_calm_month) + ".";
  const o = state.data.overview;
  const ch = chart("regime-chart");
  const tone = [c.calm, c.normal, c.stress];
  const parts = [[], [], []];
  for (let i = 0; i < o.dates.length; i++) {
    for (let k = 0; k < 3; k++) parts[k].push([o.dates[i], null]);
    const st = o.state[i];
    parts[st][i][1] = o.spx[i];
    if (i > 0 && o.state[i - 1] !== st) parts[o.state[i - 1]][i][1] = o.spx[i];
  }
  const vals = o.spx.filter(isNum);
  ch.setOption(
    base(c, {
      grid: { left: 56, right: 20, top: 36, bottom: 36 },
      legend: legend(c),
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: (items) => { const i = items[0].dataIndex; const st = o.state[i]; return '<div style="opacity:.75">' + esc(day(o.dates[i])) + "</div>" + row(tone[st], fix(o.spx[i], 0), "S&P 500, " + REGIME[st].toLowerCase() + " regime") + row(null, pct(o.p_stress[i], 0), "chance of stress"); } }, tooltipBox(c)),
      yAxis: { type: "log", logBase: 10, min: Math.floor((Math.min(...vals) * 0.9) / 100) * 100, max: Math.ceil((Math.max(...vals) * 1.1) / 1000) * 1000, axisLabel: { color: c.muted }, splitLine: { lineStyle: { color: c.grid } } },
      series: REGIME.map((r, k) => line(r, parts[k], tone[k], { connectNulls: false, emphasis: { disabled: true } })),
    })
  );
  const cc = chart("corr-chart");
  cc.setOption(
    base(c, {
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((v) => fix(v, 2)) }, tooltipBox(c)),
      xAxis: { type: "time", min: d.dates[d.avg_corr.findIndex((v) => isNum(v))], axisLine: { lineStyle: { color: c.rule } }, axisTick: { show: false }, axisLabel: { color: c.muted, hideOverlap: true }, splitLine: { show: false } },
      yAxis: { type: "value", min: 0, max: 1, axisLabel: { color: c.muted }, splitLine: { lineStyle: { color: c.grid } } },
      series: [
        line("Average correlation", pairs(d.dates, d.avg_corr), c.ink, {
          markLine: { silent: true, symbol: "none", lineStyle: { color: c.muted, type: "solid", width: 1 }, label: { show: !narrow(), color: c["ink-2"], formatter: "2015 to 2019 average " + fix(s.pre_covid_avg_corr, 2), position: "insideEndTop" }, data: [{ yAxis: s.pre_covid_avg_corr }] },
        }),
      ],
    })
  );
  const cpl = s.change_points.filter((x) => x >= "2019-06-01" && x <= "2023-12-31").map((x) => day(x));
  const cps = cpl.length > 1 ? cpl.slice(0, -1).join(", ") + " and " + cpl[cpl.length - 1] : cpl.join("");
  $("#regimes-notes").replaceChildren(
    el("p", {}, [el("b", { text: fix(s.peak_avg_corr, 2) }), "average correlation between stocks on " + day(s.peak_avg_corr_date) + ", against " + fix(s.pre_covid_avg_corr, 2) + " before COVID. For a few weeks almost everything moved together."]),
    el("p", {}, [el("b", { text: pct(s.agreement_all, 0) }), "of all days get the same stress or not stress label from both models (kappa " + fix(s.kappa_all, 2) + "). They disagree mostly in 2020 to 2021, when returns calmed down but the VIX stayed high."]),
    el("p", {}, [el("b", { text: plural(cpl.length, "break") }), "in weekly S&P 500 volatility between 2019 and 2023, found by PELT: " + (cps || "none") + "."])
  );
}

function renderEvents() {
  const d = state.data.events.events;
  const list = $("#event-list");
  list.replaceChildren(
    ...d.map((e, i) =>
      el("li", {}, el("button", { type: "button", "aria-current": String(i === state.event), onclick: () => { state.event = i; renderEvents(); } }, [el("time", { datetime: e.date, text: day(e.date) }), el("span", { text: e.name }), el("span", { class: "num", text: spct(e.market.spy_return, 1) })]))
    )
  );
  showEvent(d[state.event]);
}

function showEvent(e) {
  const c = colors();
  const m = e.market;
  $("#event-head").replaceChildren(el("h3", { text: e.name }), el("span", {}, ["S&P 500 ETF ", el("b", { text: spct(m.spy_return, 2) }), " on " + day(e.date)]), el("span", {}, ["That is ", el("b", { text: fix(Math.abs(m.z_vs_estimation), 1) }), " normal daily moves" + (m.z_vs_estimation < 0 ? " down" : " up")]), el("span", {}, ["VIX ", el("b", { text: fix(m.vix, 1) })]));
  const g = e.groups.filter((x) => x.group !== "All stocks").sort((a, b) => a.mean_car - b.mean_car);
  const ch = chart("event-chart");
  ch.setOption(
    base(c, {
      grid: { left: 170, right: 64, top: 12, bottom: 28 },
      tooltip: Object.assign({ trigger: "item", formatter: (p) => { const x = g[p.dataIndex]; return row(null, spct(x.mean_car, 2), x.group) + row(null, fix(x.t_kp, 2), "t after clustering adjustment") + row(null, String(x.n), "stocks"); } }, tooltipBox(c)),
      xAxis: { type: "value", axisLabel: { color: c.muted, formatter: (v) => Math.round(v * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      yAxis: { type: "category", data: g.map((x) => x.group), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: c.ink } },
      series: [
        {
          type: "bar",
          barMaxWidth: 18,
          data: g.map((x) => ({ value: x.mean_car, itemStyle: { color: fade(x.mean_car >= 0 ? c.pos : c.neg, x.p_kp < 0.05 ? 1 : 0.35), borderRadius: x.mean_car >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4] } })),
          label: { show: true, position: "right", color: c["ink-2"], formatter: (p) => spct(p.value, 1) },
        },
      ],
    })
  );
  const list = (title, rows) => el("div", {}, [el("h4", { text: title }), el("table", {}, el("tbody", {}, rows.map((r) => el("tr", {}, [el("td", { text: r.ticker }), el("td", { text: r.sector }), el("td", { text: spct(r.car_0_1, 1) })]))))]);
  $("#movers").replaceChildren(list("Fell most against beta", e.worst.slice(0, 6)), list("Rose most against beta", e.best.slice(0, 6)));
}

function renderSectors() {
  const d = state.data.crash;
  const s = d.summary;
  const c = colors();
  const med = s.median_recover_days;
  const order = Object.entries(med).filter(([k]) => k !== "All stocks").sort((a, b) => a[1] - b[1]);
  $("#sectors-lead").textContent = "The median stock fell " + pct(-s.median_crash_return, 0) + " between " + day(s.peak) + " and " + day(s.trough) + ". " + order[0][0] + " and " + order[1][0] + " got back above their pre-crash price in a median of " + order[0][1] + " and " + order[1][1] + " trading days. " + order[order.length - 1][0] + " took " + order[order.length - 1][1] + ".";
  const sec = d.sectors.slice().sort((a, b) => a.crash_return - b.crash_return);
  const ch = chart("sector-chart");
  ch.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 170, right: 56, top: 32, bottom: 28 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "shadow", shadowStyle: { color: c.grid, opacity: 0.4 } }, formatter: (items) => esc(items[0].name) + items.map((p) => row(p.color, spct(p.value, 1), p.seriesName)).join("") }, tooltipBox(c)),
      xAxis: { type: "value", splitNumber: narrow() ? 3 : 6, axisLabel: { color: c.muted, formatter: (v) => Math.round(v * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      yAxis: { type: "category", data: sec.map((x) => x.sector), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: c.ink } },
      series: [
        { name: "Crash, Feb 19 to Mar 23, 2020", type: "bar", barMaxWidth: 12, barGap: "30%", itemStyle: { color: c.neg, borderRadius: [4, 0, 0, 4] }, data: sec.map((x) => x.crash_return), label: { show: true, position: "left", color: c["ink-2"], fontSize: 12, formatter: (p) => pct(p.value, 0) } },
        { name: "Rebound, to Aug 18, 2020", type: "bar", barMaxWidth: 12, itemStyle: { color: c.pos, borderRadius: [0, 4, 4, 0] }, data: sec.map((x) => x.rebound_return), label: { show: true, position: "right", color: c["ink-2"], fontSize: 12, formatter: (p) => spct(p.value, 0) } },
      ],
    })
  );
  const sectors = Object.keys(d.km).filter((k) => k !== "All stocks").sort();
  if (!state.kmSector) state.kmSector = order[order.length - 1][0];
  chips("km-chips", sectors.map((k) => ({ key: k, label: k })), (k) => k === state.kmSector, (k) => { state.kmSector = k; renderSectors(); });
  const km = chart("km-chart");
  const days = d.km_days;
  km.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 48, right: 20, top: 32, bottom: 40 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: (items) => "<div style='opacity:.75'>Day " + esc(items[0].value[0]) + "</div>" + items.map((p) => row(p.color, pct(p.value[1], 0), p.seriesName)).join("") }, tooltipBox(c)),
      xAxis: { type: "value", name: "Trading days after Mar 23, 2020", nameLocation: "middle", nameGap: 26, nameTextStyle: { color: c.muted }, axisLine: { lineStyle: { color: c.rule } }, axisLabel: { color: c.muted }, splitLine: { show: false }, max: days[days.length - 1] },
      yAxis: { type: "value", min: 0, max: 1, axisLabel: { color: c.muted, formatter: (v) => Math.round(v * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      series: [line("All stocks", pairs(days, d.km["All stocks"]), c.ink, { step: "end" }), line(state.kmSector, pairs(days, d.km[state.kmSector]), c.s1, { step: "end" })],
    })
  );
  chips("reg-chips", Object.keys(OUTCOME).map((k) => ({ key: k, label: OUTCOME[k] })), (k) => k === state.regOutcome, (k) => { state.regOutcome = k; renderSectors(); });
  const reg = d.regression.filter((r) => r.outcome === state.regOutcome && r.sector_effects).reverse();
  const rc = chart("reg-chart");
  rc.setOption(
    base(c, {
      grid: { left: 150, right: 24, top: 12, bottom: 40 },
      tooltip: Object.assign({ trigger: "item", formatter: (p) => { const r = reg[p.dataIndex]; return row(null, spct(r.coef, 1), "per one standard deviation") + row(null, fix(r.t, 2), "t (robust)") + row(null, String(r.n), "stocks"); } }, tooltipBox(c)),
      xAxis: { type: "value", name: "Effect of one standard deviation", nameLocation: "middle", nameGap: 26, nameTextStyle: { color: c.muted }, axisLabel: { color: c.muted, formatter: (v) => (v * 100).toFixed(0) + "pp" }, splitLine: { lineStyle: { color: c.grid } } },
      yAxis: { type: "category", data: reg.map((r) => TRAIT[r.term] || r.term), axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: c.ink } },
      series: [
        {
          type: "custom",
          renderItem: (params, api) => {
            const i = api.value(0);
            const lo = api.coord([api.value(1), i]);
            const hi = api.coord([api.value(2), i]);
            return { type: "line", shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] }, style: { stroke: c["ink-2"], lineWidth: 2 } };
          },
          data: reg.map((r, i) => [i, r.coef - 1.96 * r.se, r.coef + 1.96 * r.se]),
          encode: { x: [1, 2], y: 0 },
          silent: true,
        },
        { type: "scatter", symbolSize: 10, data: reg.map((r) => r.coef), itemStyle: { color: c.s1, borderColor: c.surface, borderWidth: 2 }, markLine: { silent: true, symbol: "none", lineStyle: { color: c.rule, type: "solid" }, label: { show: false }, data: [{ xAxis: 0 }] } },
      ],
    })
  );
  const reg0 = d.regression.find((r) => r.outcome === "crash_return" && r.sector_effects);
  $("#sectors-notes").replaceChildren(
    el("p", {}, [el("b", { text: s.logrank_p < 0.0001 ? "p < 0.0001" : "p = " + fix(s.logrank_p, 4) }), "log-rank test that recovery times differ across sectors."]),
    el("p", {}, [el("b", { text: String(reg0 ? reg0.n : "-") + " stocks, R2 " + fix(reg0 ? reg0.r2 : null, 2) }), "in the crash regression with sector effects. Cash, profits and a low beta protected a stock. Debt and size did not add much once sector is known."]),
    el("p", {}, [el("b", { text: spct(s.ew_vs_rsp_mean_gap_ann, 1) + " a year" }), "how much my survivor universe beat the equal weight S&P 500 ETF (RSP) in 2020 to 2022, with a daily correlation of " + fix(s.ew_vs_rsp_daily_corr, 3) + ". That is the size of the survivorship gap from stocks that were later taken over."])
  );
}

function bestBy(rows, win, key) {
  const r = rows.filter((x) => x.window === win && isNum(x[key]));
  if (!r.length) return null;
  return r.reduce((a, b) => (b[key] < a[key] ? b : a));
}

function renderVol() {
  const d = state.data.vol;
  const c = colors();
  const brk = d.breakdown;
  const b = (m) => brk.find((x) => x.model === m) || {};
  const before = bestBy(d.scores_dev, "before", "qlike");
  const crash = bestBy(d.scores_dev, "crash", "qlike");
  const covid = bestBy(d.scores_dev, "covid", "qlike");
  const inText = (m) => (m === "naive" ? "simply copying last week's volatility" : LABEL[m]);
  $("#vol-lead").textContent = "Target: the variance of each stock over the next five trading days, for all " + state.data.stocks.stocks.length + " stocks, every week. Before COVID the lowest loss came from " + inText(before.model) + ", in the crash weeks from " + inText(crash.model) + ", and over all of 2020 to 2022 from " + inText(covid.model) + ". At the worst point HAR's error was " + fix(b("har").peak_ratio, 0) + " times its calm level and GARCH's " + fix(b("garch").peak_ratio, 0) + " times.";
  const all = ["har", "garch", "lgbm", "lstm", "harx", "gjr", "lgbm_covid"];
  chips("vol-chips", all.map((k) => ({ key: k, label: LABEL[k], color: color(k) })), (k) => state.volModels.includes(k), (k) => { const s = state.volModels; state.volModels = s.includes(k) ? s.filter((x) => x !== k) : s.concat([k]); renderVol(); });
  const ch = chart("vol-chart");
  const shown = all.filter((k) => state.volModels.includes(k));
  ch.setOption(
    base(c, {
      grid: { left: 52, right: 24, top: 20, bottom: 36 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((v) => fix(v, 1) + "x") }, tooltipBox(c)),
      yAxis: { type: "log", logBase: 10, axisLabel: { color: c.muted, formatter: (v) => v + "x" }, splitLine: { lineStyle: { color: c.grid } } },
      series: shown.map((k) => line(LABEL[k], pairs(d.roll_dates, d.roll[k]), color(k), k === shown[0] ? { markArea: { silent: true, itemStyle: { color: c.stress, opacity: 0.07 }, data: [[{ xAxis: "2020-02-20" }, { xAxis: "2020-04-30" }]] } } : {})),
    })
  );
  const wins = ["before", "covid", "crash", "rest_2020", "y2021", "y2022"];
  const models = ["naive", "ewma", "garch", "gjr", "har", "harx", "lgbm", "lgbm_covid", "lstm"];
  const best = {};
  for (const w of wins) best[w] = (bestBy(d.scores_dev, w, "qlike") || {}).model;
  table(
    "vol-table",
    ["Model"].concat(wins.map((w) => WINDOW[w])),
    models.map((m) => [keyCell(m)].concat(wins.map((w) => { const r = d.scores_dev.find((x) => x.window === w && x.model === m); if (!r) return cell("-"); return cell(fix(r.vs_benchmark, 2), best[w] === m ? "best" : null, r.mcs_p >= 0.1 ? el("span", { class: "dot", title: "in the model confidence set" }) : null); })))
  );
  const sp = chart("spy-chart");
  sp.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 52, right: 24, top: 36, bottom: 36 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((v) => pct(v, 0)) }, tooltipBox(c)),
      yAxis: { type: "value", axisLabel: { color: c.muted, formatter: (v) => Math.round(v * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      dataZoom: [{ type: "inside", startValue: "2019-06-01", endValue: "2021-06-30" }],
      series: [line("What happened", pairs(d.spy_dates, d.spy.y), c.ink), line("GARCH forecast", pairs(d.spy_dates, d.spy.garch), color("garch")), line("VIX", pairs(d.spy_dates, d.spy.vix_implied), c.muted)],
    })
  );
}

function renderRank() {
  const d = state.data.rank;
  const c = colors();
  const s = d.summary;
  const sc = d.scores_dev;
  const g = (m, w, k) => { const r = sc.find((x) => x.model === m && x.window === w); return r ? r[k] : null; };
  const since = s.umd_rank_since.slice(0, 4);
  const worst = s.umd_days_worse === 0 ? "its worst day since " + since : "with only " + plural(s.umd_days_worse, "worse day") + " since " + since;
  $("#rank-lead").textContent = "Every week the models rank all stocks by their expected return over the next week. The portfolio buys the top 10% and shorts the bottom 10%, after 10 basis points of trading cost. LightGBM's rank correlation with next week's returns was " + fix(g("lgbm", "before", "mean_ic"), 3) + " before COVID and " + fix(g("lgbm", "covid", "mean_ic"), 3) + " in 2020 to 2022. Short-term reversal, the simplest signal here, did best in the COVID years. On the vaccine news day the momentum factor lost " + pct(-s.umd_return, 1) + ", " + worst + ".";
  const models = ["mom", "ridge", "rev", "lgbm", "lgbm_covid"];
  const ch = chart("rank-chart");
  ch.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 52, right: 24, top: 36, bottom: 36 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((v) => "$" + fix(v, 2)) }, tooltipBox(c)),
      yAxis: { type: "value", scale: true, axisLabel: { color: c.muted, formatter: (v) => "$" + v.toFixed(1) }, splitLine: { lineStyle: { color: c.grid } } },
      series: models.map((m, i) =>
        line(LABEL[m], pairs(d.dates, d.wealth[m]), color(m), i === 0 ? { markLine: { silent: true, symbol: "none", lineStyle: { color: c.muted, type: "solid", width: 1 }, label: { color: c["ink-2"], position: "insideEndTop", fontSize: 12 }, data: [{ xAxis: s.vaccine_day, label: { formatter: "Vaccine news" } }, { xAxis: "2023-01-01", label: { formatter: "Holdout starts" } }] } } : {})
      ),
    })
  );
  const ms = ["mom", "rev", "ridge", "lgbm", "lgbm_covid"];
  table(
    "rank-table",
    ["Model", "IC 2018 to 2019", "IC 2020 to 2022", "IC crash weeks", "Net per year 2018 to 2019", "Net per year 2020 to 2022", "Sharpe 2020 to 2022"],
    ms.map((m) => [keyCell(m), cell(fix(g(m, "before", "mean_ic"), 3)), cell(fix(g(m, "covid", "mean_ic"), 3)), cell(fix(g(m, "crash", "mean_ic"), 3)), cell(spct(g(m, "before", "net_ann"), 1)), cell(spct(g(m, "covid", "net_ann"), 1)), cell(fix(g(m, "covid", "net_sharpe"), 2))])
  );
  const diff = sc.find((x) => x.model === "lgbm_covid minus lgbm" && x.window === "covid");
  $("#rank-notes").replaceChildren(
    el("p", {}, [el("b", { text: spct(s.ls_returns.mom, 1) }), "for my momentum long-short portfolio on Nov 9, 2020, the day of the Pfizer news. LightGBM's portfolio " + (s.ls_returns.lgbm < 0 ? "lost " + pct(-s.ls_returns.lgbm, 1) : "made " + pct(s.ls_returns.lgbm, 1)) + " the same day."]),
    el("p", {}, [el("b", { text: diff ? fix(diff.mean_ic, 4) : "-" }), "change in mean rank correlation from adding COVID data to LightGBM in 2020 to 2022 (t " + (diff ? fix(diff.ic_t, 2) : "-") + ")."])
  );
}

function renderWarn() {
  const d = state.data.warn;
  const c = colors();
  const s = d.summary_dev;
  const fa = s.first_alarm;
  const start = s.episode_starts[0];
  const lr = runs(s.alarm_days.logit || []);
  const after = lr.length > 1 ? ", went quiet, and raised the next one on " + day(lr[1]) : "";
  $("#warn-lead").textContent = "A stress episode starts the first day the VIX closes at 30 or more after at least 20 calm days. The models are trained on data back to 2006 and refit every month. In 2020 the VIX first closed above 30 on " + day(start) + ". The logistic model raised an alarm on " + (fa.logit ? day(fa.logit) : "no day") + after + ". LightGBM's first alarm came on " + (fa.lgbm ? day(fa.lgbm) : "no day") + " and the VIX only model's on " + (fa.naive ? day(fa.naive) : "no day") + ". No model gave a steady warning more than a few days ahead.";
  const zooms = { all: ["2018-01-01", "2022-12-31", "2018 to 2022"], covid: ["2019-12-01", "2020-04-30", "Early 2020"], y2022: ["2021-10-01", "2022-12-31", "2021 to 2022"] };
  chips("warn-zoom", Object.entries(zooms).map(([k, v]) => ({ key: k, label: v[2] })), (k) => k === state.warnZoom, (k) => { state.warnZoom = k; renderWarn(); });
  const [a, b] = zooms[state.warnZoom];
  warnChart("warn-chart", d, a, b, c);
  const eps = d.episodes_dev || [];
  table(
    "warn-table",
    ["Episode start", "VIX", "VIX only", "Logistic", "LightGBM"],
    eps.map((e) => [cell(day(e.episode_start)), cell(fix(e.vix, 1)), cell(e.naive_warned ? plural(e.naive_lead_days, "day") + " early" : "missed"), cell(e.logit_warned ? plural(e.logit_lead_days, "day") + " early" : "missed"), cell(e.lgbm_warned ? plural(e.lgbm_lead_days, "day") + " early" : "missed")])
  );
}

function warnChart(id, d, a, b, c) {
  const i0 = d.dates.findIndex((x) => x >= a);
  let i1 = d.dates.findIndex((x) => x > b);
  if (i1 < 0) i1 = d.dates.length;
  const dates = d.dates.slice(i0, i1);
  const keys = [["naive", "vix_only"], ["logit", "logit"], ["lgbm", "lgbm"]];
  const starts = d.starts.filter((x) => x >= a && x <= b);
  const ch = chart(id);
  ch.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 48, right: 24, top: 36, bottom: 36 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((v) => pct(v, 0)) }, tooltipBox(c)),
      yAxis: { type: "value", min: 0, max: 1, axisLabel: { color: c.muted, formatter: (v) => Math.round(v * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      series: keys.map(([k, m], i) =>
        line(LABEL[m], pairs(dates, d.p[k].slice(i0, i1)), color(m), i === 0 ? { markLine: { silent: true, symbol: "none", lineStyle: { color: c.stress, type: "solid", width: 1 }, label: { show: false }, data: starts.map((x) => ({ xAxis: x })) } } : {})
      ),
    })
  );
}

const PICKS = ["CCL", "DAL", "MAR", "XOM", "SPG", "AMZN", "NFLX", "CLX", "NVDA", "AAPL", "JPM", "BA"];

function renderSearch() {
  const idx = state.data.stocks.stocks;
  $("#stocks-lead").textContent = "All " + idx.length + " stocks that were in the S&P 500 at the end of 2019 and still trade today. Search by ticker or company name.";
  $("#tickers").replaceChildren(...idx.map((s) => el("option", { value: s.ticker, label: s.name })));
  $("#picks").replaceChildren(...PICKS.filter((t) => idx.some((s) => s.ticker === t)).map((t) => el("button", { type: "button", onclick: () => showStock(t) }, t)));
  $("#search").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = $("#q").value.trim().toUpperCase();
    if (!q) return;
    const hit = idx.find((s) => s.ticker === q) || idx.find((s) => (s.name || "").toUpperCase().includes(q));
    if (hit) showStock(hit.ticker);
    else $("#stock").replaceChildren(el("p", { class: "empty", text: "No stock matches " + $("#q").value.trim() + ". Try a ticker like CCL or a name like Carnival." }));
  });
}

async function showStock(t) {
  let s;
  try {
    s = await load("stocks/" + encodeURIComponent(t));
  } catch (err) {
    $("#stock").replaceChildren(el("p", { class: "empty", text: "Could not load " + t + ". " + err.message }));
    return;
  }
  state.stock = s;
  drawStock();
}

function drawStock() {
  const s = state.stock;
  if (!s) return;
  const c = colors();
  const tr = s.traits || {};
  const box = $("#stock");
  box.replaceChildren(
    el("div", { class: "stock-head" }, [el("h3", { text: s.ticker }), el("span", { text: s.name || "" }), el("span", { text: [s.sector, s.industry].filter(Boolean).join(", ") })]),
    el(
      "dl",
      { class: "stats" },
      [
        ["Crash, Feb 19 to Mar 23, 2020", spct(s.crash, 1)],
        ["Rebound, to Aug 18, 2020", spct(s.rebound, 1)],
        ["Total, 2020 to 2022", spct(s.total, 1)],
        [isNum(s.recover_days) ? "Trading days to get back above its Feb 19, 2020 price" : "Back above its Feb 19, 2020 price by the end of 2022", isNum(s.recover_days) ? String(s.recover_days) : "No"],
        ["Beta in 2019", fix(tr.beta, 2)],
        ["Cash to assets", pct(tr.cash_to_assets, 0)],
      ].map(([k, v]) => el("div", {}, [el("dd", { text: v }), el("dt", { text: k })]))
    ),
    el("div", { class: "split" }, [
      el("figure", {}, [el("figcaption", { text: "Price against the S&P 500 ETF, both 100 at the end of 2019" }), el("div", { class: "chart", id: "stock-price" })]),
      el("figure", {}, [el("figcaption", { text: "Next week volatility, annualized: what happened against the models" }), el("div", { class: "chart", id: "stock-vol" })]),
    ]),
    el("div", { class: "split" }, [
      el("figure", {}, [el("figcaption", { text: "Where LightGBM ranked this stock each week (100% means top)" }), el("div", { class: "chart short", id: "stock-rank" })]),
      el("figure", {}, [el("figcaption", { text: "Abnormal return on each event, event day plus one" }), el("div", { class: "table-wrap" }, el("table", {}, el("tbody", {}, (s.events || []).map((e) => el("tr", {}, [el("td", { text: e.event }), el("td", { text: spct(e.car_0_1, 1) })])))))]),
    ])
  );
  const p = chart("stock-price");
  p.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 48, right: 20, top: 36, bottom: 32 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((v) => fix(v, 1)) }, tooltipBox(c)),
      yAxis: { type: "value", scale: true, axisLabel: { color: c.muted }, splitLine: { lineStyle: { color: c.grid } } },
      series: [line(s.ticker, pairs(s.price_dates, s.price), c.s1, { markArea: { silent: true, itemStyle: { color: c.stress, opacity: 0.07 }, data: [[{ xAxis: "2020-02-19" }, { xAxis: "2020-03-23" }]] } }), line("S&P 500 ETF", pairs(s.price_dates, s.spy), c.muted)],
    })
  );
  const v = chart("stock-vol");
  const vk = [["f_har", "har"], ["f_garch", "garch"], ["f_lgbm", "lgbm"], ["f_lstm", "lstm"]];
  v.setOption(
    base(c, {
      legend: legend(c),
      grid: { left: 48, right: 20, top: 36, bottom: 32 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((x) => pct(x, 0)) }, tooltipBox(c)),
      yAxis: { type: "value", axisLabel: { color: c.muted, formatter: (x) => Math.round(x * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      dataZoom: [{ type: "inside", startValue: "2019-09-01", endValue: "2021-06-30" }],
      series: [line("What happened", pairs(s.vol_dates, s.vol.y), c.ink)].concat(vk.map(([f, m]) => line(LABEL[m], pairs(s.vol_dates, s.vol[f]), color(m)))),
    })
  );
  const r = chart("stock-rank");
  r.setOption(
    base(c, {
      grid: { left: 48, right: 20, top: 12, bottom: 32 },
      tooltip: Object.assign({ trigger: "axis", axisPointer: { type: "line", lineStyle: { color: c.muted } }, formatter: axisTip((x) => pct(x, 0)) }, tooltipBox(c)),
      yAxis: { type: "value", min: 0, max: 1, axisLabel: { color: c.muted, formatter: (x) => Math.round(x * 100) + "%" }, splitLine: { lineStyle: { color: c.grid } } },
      series: [line("LightGBM rank", pairs(s.rank_dates, s.rank), color("lgbm"), { lineStyle: { width: 1.5, color: color("lgbm") } })],
    })
  );
}

function renderHoldout() {
  const v = state.data.vol;
  const r = state.data.rank;
  const w = state.data.warn;
  const c = colors();
  const grid = $("#holdout-grid");
  if (!v.scores_holdout) {
    $("#holdout-lead").textContent = "The holdout has not been scored yet. Run python -m stockpred holdout.";
    grid.replaceChildren();
    return;
  }
  const best = bestBy(v.scores_holdout, "after", "qlike");
  const tariff = bestBy(v.scores_holdout, "tariff", "qlike");
  const sum = w.summary_holdout || { first_alarm: {}, episode_starts: [] };
  const st = sum.episode_starts.length ? day(sum.episode_starts[0]) : "no day";
  $("#holdout-lead").textContent = "Every model setting was fixed using data up to 2022. Then 2023 to 2025 was scored once. The lowest volatility loss over the three years came from " + LABEL[best.model] + ", and in the tariff weeks from " + LABEL[tariff.model] + ". The VIX crossed 30 on " + st + ". The logistic model's first alarm in that window came on " + (sum.first_alarm.logit ? day(sum.first_alarm.logit) : "no day") + ".";
  const models = ["garch", "gjr", "har", "harx", "lgbm", "lgbm_covid", "lstm"];
  const vt = el("table", { class: "score" });
  const wins = ["after", "aug_2024", "tariff"];
  vt.append(el("thead", {}, el("tr", {}, ["Volatility loss vs HAR"].concat(wins.map((x) => WINDOW[x])).map((h) => el("th", { text: h })))), el("tbody", {}, models.map((m) => el("tr", {}, [keyCell(m)].concat(wins.map((x) => { const q = v.scores_holdout.find((y) => y.window === x && y.model === m); return cell(q ? fix(q.vs_benchmark, 2) : "-"); }))))));
  const rt = el("table", { class: "score" });
  const rs = r.scores_holdout || [];
  rt.append(el("thead", {}, el("tr", {}, ["Ranking, 2023 to 2025", "Mean IC", "Net per year", "Sharpe"].map((h) => el("th", { text: h })))), el("tbody", {}, ["mom", "ridge", "lgbm", "lgbm_covid"].map((m) => { const q = rs.find((y) => y.window === "after" && y.model === m) || {}; return el("tr", {}, [keyCell(m), cell(fix(q.mean_ic, 3)), cell(spct(q.net_ann, 1)), cell(fix(q.net_sharpe, 2))]); })));
  const eps = w.episodes_holdout || [];
  const wt = el("table", { class: "score" });
  wt.append(el("thead", {}, el("tr", {}, ["Holdout episode", "VIX only", "Logistic", "LightGBM"].map((h) => el("th", { text: h })))), el("tbody", {}, eps.filter((e) => e.window === "after").map((e) => el("tr", {}, [cell(day(e.episode_start)), cell(e.naive_warned ? plural(e.naive_lead_days, "day") + " early" : "missed"), cell(e.logit_warned ? plural(e.logit_lead_days, "day") + " early" : "missed"), cell(e.lgbm_warned ? plural(e.lgbm_lead_days, "day") + " early" : "missed")]))));
  grid.replaceChildren(el("div", { class: "table-wrap" }, vt), el("div", {}, [el("div", { class: "table-wrap" }, rt), el("div", { class: "table-wrap", style: "margin-top:20px" }, wt)]));
  warnChart("tariff-chart", w, "2025-02-14", "2025-04-30", c);
}

function renderMethod() {
  const k = state.data.overview.crash;
  const parts = [
    ["Data", "Daily prices for the " + k.stocks + " stocks from Yahoo Finance, 2015 to 2025, plus SPY, RSP, the 11 sector ETFs, the S&P 500 index, the VIX and VIX3M from 2005 or as far back as Yahoo has them. Rates, credit spreads, jobless claims, the Fed balance sheet and two news based uncertainty indexes from FRED, each lagged by its release delay. Fama-French factors, SEC balance sheet data for the end of 2019, and COVID cases and lockdown stringency from the New York Times, Johns Hopkins and Oxford."],
    ["Universe", "The S&P 500 as it stood at the end of 2019, so nothing is picked with hindsight. Renamed tickers were mapped by hand and two bad Yahoo price adjustments were fixed. Companies that were bought out or went under after 2019 have no Yahoo history, so they are left out. The RSP comparison above puts that survivorship gap at " + pct(state.data.crash.summary.ew_vs_rsp_mean_gap_ann, 1) + " a year."],
    ["Regimes and events", "A three state Gaussian hidden Markov model on returns and the log VIX, checked against a Markov switching model and PELT change points. Event abnormal returns use a market model fit on 250 days that skip the crash, with the Kolari and Pynnonen correction for event day clustering."],
    ["Volatility models", "Last week's volatility, EWMA, GARCH and GJR-GARCH refit every quarter, HAR per stock, LightGBM on log variance with early stopping on the last half year of each training window, and a small LSTM I wrote in numpy. Scored with QLIKE, Diebold-Mariano tests and the model confidence set."],
    ["Ranking and warning", "Weekly cross sectional ranking with ridge on 14 stock features and LightGBM on the same 14 plus three market features, refit monthly with an expanding window. The warning models are a logistic regression and LightGBM on 18 market, credit, news and COVID features, trained on data back to 2006 and refit every month."],
    ["Holdout", "Every setting lives in config.toml and was frozen on data up to 2022. The 2023 to 2025 numbers come from one separate scoring run."],
  ];
  $("#method-body").replaceChildren(...parts.map(([h, t]) => el("div", {}, [el("h3", { text: h }), el("p", { text: t })])));
}

function renderAll() {
  renderHero();
  renderRegimes();
  renderEvents();
  renderSectors();
  renderVol();
  renderRank();
  renderWarn();
  renderHoldout();
  renderMethod();
  drawStock();
}

function setTheme(next) {
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem("stockpred-theme", next);
  } catch (err) {
    void err;
  }
  $("#theme").textContent = next === "dark" ? "Light" : "Dark";
  renderAll();
}

function currentTheme() {
  const t = document.documentElement.getAttribute("data-theme");
  if (t) return t;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function initTabs() {
  const tabs = ["vol", "rank", "warn"];
  for (const t of tabs) {
    $("#t-" + t).addEventListener("click", () => {
      for (const u of tabs) {
        $("#t-" + u).setAttribute("aria-selected", String(u === t));
        $("#tab-" + u).hidden = u !== t;
      }
      for (const id of Object.keys(state.charts)) state.charts[id].resize();
    });
  }
}

async function main() {
  try {
    const saved = localStorage.getItem("stockpred-theme");
    if (saved) document.documentElement.setAttribute("data-theme", saved);
  } catch (err) {
    void err;
  }
  $("#theme").textContent = currentTheme() === "dark" ? "Light" : "Dark";
  $("#theme").addEventListener("click", () => setTheme(currentTheme() === "dark" ? "light" : "dark"));
  initTabs();
  try {
    const names = ["overview", "regimes", "events", "crash", "vol", "rank", "warn", "stocks/index"];
    const got = await Promise.all(names.map(load));
    names.forEach((n, i) => (state.data[n === "stocks/index" ? "stocks" : n] = got[i]));
  } catch (err) {
    $(".intro .lead").textContent = "The results did not load (" + err.message + "). Run python -m stockpred site and serve the site folder.";
    return;
  }
  renderAll();
  renderSearch();
  showStock("CCL");
  $("#replay").addEventListener("click", replay);
  $("#seis").addEventListener("mousemove", seisHover);
  $("#seis").addEventListener("mouseleave", () => { $("#seis-tip").hidden = true; });
  let timer = null;
  window.addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      drawSeis();
      for (const id of Object.keys(state.charts)) state.charts[id].resize();
    }, 150);
  });
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  media.addEventListener("change", () => {
    if (!document.documentElement.getAttribute("data-theme")) renderAll();
  });
}

main();
