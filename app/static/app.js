"use strict";

const POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"];
const DAY_LABELS = ["Today", "1 day ago", "2 days ago", "3 days ago", "4 days ago", "5 days ago", "6 days ago", "7 days ago"];
// A real-looking Delhi winter week, to show what a filled form looks like (not a record from the dataset).
const EXAMPLE = {
  city: "Delhi", date: "2019-11-06",
  history: [358, 330, 301, 262, 244, 220, 213, 201],
  pollutants: { "PM2.5": 235, PM10: 390, NO: 40, NO2: 62, NOx: 70, NH3: 38, CO: 2.1, SO2: 15, O3: 28, Benzene: 6, Toluene: 12 },
  pm25: [235, 210, 170, 150, 140, 120, 115],
};

const $ = (id) => document.getElementById(id);

function field(container, id, label, step) {
  const wrap = document.createElement("label");
  wrap.textContent = label;
  const input = document.createElement("input");
  input.type = "number"; input.id = id; input.min = "0"; input.step = step || "any"; input.inputMode = "decimal";
  wrap.appendChild(input);
  container.appendChild(wrap);
}

function build() {
  DAY_LABELS.forEach((label, i) => field($("history"), `h${i}`, label));
  POLLUTANTS.forEach((p) => field($("pollutants"), `p-${p}`, p));
  for (let i = 0; i < 7; i++) field($("pm25history"), `m${i}`, DAY_LABELS[i]);
  $("date").value = new Date().toISOString().slice(0, 10);
}

function number(id) {
  const raw = $(id).value.trim();
  return raw === "" ? null : Number(raw);
}

function payload() {
  const pollutants = {};
  POLLUTANTS.forEach((p) => { const v = number(`p-${p}`); if (v !== null) pollutants[p] = v; });
  const trim = (list) => { while (list.length && list[list.length - 1] === null) list.pop(); return list; };
  return {
    city: $("city").value, date: $("date").value,
    aqi_history: trim(DAY_LABELS.map((_, i) => number(`h${i}`))),
    pollutants,
    pm25_history: trim(Array.from({ length: 7 }, (_, i) => number(`m${i}`))),
  };
}

function categoryClass(name) { return "cat-" + name.toLowerCase().replace(/\s+/g, "-"); }

function setCategory(el, name) {
  el.textContent = name;
  el.className = "pill " + categoryClass(name);
}

const SVG = "http://www.w3.org/2000/svg";
const state = { data: null, selected: 0 };

function svg(tag, attrs, text) {
  const el = document.createElementNS(SVG, tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
  if (text !== undefined) el.textContent = text;
  return el;
}

function weekday(iso) {
  return new Date(iso + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
}

function drawChart(today, outlook) {
  const chart = $("chart");
  chart.replaceChildren();
  const W = 560, H = 190, L = 40, R = 12, T = 12, B = 30;
  const top = Math.min(500, Math.max(120, today, ...outlook.map((o) => o.range_80[1])) * 1.08);
  const x = (i) => L + (i / outlook.length) * (W - L - R);
  const y = (v) => T + (1 - v / top) * (H - T - B);
  [0, 0.5, 1].forEach((f) => {
    const v = Math.round(top * f);
    chart.appendChild(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "gridline" }));
    chart.appendChild(svg("text", { x: L - 6, y: y(v) + 4, class: "axis", "text-anchor": "end" }, v));
  });
  const points = [[0, today, today, today], ...outlook.map((o, i) => [i + 1, o.aqi, o.range_80[0], o.range_80[1]])];
  const upper = points.map((p) => `${x(p[0])},${y(p[3])}`);
  const lower = points.slice().reverse().map((p) => `${x(p[0])},${y(p[2])}`);
  chart.appendChild(svg("polygon", { points: [...upper, ...lower].join(" "), class: "band" }));
  chart.appendChild(svg("polyline", { points: points.map((p) => `${x(p[0])},${y(p[1])}`).join(" "), class: "line" }));
  points.forEach((p, i) => {
    const on = i === state.selected + 1;
    chart.appendChild(svg("circle", { cx: x(p[0]), cy: y(p[1]), r: on ? 6 : 4, class: "dot" + (on ? " on" : "") }));
    chart.appendChild(svg("text", { x: x(p[0]), y: H - 10, class: "axis", "text-anchor": "middle" }, i === 0 ? "today" : "+" + i));
  });
}

function showDay(i) {
  state.selected = i;
  const day = state.data.outlook[i];
  document.querySelectorAll("#days button").forEach((b, k) => { b.setAttribute("aria-selected", String(k === i)); b.classList.toggle("on", k === i); });
  $("dayTitle").textContent = (day.days_ahead === 1 ? "Tomorrow" : `In ${day.days_ahead} days`) + ", " + weekday(day.date);
  $("fAqi").textContent = Math.round(day.aqi);
  setCategory($("fCat"), day.category);
  $("range").textContent = `${Math.round(day.range_80[0])} to ${Math.round(day.range_80[1])}`;
  $("held").textContent = `(held on ${Math.round(day.range_held_on_test * 100)}% of test days)`;
  $("advice").textContent = day.advice;
  $("explanation").textContent = day.explanation;
  const bars = $("bars");
  bars.replaceChildren();
  const largest = Math.max(1, ...day.contributions.map((c) => Math.abs(c.effect)));
  day.contributions.forEach((c) => {
    const li = document.createElement("li");
    const name = document.createElement("span"); name.textContent = c.label;
    const track = document.createElement("span"); track.className = "track";
    const fill = document.createElement("span"); fill.className = "fill " + (c.effect >= 0 ? "up" : "down");
    const width = (Math.abs(c.effect) / largest) * 50;
    fill.style.width = width + "%";
    fill.style.left = c.effect >= 0 ? "50%" : 50 - width + "%";
    const mid = document.createElement("span"); mid.className = "mid";
    track.append(fill, mid);
    const value = document.createElement("span"); value.textContent = (c.effect > 0 ? "+" : "") + c.effect;
    li.append(name, track, value);
    bars.appendChild(li);
  });
  drawChart(state.data.today.aqi, state.data.outlook);
}

function show(data) {
  state.data = data;
  $("todayAqi").textContent = Math.round(data.today.aqi);
  setCategory($("todayCat"), data.today.category);
  $("notes").textContent = data.notes.join(" ");
  $("caveat").textContent = data.caveat;
  const days = $("days");
  days.replaceChildren();
  data.outlook.forEach((day, i) => {
    const button = document.createElement("button");
    button.type = "button"; button.setAttribute("role", "tab");
    const label = document.createElement("span"); label.className = "d"; label.textContent = day.days_ahead === 1 ? "Tomorrow" : "+" + day.days_ahead + " days";
    const value = document.createElement("span"); value.className = "v " + categoryClass(day.category); value.textContent = Math.round(day.aqi);
    const date = document.createElement("span"); date.className = "dt"; date.textContent = weekday(day.date);
    button.append(label, value, date);
    button.addEventListener("click", () => showDay(i));
    days.appendChild(button);
  });
  $("result").hidden = false;
  showDay(0);
}

function fillExample() {
  $("city").value = EXAMPLE.city; $("date").value = EXAMPLE.date;
  EXAMPLE.history.forEach((v, i) => { $(`h${i}`).value = v; });
  POLLUTANTS.forEach((p) => { $(`p-${p}`).value = EXAMPLE.pollutants[p]; });
  EXAMPLE.pm25.forEach((v, i) => { $(`m${i}`).value = v; });
  document.querySelector("details").open = true;
}

async function submit(event) {
  event.preventDefault();
  const error = $("error");
  error.hidden = true;
  $("go").disabled = true;
  try {
    const response = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload()) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Something went wrong");
    show(data);
  } catch (e) {
    $("result").hidden = true;
    error.textContent = e.message;
    error.hidden = false;
  } finally {
    $("go").disabled = false;
  }
}

build();
$("form").addEventListener("submit", submit);
$("example").addEventListener("click", fillExample);
