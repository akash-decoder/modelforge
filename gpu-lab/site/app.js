import { N, M, D, cpu, nearest, vote, webgpu, webgl } from "./compute.js";
const $ = (id) => document.getElementById(id);
const paths = {
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  activity: "M2 12h5l3-9 4 18 3-9h5",
  code: "M8 6l-6 6 6 6m8-12 6 6-6 6M14 3l-4 18",
  out: "M6 18 18 6M7 6h11v11",
  play: "M6 4 20 12 6 20z",
  db: "M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
  pen: "m4 16 13-13 4 4-13 13-5 1zM14 6l4 4",
  left: "m15 6-6 6 6 6",
  right: "m9 6 6 6-6 6",
  down: "m6 9 6 6 6-6",
  shuffle:
    "M3 6h3c5 0 7 12 12 12h3m-4-4 4 4-4 4M3 18h3c2 0 3-2 4-3M14 9c1-2 2-3 4-3h3m-4-4 4 4-4 4",
  trash: "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.4",
  save: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  close: "m6 6 12 12m0-12L6 18",
  ok: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0m-14 0 3 3 5-6",
  github:
    "M9 22v-4c-4 1-4-2-6-3M15 22v-4c0-1-.3-1.8-1-2.3 3.3-.4 6.8-1.6 6.8-7A5.4 5.4 0 0 0 19.4 5 5 5 0 0 0 19.3 1.8S18 1.4 15 3a13 13 0 0 0-6 0C6 1.4 4.7 1.8 4.7 1.8A5 5 0 0 0 4.6 5 5.4 5.4 0 0 0 3.2 8.7c0 5.4 3.5 6.6 6.8 7A3 3 0 0 0 9 18",
};
const icon = (name) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  paths[name] +
  '"/></svg>';
document
  .querySelectorAll("[data-i]")
  .forEach((el) => (el.outerHTML = icon(el.dataset.i)));
let db,
  labels,
  queries,
  actual,
  predicted,
  selection = 13,
  drawing = false,
  start = 12,
  pool = [],
  ink = new Uint8Array(64);
const all = Array.from({ length: M }, (_, i) => i);
const current = () =>
  drawing ? ink : queries.subarray(selection * D, (selection + 1) * D);
const size = () =>
  Math.min(
    pool.length,
    innerWidth < 360
      ? 4
      : innerWidth < 580
        ? 5
        : innerWidth < 760
          ? 8
          : innerWidth < 980
            ? 10
            : 12,
  );
function read(bytes) {
  if (bytes.length !== N * 65 + M * 66) throw Error("Invalid dataset");
  db = bytes.slice(0, N * D);
  labels = bytes.slice(N * D, N * 65);
  queries = new Uint8Array(M * D);
  actual = [];
  predicted = [];
  for (let i = 0; i < M; i++) {
    const row = bytes.subarray(N * 65 + i * 66, N * 65 + (i + 1) * 66);
    queries.set(row.slice(0, D), i * D);
    actual.push(row[D]);
    predicted.push(row[D + 1]);
  }
  pool = all;
}
function paint(
  values,
  mode = "light",
  canvas = document.createElement("canvas"),
) {
  const dark = mode === "dark",
    small = mode === "small" || mode === "active";
  const a = dark ? [34, 53, 69] : small ? [232, 237, 241] : [230, 236, 239],
    b = dark ? [89, 248, 209] : mode === "small" ? [51, 70, 85] : [0, 127, 111];
  const gap = dark ? 6 : small ? 3 : 5;
  canvas.width = canvas.height = 480 - gap;
  const c = canvas.getContext("2d");
  values.forEach((v, i) => {
    const t = v / 16;
    c.fillStyle =
      "rgb(" + a.map((x, j) => Math.round(x + (b[j] - x) * t)).join(",") + ")";
    c.beginPath();
    c.roundRect(
      (i % 8) * 60,
      Math.floor(i / 8) * 60,
      60 - gap,
      60 - gap,
      dark ? 6 : 5,
    );
    c.fill();
  });
  return canvas;
}
function strip() {
  const count = size();
  $("strip").replaceChildren();
  $("strip").style.gridTemplateColumns = "repeat(" + count + ",minmax(0,1fr))";
  for (let i = 0; i < count; i++) {
    const n = pool[(start + i) % pool.length],
      active = !drawing && selection === n;
    const btn = document.createElement("button");
    btn.setAttribute("aria-pressed", active);
    btn.title = "Sample " + (n + 1) + " · Digit " + actual[n];
    btn.setAttribute("aria-label", btn.title);
    btn.append(
      paint(queries.slice(n * D, (n + 1) * D), active ? "active" : "small"),
    );
    btn.onclick = () => {
      choose(n);
      $("strip").children[i]?.focus({ preventScroll: true });
    };
    $("strip").append(btn);
  }
  for (const id of ["back", "forward"]) $(id).disabled = count === pool.length;
}
function choose(n) {
  selection = n;
  drawing = false;
  const pos = pool.indexOf(n);
  if ((pos - start + pool.length) % pool.length >= size()) start = pos;
  render();
}
function render() {
  $("sample").hidden = drawing;
  $("drawing").hidden = !drawing;
  $("dataset").setAttribute("aria-pressed", !drawing);
  $("draw").setAttribute("aria-pressed", drawing);
  $("digit").classList.toggle("edit", drawing);
  $("counter").textContent =
    "Sample " + String(selection + 1).padStart(3, "0") + " / 360";
  strip();
  classify();
}
function classify() {
  const q = current(),
    k = Number($("k").value),
    blank = !q.some(Boolean);
  paint(q, "dark", $("digit"));
  const distances = cpu(q, db),
    top = nearest(distances, k);
  $("neighbors").classList.toggle("five", k === 5);
  $("neighbors").replaceChildren();
  for (const [rank, j] of top.entries()) {
    const row = db.subarray(j * D, (j + 1) * D),
      b = document.createElement("button");
    b.innerHTML =
      '<span class="row"><span>' +
      (blank ? "Draw" : "Digit " + labels[j]) +
      '</span><span class="rank">#' +
      (rank + 1) +
      "</span></span>";
    b.append(paint(blank ? new Uint8Array(64) : row));
    const info = document.createElement("span");
    info.textContent = blank ? "—" : "d² " + distances[j];
    b.append(info);
    b.disabled = blank;
    b.onclick = () => details(j, distances[j], q, row);
    $("neighbors").append(b);
  }
  const { value, count } = vote(top, labels),
    wrong = !drawing && actual[selection] !== value;
  $("verdict").classList.toggle("wrong", wrong);
  const stat = (title, val) =>
    "<div>" + title + "<strong>" + val + "</strong></div>";
  $("verdict").innerHTML =
    stat("Prediction", blank ? "—" : value) +
    stat("Votes", blank ? "—" : count + " of " + k) +
    (drawing
      ? ""
      : stat("Actual", actual[selection]) +
        '<span class="badge">' +
        icon(wrong ? "info" : "ok") +
        (wrong ? "Mismatch" : "Match") +
        "</span>");
  $("explain").textContent = blank
    ? "Draw a digit to see its closest matches."
    : "Lower d² means a closer match. Select a neighbor to compare pixels.";
}
function details(j, distance, q, row) {
  const frame = document.createElement("div");
  frame.className = "row";
  for (const [title, data] of [
    ["Input", q],
    ["Reference " + (j + 1), row],
    ["Absolute gap", q.map((x, i) => Math.abs(x - row[i]))],
  ]) {
    const fig = document.createElement("figure");
    fig.append(paint(data), title);
    frame.append(fig);
  }
  const p = document.createElement("p");
  p.textContent =
    "The squared distance is " +
    distance +
    ". Each of the 64 pixel differences is squared and added to the total.";
  $("detailbody").replaceChildren(frame, p);
  $("detail").showModal();
}
$("close").onclick = () => $("detail").close();
$("detail").onclick = (e) => {
  const box = $("detail").getBoundingClientRect();
  if (
    e.clientX < box.left ||
    e.clientX > box.right ||
    e.clientY < box.top ||
    e.clientY > box.bottom
  )
    $("detail").close();
};
$("draw").onclick = () => {
  drawing = true;
  render();
};
$("clear").onclick = () => {
  ink.fill(0);
  classify();
};
$("dataset").onclick = () => choose(selection);
$("k").onchange = classify;
$("filter").onchange = () => {
  pool =
    $("filter").value === "all"
      ? all
      : all.filter((n) => actual[n] !== predicted[n]);
  start = 0;
  choose(pool[0]);
};
for (const [id, step] of [
  ["prev", -1],
  ["next", 1],
  ["back", -1],
  ["forward", 1],
]) {
  $(id).onclick = () => {
    if (id === "prev" || id === "next")
      choose(
        pool[(pool.indexOf(selection) + step + pool.length) % pool.length],
      );
    else {
      start = (start + step * size() + pool.length) % pool.length;
      strip();
    }
  };
}
$("shuffle").onclick = () =>
  choose(
    pool[
      (pool.indexOf(selection) +
        1 +
        Math.floor(Math.random() * (pool.length - 1))) %
        pool.length
    ],
  );
window.addEventListener("resize", () => {
  if (db) strip();
});
const pad = $("digit");
let last;
function stroke(e) {
  const rect = pad.getBoundingClientRect(),
    x = ((e.clientX - rect.left) / rect.width) * 8,
    y = ((e.clientY - rect.top) / rect.height) * 8;
  const [sx, sy] = last || [x, y],
    steps = Math.ceil(Math.hypot(x - sx, y - sy) * 5) + 1;
  for (let t = 0; t <= steps; t++) {
    for (let i = 0; i < D; i++) {
      const dist = Math.hypot(
        (i % 8) + 0.5 - sx - ((x - sx) * t) / steps,
        Math.floor(i / 8) + 0.5 - sy - ((y - sy) * t) / steps,
      );
      ink[i] = Math.max(ink[i], Math.min(16, Math.round(22 * (1.15 - dist))));
    }
  }
  last = [x, y];
  classify();
}
pad.onpointerdown = (e) => {
  if (drawing) {
    pad.setPointerCapture(e.pointerId);
    last = null;
    stroke(e);
  }
};
pad.onpointermove = (e) => {
  if (drawing && pad.hasPointerCapture(e.pointerId)) stroke(e);
};
pad.onlostpointercapture = () => (last = null);
function route() {
  const tab = ["benchmark", "cuda"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "explorer";
  for (const s of document.querySelectorAll("main section"))
    s.hidden = s.id !== tab;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash === "#" + tab) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
let source = "";
function kernel(v) {
  if (!source) return;
  const start = source.indexOf(
    v === 0 ? "__global__ void direct" : "template <int Padding>",
  );
  const end = source.indexOf(
    v === 0 ? "template <int Padding>" : "struct Buffer",
    start,
  );
  let src = source.slice(start, end).trim();
  if (v) src = "// Launch tiled<" + (v - 1) + "> with a 16 x 16 block\n" + src;
  $("snippet").innerHTML = src
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replace(
      /(__global__|__shared__|__syncthreads|float|int|for|if|void|return|template)/g,
      "<span>$1</span>",
    );
  $("method").textContent = [
    "Each thread compares two 64-pixel rows. Adjacent threads read reference values 64 floats apart.",
    "Each block stages two 16 × 16 tiles in shared memory. Threads reuse the pixels across multiple distance calculations.",
    "An extra float per reference row changes the shared memory stride from 16 to 17. Measure whether fewer bank conflicts justify the extra space.",
  ][v];
  document
    .querySelectorAll("#variants button")
    .forEach((b, i) => b.setAttribute("aria-pressed", i === v));
}
document
  .querySelectorAll("#variants button")
  .forEach((b, i) => (b.onclick = () => kernel(i)));
const pause = () => new Promise((resolve) => setTimeout(resolve, 35));
let results, report;
function reset() {
  results = ["CPU", "WebGPU", "WebGL 2"].map((name, i) => ({
    name,
    detail: ["JavaScript", "WGSL compute", "GLSL fragment"][i],
    status: "Ready",
  }));
  show();
}
function show() {
  const max = Math.max(...results.map((r) => r.median || 0), 0.01);
  $("results").replaceChildren();
  for (const r of results) {
    const row = document.createElement("div");
    row.className = "backend";
    row.innerHTML =
      "<div><strong>" +
      r.name +
      "</strong><small>" +
      r.detail +
      '</small></div><div class="track"><div style="width:' +
      ((r.median || 0) * 100) / max +
      '%"></div></div><span class="time">' +
      (r.median == null ? "—" : r.median.toFixed(2) + " ms") +
      '</span><label class="' +
      (r.status === "Mismatch" || r.status === "Failed"
        ? "bad"
        : r.median != null
          ? "ok"
          : "") +
      '">' +
      r.status +
      "</label>";
    $("results").append(row);
  }
}
reset();
async function run() {
  $("run").disabled = true;
  $("export").disabled = true;
  $("run").querySelector("span").textContent = "Running…";
  reset();
  let reference;
  try {
    for (const [i, r] of results.entries()) {
      let engine;
      try {
        r.status = "Running…";
        show();
        $("status").textContent = "Testing " + r.name + " on the full dataset…";
        await pause();
        engine = await [() => ({ run: () => cpu(queries, db) }), webgpu, webgl][
          i
        ](queries, db);
        if (engine.detail) r.detail = engine.detail;
        const warm = await engine.run();
        if (!i) reference = warm;
        if (!reference) throw Error("Reference unavailable");
        const equal = (out) =>
          out.length === reference.length &&
          out.every((x, j) => x === reference[j]);
        if (!equal(warm)) throw Error("Mismatch");
        r.samples = [];
        for (let n = 0; n < 5; n++) {
          const t = performance.now(),
            out = await engine.run(),
            elapsed = performance.now() - t;
          if (!equal(out)) throw Error("Mismatch");
          r.samples.push(elapsed);
          await pause();
        }
        r.status = i ? "Exact match" : "Reference";
        r.median = [...r.samples].sort((a, b) => a - b)[2];
      } catch (e) {
        r.error = String(e);
        r.status =
          e.message === "Mismatch"
            ? "Mismatch"
            : /unavailable|No WebGPU adapter/.test(e.message)
              ? "Unavailable"
              : "Failed";
      } finally {
        engine?.close?.();
        show();
      }
    }
    report = {
      timestamp: new Date().toISOString(),
      shape: [M, N, D],
      metric: "milliseconds per dispatch including readback",
      results,
    };
    const passed = results.filter((r) => r.status === "Exact match").length;
    $("status").textContent = results.some((r) =>
      ["Mismatch", "Failed"].includes(r.status),
    )
      ? "A backend failed verification or execution. Export the report for details."
      : passed
        ? passed + " of 2 browser GPU paths matched all 517,320 CPU distances."
        : "Browser GPU support is unavailable. The CPU result is shown.";
    $("export").disabled = false;
  } finally {
    $("run").disabled = false;
    $("run").querySelector("span").textContent = "Run again";
  }
}
$("run").onclick = run;
$("quick").onclick = () => {
  if (!$("run").disabled) run();
};
$("export").onclick = () => {
  const a = document.createElement("a");
  a.download = "kernellab-results.json";
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};
async function init() {
  $("run").disabled = true;
  $("explorer").inert = true;
  try {
    const [bytes, code] = await Promise.all(
      ["digits.bin", "kernel.txt"].map((path) => fetch(path)),
    );
    if (!bytes.ok || !code.ok) throw Error("Missing asset");
    read(new Uint8Array(await bytes.arrayBuffer()));
    source = await code.text();
    kernel(0);
    start = Math.floor(selection / size()) * size();
    render();
    $("run").disabled = false;
    $("explorer").inert = false;
  } catch (e) {
    $("error").hidden = false;
    $("error").textContent =
      "Could not load the project data. Reload the page to try again.";
    console.error(e);
  }
}
init();
