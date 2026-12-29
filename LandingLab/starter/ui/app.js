"use strict";
const $ = (id) => document.getElementById(id);
const off = window.LAB_ARCHIVE,
  saved = {},
  timers = {};
const scenarios = {
  nominal: "Nominal conditions",
  speed: "Vertical speed freeze",
  height: "Altitude freeze",
  bias: "Altitude bias",
  reduced: "25% thrust loss",
  engine: "50% thrust loss",
  budget: "Fuel limit · 40",
  fuel: "Fuel limit · 22",
  wind: "Wind and turbulence",
  gravity: "Low gravity",
  kick: "Lateral impulse",
  combined: "Combined faults",
  selected: "Custom conditions",
  custom: "Custom conditions",
};
const notes = {
  random: ["No learning", "Choose an action at random each step. This is the starting point."],
  baseline: [
    "Original reward",
    "Approach the pad, slow down and stay upright. Using the engines costs points.",
  ],
  time: ["Time penalty", "Subtract 0.02 points per frame. Does the pilot finish faster?"],
  hover: [
    "The reward loophole",
    "Add 1 point every slow, upright frame. The pilot can earn more by waiting.",
  ],
  fixed: [
    "Reward progress",
    "Pay for improved stability, then charge 0.02 per frame. Holding still earns no extra points.",
  ],
  pid: [
    "PID controller",
    "A hand-coded feedback controller uses position, accumulated error and velocity.",
  ],
  observer: [
    "Sensor recovery",
    "The original pilot cross-checks vertical speed and height before acting.",
  ],
  robust: [
    "Retrained pilot",
    "PPO trained on changing conditions, with a height and speed cross-check.",
  ],
  raw: ["Retrained pilot", "Uses the retrained policy directly, with no sensor correction."],
};
const paints = {
  baseline: "#4273c1",
  fixed: "#13836c",
  hover: "#dc6a39",
  time: "#8160ba",
  random: "#93a5af",
  robust: "#14806e",
  raw: "#7466ba",
  observer: "#e18837",
  pid: "#798697",
};
const escapeHTML = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (a) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[a],
  );
const opt = (s, label) => `<option value="${escapeHTML(s)}">${escapeHTML(label)}</option>`;
const options = (o) =>
  Object.entries(o)
    .map(([s, l]) => opt(s, l))
    .join("");
const pauseSVG = '<svg viewBox="0 0 24 24"><path d="M8 5v14m8-14v14" stroke-width="4"/></svg>';
const playSVG =
  '<svg viewBox="0 0 24 24"><path fill="currentColor" stroke="none" d="M6 3v18l15-9z"/></svg>';
let v,
  advanced,
  info,
  flights = [],
  config = {},
  frame = 0,
  total = 0,
  moving = false,
  tick,
  request = 0,
  folder,
  tableData;
let rec = null,
  busy = false,
  custom = null,
  graphkey,
  viewSerial = 0;
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(timers.toast);
  timers.toast = setTimeout(() => ($("toast").hidden = true), 5500);
}
async function api(path, body) {
  const r = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!r.ok) {
    let err = await r.json().catch(() => ({}));
    throw Error(err.error || "The local simulator could not complete this request.");
  }
  return r.json();
}
function note(s) {
  $("notice").hidden = !s;
  $("notice").textContent = s;
}
function modal(title, html) {
  $("dtitle").textContent = title;
  $("dbody").innerHTML = html;
  if (!$("dialog").open) $("dialog").showModal();
}
$("close").onclick = () => $("dialog").close();
function help() {
  const h = advanced ? "V2.command" : "V1.command";
  modal(
    off ? "Run the full project" : "Quick start",
    `
 <p><b>1. Reward shaping</b><br>Watch random actions, try Standard PPO, then compare Hover bonus with Progress reward on the same seed. Compare the original score with the bonus-inclusive training score.</p>
 <p><b>2. Fault testing</b><br>Start with a vertical speed freeze. Compare Standard PPO against PPO + observer to isolate the sensor correction.</p>
 <p>Height is relative to the lander's reference position at the pad. Speeds use simulation units per second. Space plays or pauses. Drag the timeline to inspect a step.</p>
 ${off ? "<p><b>Recorded flights</b><br>This page runs offline using saved simulation data. For new seeds, training and tests, open the project folder in Terminal and run <code>bash " + h + "</code>. See README.md for setup.</p>" : "<p>Training saves a new pilot under <code>runs/" + v + "</code>. Tests save CSV data under <code>reports/" + v + "</code>. Bundled examples stay intact. Close the server with Control+C in Terminal.</p>"}`,
  );
}
$("help").onclick = help;
function pilots(first, second) {
  $("pilot").innerHTML = options(info.names);
  $("pilot").value = first in info.names ? first : "baseline";
  setOther(second);
}
function setOther(second) {
  const first = $("pilot").value;
  $("other").innerHTML = options(
    Object.fromEntries(Object.entries(info.names).filter(([k]) => k !== first)),
  );
  const fallback = first === "baseline" ? (advanced ? "observer" : "fixed") : "baseline";
  $("other").value = second && second !== first && second in info.names ? second : fallback;
  $("other").hidden = !$("compare").checked;
}
function description() {
  const name = $("pilot").value;
  const [title, desc] =
    advanced && name === "baseline"
      ? [
          "Original pilot",
          "Standard PPO uses the sensor readings directly, including any errors.",
        ]
      : notes[name] || [
          "Your pilot",
          "Locally trained PPO. Try the same starting seed as the bundled pilot.",
        ];
  $("explainName").textContent = title;
  $("explain").textContent = desc;
  $("modeTag").textContent = name === "random" ? "RANDOM" : name === "pid" ? "PID" : "PPO";
  if (!advanced) return;
  let a = [],
    c = config;
  if (c.sensor !== "none")
    a.push(
      { height: "Height held", speed: "Speed held", bias: "Height offset " + c.bias }[c.sensor] +
        " for " +
        (c.duration / 50).toFixed(2) +
        " s",
    );
  if (c.thrust < 1) a.push(Math.round(c.thrust * 100) + "% thrust");
  if (c.kick) a.push("Δv " + c.kick + " m/s");
  const timing = a.length ? " at " + (c.start / 50).toFixed(2) + " s" : "";
  let extra = [];
  if (c.gravity !== -10) extra.push("g " + c.gravity + " m/s²");
  if (c.wind || c.turbulence) extra.push("Wind " + c.wind + " / torque " + c.turbulence);
  if (c.fuel) extra.push(c.fuel + " fuel units");
  $("condition").textContent =
    [a.join(" · ") + timing, ...extra].filter(Boolean).join(" · ") ||
    "Full thrust, clear sensors, no wind.";
}
async function changeVersion(next) {
  if (rec) return toast("Finish recording before switching versions.");
  if (v === next) return;
  const k = ++viewSerial;
  if (v)
    saved[v] = {
      pilot: $("pilot").value,
      secondary: $("other").value,
      seed: $("seed").value,
      compare: $("compare").checked,
      scenario: $("scenario").value,
    };
  moving = false;
  frame = 0;
  flights = [];
  request++;
  v = next;
  advanced = v === "v2";
  document.body.dataset.view = v;
  if (!off) history.replaceState(null, "", "/" + v);
  document.querySelectorAll("nav button").forEach((b) => {
    b.classList.toggle("active", b.dataset.v === v);
    b.setAttribute("aria-current", b.dataset.v === v ? "page" : "false");
  });
  $("title").textContent = advanced ? "Fault testing" : "Reward shaping";
  $("intro").textContent = advanced
    ? "Change flight conditions and test how each controller responds."
    : "Fly the same lander with different rewards. See what each pilot learns.";
  $("scenarioBar").hidden = $("readings").hidden = !advanced;
  $("status").textContent = off ? "Recorded flights" : "Local simulator";
  $("training").style.display = off ? "none" : "";
  $("test").innerHTML = off ? "Open full project ↗" : "Run tests";
  $("tune").hidden = !!off;
  $("seed").readOnly = !!off;
  $("shuffle").hidden = !!off;
  $("seed").title = off
    ? "The preview uses a recorded seed. Use the full project to change it."
    : "Matching seeds give matching starting conditions.";
  if (!busy) note("");
  try {
    info = off ? off[v].state : await api(v);
    if (k !== viewSerial) return;
    const prev = saved[v] || {};
    $("compare").checked = prev.compare ?? advanced;
    pilots(prev.pilot || (advanced ? "observer" : "baseline"), prev.secondary || "baseline");
    $("seed").value = prev.seed || (advanced ? 30074 : 10002);
    if (advanced) {
      $("scenario").innerHTML =
        Object.keys(info.presets)
          .map((s) => opt(s, scenarios[s] || s))
          .join("") + (custom ? opt("custom", "Custom conditions") : "");
      $("scenario").value = prev.scenario || "speed";
    }
    setupReport(info.summary, "results/" + v);
    curves();
    await reload(false);
  } catch (e) {
    toast(e.message);
  }
}
$("v1").onclick = () => changeVersion("v1");
$("v2").onclick = () => changeVersion("v2");
function setPlay(yes) {
  moving = yes;
  tick = performance.now();
  $("play").innerHTML = moving ? pauseSVG : playSVG;
  $("play").setAttribute("aria-label", moving ? "Pause" : "Play");
  $("launch").lastChild.textContent = moving
    ? "Restart flight"
    : frame === 0
      ? "Start flight"
      : "Replay flight";
}
function play() {
  if (!flights.length) return;
  if (frame >= total) frame = 0;
  setPlay(!moving);
}
function render() {
  if (!flights.length) return;
  const i = Math.min(total, Math.floor(frame));
  drawScene($("scene"), flights, i, info.names, advanced, config);
  $("clock").textContent = (i / 50).toFixed(2) + " / " + (total / 50).toFixed(2) + " s";
  $("seek").value = i;
  if (advanced) showSensors(i);
}
function loop(t) {
  if (moving && flights.length) {
    frame += Math.max(0, Math.min(t - tick, 150)) * 0.05 * Number($("speed").value);
    tick = t;
    if (frame >= total) {
      frame = total;
      setPlay(false);
    }
    render();
    if (!moving && rec) {
      const active = rec;
      setTimeout(() => {
        if (active === rec && rec.state === "recording") rec.stop();
      }, 550);
    }
  }
  requestAnimationFrame(loop);
}
function getSeed() {
  let n = Number($("seed").value);
  if ($("seed").value === "" || !Number.isInteger(n) || n < 0 || n >= 2147483648)
    throw Error("Enter a nonnegative whole number below 2,147,483,648.");
  return n;
}
async function reload(autoplay = true) {
  if (rec) return;
  const id = ++request;
  setPlay(false);
  $("waiting").hidden = false;
  try {
    const ps = [$("pilot").value];
    if ($("compare").checked) ps.push($("other").value);
    config = advanced
      ? $("scenario").value === "custom"
        ? custom
        : info.presets[$("scenario").value]
      : {};
    description();
    const seed = getSeed(),
      which = advanced ? $("scenario").value : "nominal";
    const next = off
      ? ps.map((p) => off[v].traces[which][p])
      : (await api("flight", { version: v, pilots: ps, seed, case: config })).flights;
    if (id !== request) return;
    flights = next;
    total = Math.max(...flights.map((f) => f.frames.length)) - 1;
    frame = 0;
    $("seek").max = total;
    graphkey = null;
    document.querySelector(".view").classList.toggle("dual", next.length > 1);
    if (advanced && Array.from($("filter").options).some((o) => o.value === which)) {
      $("filter").value = which;
      drawTable();
    }
    setPlay(autoplay);
    render();
  } catch (e) {
    toast(e.message);
  } finally {
    if (id === request) $("waiting").hidden = true;
  }
}

$("pilot").onchange = () => {
  setOther($("other").value);
  reload();
};
$("seed").onchange = () => reload(false);
$("other").onchange = () => reload();
$("scenario").onchange = () => reload();
$("compare").onchange = () => {
  setOther($("other").value);
  reload();
};
$("shuffle").onclick = () => {
  $("seed").value = Math.floor(Math.random() * 999999);
  reload();
};
$("launch").onclick = () => {
  if (flights.length && flights[0].result.seed === Number($("seed").value)) {
    frame = 0;
    setPlay(true);
  } else reload();
};
$("reset").onclick = () => {
  frame = 0;
  setPlay(false);
  render();
};
$("seek").oninput = () => {
  frame = Number($("seek").value);
  setPlay(false);
  render();
};
$("play").onclick = play;
$("scene").onclick = () => {
  if (!rec) play();
};
window.onkeydown = (e) => {
  if (e.code === "Space" && e.target === document.body && !$("dialog").open && !rec) {
    e.preventDefault();
    play();
  }
};
new ResizeObserver(render).observe($("scene"));
function graphLine(values, min, max, w, h) {
  if (values.length === 1) values = [values[0], values[0]];
  const span = Math.max(0.0001, max - min);
  return values
    .map((value, i) =>
      [
        ((i / (values.length - 1)) * w).toFixed(2),
        (h - ((value - min) / span) * h).toFixed(2),
      ].join(","),
    )
    .join(" ");
}
function showSensors(i) {
  const F = flights[0],
    fr = F.frames,
    f = fr[Math.min(i, fr.length - 1)];
  const height = ["height", "bias"].includes(config.sensor),
    idx = height ? 1 : 3;
  const status = f[11] ? "Fault active" : "Clear";
  const nm = height ? "Height" : "V speed",
    unit = height ? "m" : "m/s";
  $("health").textContent =
    status + " / " + ["Direct", "Height difference", "Speed integration"][f[16]];
  const a = [
    [nm + " · true", f[idx].toFixed(2) + " " + unit],
    ["Sensor reading", f[height ? 12 : 13].toFixed(2) + " " + unit],
    ["Pilot input", f[height ? 14 : 15].toFixed(2) + " " + unit],
    ["Engine command", ["Coast", "Left", "Main", "Right"][f[17]]],
    ["Fuel used", f[10].toFixed(2)],
    ["Pad offset", Math.abs(f[0]).toFixed(2) + " m"],
  ];
  $("telemetry").innerHTML = a
    .map(([l, y]) => `<span>${l}<b class="value">${y}</b></span>`)
    .join("");
  if (graphkey !== F) {
    graphkey = F;
    const lines = [idx, height ? 12 : 13, height ? 14 : 15].map((k) => fr.map((t) => t[k]));
    const min = Math.min(...lines.flat()),
      max = Math.max(...lines.flat());
    const colors = ["#253951", "#e4612f", "#158b75"];
    $("graph").innerHTML =
      `<svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-label="Flight telemetry graph">
   <rect x="0" y="3" width="1000" height="92" fill="#f4f6f7"/>
   ${config.sensor !== "none" ? `<rect x="${(1000 * config.start) / (fr.length - 1)}" y="3" width="${(1000 * config.duration) / (fr.length - 1)}" height="92" fill="#ffe6d4"/>` : ""}
   ${lines.map((L, j) => `<polyline transform="translate(0,6)" points="${graphLine(L, min, max, 1000, 85)}" stroke="${colors[j]}" fill="none" stroke-width="${j === 0 ? 3 : 2}" stroke-dasharray="${["none", "9 3", "3 4"][j]}"/>`).join("")}
   <path id="cursor" d="M0 0V99" stroke="#142b43" stroke-width="2"/></svg>
   <p class="note">First pilot · ${info.names[F.result.controller].replaceAll("<", "&lt;")} · ${nm} (${unit}) over ${F.result.seconds.toFixed(2)} s &nbsp; <b style="color:#253951">— True</b> &nbsp; <b style="color:#b54214">– – Sensor</b> &nbsp; <b style="color:#137062">··· Input</b></p>`;
  }
  $("cursor").setAttribute(
    "transform",
    "translate(" + Math.min(1000, (i * 1000) / (fr.length - 1)) + ",0)",
  );
}
function setupReport(rows, path) {
  folder = path;
  tableData = rows;
  const keys = [...new Set(rows.map((row) => row.scenario))];
  $("filter").hidden = keys.length < 2;
  $("filter").innerHTML = keys.map((k) => opt(k, scenarios[k] || k)).join("");
  if (keys.includes($("scenario").value)) $("filter").value = $("scenario").value;
  $("resultTitle").textContent = path.startsWith("results")
    ? "Benchmark results"
    : "Your test results";
  $("testDesc").textContent =
    rows[0].count +
    " matched starts per pilot" +
    (keys.length > 1 ? " per scenario" : "") +
    " · " +
    rows.reduce((s, r) => s + r.count, 0).toLocaleString() +
    " flights" +
    (keys.length > 1 ? " · " + keys.length + " scenarios" : "");
  drawTable();
}
function drawTable() {
  const headings = advanced
    ? ["Pilot", "On pad", "Score", "Fuel used", "Contact speed", "End offset", "Flight time"]
    : ["Pilot", "On pad", "Original score", "With shaping", "Timeouts", "Flight time"];
  $("head").innerHTML = "<tr>" + headings.map((s) => "<th>" + s + "</th>").join("") + "</tr>";
  $("body").innerHTML = tableData
    .filter((r) => r.scenario === $("filter").value)
    .map((r) => {
      const p = r.controller,
        color = paints[p] || "#6a7881";
      const cells = [
        `<span class="dot" style="background:${color}"></span>${escapeHTML(info.names[p] || p)}`,
        `<span class="bar"><i style="width:${r.pad_rate}%"></i></span><span class="ratio">${r.landings} / ${r.count}</span>`,
        r.score.toFixed(1),
      ];
      if (advanced)
        cells.push(
          r.fuel.toFixed(2),
          r.contact_speed == null ? "—" : r.contact_speed.toFixed(2) + " m/s",
          r.offset.toFixed(2) + " m",
        );
      else cells.push(r.training_score.toFixed(1), r.timeouts);
      cells.push(r.seconds.toFixed(2) + " s");
      return "<tr>" + cells.map((s) => "<td>" + s + "</td>").join("") + "</tr>";
    })
    .join("");
  $("note").textContent =
    "On pad means the lander came to rest with its center inside the pad. " +
    (advanced
      ? "Score uses the original reward. Contact speed is measured just before first contact, including crashes. Flights without contact are excluded from that mean."
      : "Original score excludes bonuses. “With shaping” reapplies each training rule to the same flights.");
}
$("filter").onchange = drawTable;
function curves() {
  $("curves").innerHTML = Object.entries(info.curves)
    .map(([k, data]) => {
      const a = data.map((r) => r[1]),
        min = Math.min(...a),
        max = Math.max(...a);
      return `<div class="curve"><b>${escapeHTML(info.names[k] || k)}</b>
  <svg viewBox="0 0 200 74"><polyline points="${graphLine(a, min, max, 196, 60)}" transform="translate(2,8)" fill="none" stroke="${paints[k] || "#477c8c"}" stroke-width="2.3"/></svg>
  <small>${a[0].toFixed(1)} → ${a.at(-1).toFixed(1)} · ${data.at(-1)[0].toLocaleString()} steps</small></div>`;
    })
    .join("");
}
function save(name, blob) {
  const u = typeof blob === "string" ? blob : URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = u;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  if (typeof blob !== "string") setTimeout(() => URL.revokeObjectURL(u), 60000);
}
$("download").onclick = () => {
  if (off) save(v + "-flights.csv", new Blob([off[v].csv], { type: "text/csv" }));
  else save(v + "-flights.csv", "/" + folder + "/flights.csv");
};
$("trace").onclick = () => {
  if (!flights.length) return;
  const rows = [["seed", "pilot", "step", "seconds", ...flights[0].fields]];
  flights.forEach((F) =>
    F.frames.forEach((f, i) => rows.push([F.result.seed, F.result.controller, i, i / 50, ...f])),
  );
  save(
    "flight-" + flights[0].result.seed + ".csv",
    new Blob([rows.map((row) => row.join(",")).join("\n")], { type: "text/csv" }),
  );
};

const fields = {
  gravity: ["Gravity (m/s²)", -11.99, -0.1, 0.01],
  wind: ["Wind strength", 0, 20, 0.1],
  turbulence: ["Turbulence", 0, 2, 0.01],
  fuel: ["Fuel (0 = unlimited)", 0, 250, 0.01],
  thrust: ["Main thrust fraction", 0.5, 1, 0.01],
  kick: ["Horizontal kick (m/s)", -5, 5, 0.1],
  bias: ["Altitude bias (scaled)", -0.5, 0.5, 0.01],
  start: ["Start frame", 1, 999, 1],
  duration: ["Sensor duration", 1, 1000, 1],
};
function numeric(id, label, value, min, max, step = 1) {
  return `<div><label for="${id}">${label}</label><input type="number" class="input" id="${id}" value="${value}" min="${min}" max="${max}" step="${step}" required></div>`;
}
$("tune").onclick = () => {
  modal(
    "Adjust conditions",
    `<p>At 50 frames per second, frame 70 is 1.4 seconds into the flight. The sensor fault ends after its duration. Thrust loss persists. The kick occurs once.</p>
 <form id="edit"><label for="channel">Sensor fault</label><select class="input" id="channel">
 ${options({ none: "None", speed: "Freeze vertical speed", height: "Freeze height", bias: "Bias height" })}</select>
 <div class="pair">${Object.entries(fields)
   .map(([k, [name, min, max, step]]) => numeric("cfg-" + k, name, config[k], min, max, step))
   .join("")}</div>
 <button class="button primary">Apply and fly</button></form>`,
  );
  $("channel").value = config.sensor;
  $("edit").onsubmit = (e) => {
    e.preventDefault();
    custom = { sensor: $("channel").value };
    Object.keys(fields).forEach((k) => (custom[k] = Number($("cfg-" + k).value)));
    if (!$("scenario").querySelector("[value=custom]"))
      $("scenario").add(new Option("Custom conditions", "custom"));
    $("scenario").value = "custom";
    $("dialog").close();
    reload();
  };
};
function showJob(type) {
  if (off) return help();
  if (busy) return toast("Wait for your current job to finish.");
  const tests = type === "test";
  const groups = Object.fromEntries(
    (advanced ? ["robust"] : ["baseline", "time", "hover", "fixed"]).map((k) => [
      k,
      info.names[k],
    ]),
  );
  modal(
    tests ? "Run matched tests" : "Train a pilot",
    `<form id="jobform">
 ${
   tests
     ? `<p>All bundled pilots use the same starting seeds. Each flight is scored with the original reward. Any selected local pilots are included too.</p>
 ${advanced ? '<label for="which">Scenarios</label><select class="input" id="which"><option value="current">Current conditions</option><option value="all">All presets</option></select>' : ""}
 ${numeric("count", "Flights per pilot and scenario", advanced ? 25 : 10, 1, 500)}`
     : `<p>Train on the CPU. Saving a new pilot leaves the bundled pilots untouched. Small runs verify setup and may still crash.</p>
 <label for="model">Training rule</label><select id="model" class="input">${options(groups)}</select>
 <label for="steps">Training budget</label><select id="steps" class="input">${options({ 20480: "Quick check · 20,480 steps", 204800: "Short run · 204,800 steps", 512000: "V1 reference · 512,000 steps", 614400: "V2 reference · 614,400 steps", 1024000: "Long run · 1,024,000 steps" })}</select>
 ${advanced ? "<p>V2 starts from Standard PPO and retrains with randomized faults. It uses the observer during training and replay.</p>" : ""}`
 }
 ${numeric("jobseed", tests ? "First test seed" : "Training seed", tests ? 50000 : 42, 0, 2147400000)}
 <p id="estimate"></p>
 <button class="button primary">${tests ? "Run tests" : "Start training"}</button></form>`,
  );
  const ps = [
    ...new Set([
      ...info.builtin,
      $("pilot").value,
      ...($("compare").checked ? [$("other").value] : []),
    ]),
  ];
  if (tests) {
    const refresh = () => {
      $("estimate").textContent =
        (
          Number($("count").value) *
          ps.length *
          ($("which")?.value === "all" ? Object.keys(info.presets).length : 1)
        ).toLocaleString() +
        " total flights. Results are saved in reports/" +
        v +
        "/.";
    };
    $("jobform").oninput = refresh;
    refresh();
  } else {
    if ($("pilot").value in groups) $("model").value = $("pilot").value;
    $("steps").value = advanced ? "614400" : "20480";
  }
  $("jobform").onsubmit = async (e) => {
    e.preventDefault();
    const b = { version: v, job: type, seed: Number($("jobseed").value) };
    if (tests)
      Object.assign(b, {
        pilots: ps,
        trials: Number($("count").value),
        case: config,
        all: $("which")?.value === "all",
      });
    else Object.assign(b, { mode: $("model").value, steps: Number($("steps").value) });
    $("dialog").close();
    try {
      busy = true;
      note("Starting " + (tests ? "evaluations…" : "training…"));
      await api("job", b);
      poll();
    } catch (e) {
      busy = false;
      note(e.message);
    }
  };
}
async function poll() {
  try {
    let j = await api("job");
    if (j.status === "working") {
      busy = true;
      note(
        j.version.toUpperCase() +
          " · " +
          (j.job === "train" ? "Training" : "Testing") +
          " · " +
          j.percent +
          "%" +
          (j.count
            ? "  (" + j.count.toLocaleString() + " / " + j.total.toLocaleString() + ")"
            : "") +
          " · Keep the Terminal window open.",
      );
      setTimeout(poll, 800);
      return;
    }
    busy = false;
    if (j.status === "error") note(j.message);
    if (j.status !== "done") return;
    if (j.version !== v) {
      note(
        j.version.toUpperCase() +
          " finished. Saved in " +
          (j.result.folder || "runs/" + j.version) +
          "/",
      );
      return;
    }
    if (j.result.summary) {
      setupReport(j.result.summary, j.result.folder);
      note("Tests complete. See the table below. Files saved to " + folder + "/");
    } else {
      info = await api(v);
      curves();
      pilots($("pilot").value, $("other").value);
      note("Training complete. Select your new local pilot in Flight setup. " + j.result.message);
    }
  } catch (e) {
    busy = false;
    note("Local server disconnected. Check the Terminal window.");
  }
}
$("test").onclick = () => showJob("test");
$("training").onclick = () => showJob("train");
function lockRecording(lock) {
  document
    .querySelectorAll("button:not(#record),select,input")
    .forEach((b) => (b.disabled = lock));
  $("record").innerHTML = lock ? "<span></span>Stop" : "<span></span>Record";
}
$("record").onclick = () => {
  if (rec) {
    if (rec.state === "recording") rec.stop();
    return;
  }
  if (!window.MediaRecorder || !$("scene").captureStream)
    return toast("Use a recording-capable browser or press Shift + Command + 5 on Mac.");
  const chunks = [];
  const format = [
    "video/mp4;codecs=avc1.42E01E",
    "video/mp4",
    "video/webm;codecs=vp9",
    "video/webm",
  ].find((t) => MediaRecorder.isTypeSupported(t));
  const suffix = format?.includes("mp4") ? "mp4" : "webm";
  let stream;
  try {
    frame = 0;
    render();
    stream = $("scene").captureStream(30);
    rec = new MediaRecorder(stream, {
      ...(format ? { mimeType: format } : {}),
      videoBitsPerSecond: 5500000,
    });
    rec.ondataavailable = (e) => {
      if (e.data.size) chunks.push(e.data);
    };
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      if (chunks.length)
        save(
          "landing-" +
            v +
            "-" +
            flights.map((f) => f.result.controller.split("/").at(-1)).join("-") +
            "-" +
            flights[0].result.seed +
            "." +
            suffix,
          new Blob(chunks, { type: rec.mimeType }),
        );
      rec = null;
      lockRecording(false);
      setPlay(false);
    };
    rec.start();
    lockRecording(true);
    setPlay(true);
  } catch (e) {
    stream?.getTracks().forEach((t) => t.stop());
    rec = null;
    lockRecording(false);
    toast("Use Shift + Command + 5 on Mac to record this flight.");
  }
};
requestAnimationFrame(loop);
changeVersion((off ? location.hash === "#v2" : location.pathname === "/v2") ? "v2" : "v1").then(
  () => {
    if (!off)
      api("job")
        .then((j) => {
          if (j.status === "working") poll();
        })
        .catch(() => {});
  },
);
