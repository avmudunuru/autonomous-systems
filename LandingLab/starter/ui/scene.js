// The replay uses sampled Box2D positions. All artwork is drawn locally.
const TAU = Math.PI * 2;
const mono = "ui-monospace, Menlo, Consolas, monospace";
const sans = '-apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif';
const mint = "#77efce",
  orange = "#ff986c";
function polygon(c, p, fill, stroke, width = 1) {
  c.beginPath();
  p.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.closePath();
  if (fill) {
    c.fillStyle = fill;
    c.fill();
  }
  if (stroke) {
    c.strokeStyle = stroke;
    c.lineWidth = width;
    c.stroke();
  }
}
function line(c, points, color, width = 1) {
  c.beginPath();
  points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.strokeStyle = color;
  c.lineWidth = width;
  c.stroke();
}
function disc(c, x, y, r, fill) {
  c.beginPath();
  c.arc(x, y, r, 0, TAU);
  c.fillStyle = fill;
  c.fill();
}
function txt(c, s, x, y, size, col = "#fff", align = "left", font = mono, bold = 500) {
  c.font = bold + " " + size + "px " + font;
  c.textAlign = align;
  c.fillStyle = col;
  c.fillText(s, x, y);
}
function drawShip(c, x, y, k, f, i) {
  c.save();
  c.translate(x, y);
  c.rotate((-f[4] * Math.PI) / 180);
  c.scale(k, k);
  const burn = f[7];
  if (burn) {
    c.save();
    if (burn !== 2) {
      c.translate(burn === 1 ? -14 : 14, -5);
      c.rotate(burn === 1 ? Math.PI / 2 : -Math.PI / 2);
      c.scale(0.48, 0.46);
    }
    const L = 30 + 9 * Math.sin(i * 5.1);
    const g = c.createRadialGradient(0, 15, 1, 0, 15, L * 0.95);
    g.addColorStop(0, "#ff884899");
    g.addColorStop(1, "#ff693100");
    disc(c, 0, 15, L * 0.95, g);
    polygon(
      c,
      [
        [-6, 9],
        [6, 9],
        [2, 24],
        [0, L + 9],
        [-3, 25],
      ],
      "#ff762c",
    );
    polygon(
      c,
      [
        [-4, 9],
        [4, 9],
        [0, L],
      ],
      "#ffe77b",
    );
    polygon(
      c,
      [
        [-2, 9],
        [2, 9],
        [0, 22],
      ],
      "#fffbef",
    );
    c.restore();
  }
  for (let d of [-1, 1]) {
    c.save();
    c.scale(d, 1);
    line(
      c,
      [
        [10, 0],
        [23, 17],
        [23, 19],
      ],
      "#182536",
      5,
    );
    line(
      c,
      [
        [11, 0],
        [23, 17],
        [23, 19],
      ],
      "#c5d2db",
      2.9,
    );
    line(
      c,
      [
        [10, 10],
        [22, 15],
      ],
      "#95adbf",
      2,
    );
    line(
      c,
      [
        [18, 19],
        [29, 19],
      ],
      "#172537",
      5,
    );
    line(
      c,
      [
        [18, 18],
        [29, 18],
      ],
      f[d === -1 ? 5 : 6] ? mint : "#f4ba6a",
      2.5,
    );
    polygon(
      c,
      [
        [10, -7],
        [16, -5],
        [17, 6],
        [10, 8],
      ],
      "#ee7549",
      "#0c1c30",
      1.5,
    );
    c.restore();
  }
  polygon(
    c,
    [
      [-6, 4],
      [6, 4],
      [9, 12],
      [-9, 12],
    ],
    "#46566c",
    "#a2b6c3",
    1.5,
  );
  polygon(
    c,
    [
      [-15, 6],
      [-13, -7],
      [-7, -17],
      [7, -17],
      [13, -7],
      [15, 6],
      [9, 9],
      [-9, 9],
    ],
    "#e4ecee",
    "#0f1f32",
    1.6,
  );
  polygon(
    c,
    [
      [6, -16],
      [13, -6],
      [14, 5],
      [8, 8],
      [6, 2],
    ],
    "#95a8bb",
  );
  polygon(
    c,
    [
      [-12, -7],
      [-7, -15],
      [7, -15],
      [11, -7],
    ],
    "#ff8152",
  );
  polygon(
    c,
    [
      [-9, -5],
      [-6, -11],
      [6, -11],
      [9, -5],
    ],
    "#1a344b",
    "#f2fcff",
    1,
  );
  line(
    c,
    [
      [0, -10],
      [0, -5],
    ],
    "#92cee3",
  );
  line(
    c,
    [
      [-13, 3],
      [13, 3],
    ],
    "#718398",
    1,
  );
  line(
    c,
    [
      [-5, -17],
      [-5, -23],
    ],
    "#dde5ea",
    1.5,
  );
  disc(c, -5, -23, 1.9, "#ffb797");
  c.restore();
}
function mountain(c, w, h, base, amp, fill, rng) {
  let a = [],
    y = 0;
  for (let i = 0; i <= 90; i++) {
    y = 0.77 * y + (rng() - 0.5) * 0.45;
    a.push([
      (i * w) / 90,
      base - amp * (0.2 + 0.28 * Math.sin(i * 0.18 + 0.4) + 0.16 * Math.sin(i * 0.41) + y),
    ]);
  }
  polygon(c, [[0, h], ...a, [w, h]], fill);
}
function terrain(c, w, h, p, seed) {
  const { s, mid, origin, xpos, ypos, ground } = p;
  let n = seed + 73;
  function rng() {
    n = (Math.imul(1664525, n) + 1013904223) >>> 0;
    return n / 4294967296;
  }
  const sky = c.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#091426");
  sky.addColorStop(0.43, "#142d48");
  sky.addColorStop(0.69, "#31506b");
  sky.addColorStop(0.85, "#c88f76");
  sky.addColorStop(1, "#18283d");
  c.fillStyle = sky;
  c.fillRect(0, 0, w, h);
  for (let i = 0; i < Math.round((w * h) / 1850); i++) {
    const x = rng() * w,
      y = rng() * h * 0.78,
      r = rng();
    disc(c, x, y, r * 0.92 + 0.15, "rgba(230,247,255," + (0.16 + 0.7 * rng()) + ")");
    if (r > 0.986)
      line(
        c,
        [
          [x - 2, y],
          [x + 2, y],
        ],
        "#fdffffab",
        0.75,
      );
  }
  const px = w * 0.795,
    py = h * 0.306,
    R = Math.min(w * 0.058, h * 0.1);
  const glow = c.createRadialGradient(px, py, R * 0.5, px, py, R * 2);
  glow.addColorStop(0, "#88b7d431");
  glow.addColorStop(1, "#729cbe00");
  disc(c, px, py, R * 2, glow);
  const moon = c.createLinearGradient(px - R, py - R, px + R, py + R);
  moon.addColorStop(0, "#d4e6f1");
  moon.addColorStop(0.6, "#658ba8");
  moon.addColorStop(1, "#203c58");
  disc(c, px, py, R, moon);
  c.save();
  c.beginPath();
  c.arc(px, py, R, 0, TAU);
  c.clip();
  for (let i = 0; i < 34; i++)
    disc(
      c,
      px + (rng() - 0.5) * R * 2,
      py + (rng() - 0.5) * R * 2,
      (rng() * 0.15 + 0.03) * R,
      "#1c3f5f1f",
    );
  disc(c, px + R * 0.46, py + R * 0.36, R * 1.08, "#172f49d0");
  c.restore();
  for (let i = -10; i <= 10; i += 2)
    line(
      c,
      [
        [xpos(i), 64],
        [xpos(i), origin + 10],
      ],
      "#bddaf00d",
    );
  for (let j = 0; j < 20 && ypos(j) > 60; j += 2) {
    let yy = ypos(j);
    line(
      c,
      [
        [41, yy],
        [w - 16, yy],
      ],
      "#d4eaff12",
    );
    line(
      c,
      [
        [25, yy],
        [33, yy],
      ],
      "#b6ccdf66",
    );
    txt(c, j, 20, yy + 4, 11, "#b1c9db", "right");
  }
  mountain(c, w, h, origin - 1.3 * s, 2.25 * s, "#41556c", rng);
  mountain(c, w, h, origin - 0.7 * s, 1.86 * s, "#2e425b", rng);
  mountain(c, w, h, origin + 0.05 * s, 1.65 * s, "#20334b", rng);
  let poly = ground.map(([x, y]) => [xpos(x), ypos(y)]);
  let first = poly[0],
    last = poly.at(-1);
  let path = [[0, first[1] + 18], ...poly, [w, last[1] + 4]];
  polygon(c, [...path, [w, h], [0, h]], "#162538");
  line(c, path, "#8394a6", 1.35);
  for (let i = 1; i < path.length; i++) {
    const [a, b] = path[i - 1],
      [x, y] = path[i];
    polygon(
      c,
      [
        [a, b + 1],
        [x, y + 1],
        [(x + a) * 0.5, (b + y) / 2 + rng() * 54],
      ],
      "#26394e",
    );
    line(
      c,
      [
        [a, b + 4],
        [x, y + 4],
      ],
      "#60778d56",
      0.8,
    );
  }
  let pad = ypos(-0.63333);
  const span = s * 2;
  line(
    c,
    [
      [mid - span, pad - 1],
      [mid + span, pad - 1],
    ],
    mint,
    3.4,
  );
  for (let d of [-1, 1]) {
    let x = mid + d * span;
    line(
      c,
      [
        [x, pad],
        [x, pad - 13],
      ],
      "#bce4d5",
      1.25,
    );
    disc(c, x, pad - 13, 6, "#88ffce25");
    disc(c, x, pad - 13, 2.6, mint);
  }
  for (let j = 0; j < 10; j++)
    line(
      c,
      [
        [mid - span + (j * span) / 5 + 2, pad + 6],
        [mid - span + (j * span) / 5 + 6, pad + 2],
      ],
      "#70ccb886",
      2,
    );
  c.setLineDash([4, 6]);
  line(
    c,
    [
      [mid, pad - 8],
      [mid, h * 0.25],
    ],
    "#83efd434",
    1,
  );
  c.setLineDash([]);
}
const backgrounds = new WeakMap();
function paintFlight(c, F, w, h, frame, name, advanced, config, dual) {
  // Fit the full flight, including vertical excursions and lateral drift.
  const right = w - 22;
  let cache = backgrounds.get(F);
  if (!cache || cache.width !== w || cache.height !== h) {
    const pad = h - 100;
    const maxAlt = Math.max(10.9, ...F.frames.map((f) => f[1]));
    const maxX = Math.max(10.2, ...F.frames.map((f) => Math.abs(f[0])));
    const s = Math.min((pad - 65) / (maxAlt + 0.635), (w - 26) / (2 * maxX));
    const mid = w * 0.5,
      origin = pad - 0.63333 * s;
    const xpos = (x) => mid + x * s,
      ypos = (y) => origin - y * s;
    const bg = document.createElement("canvas");
    bg.width = Math.round(w * 2);
    bg.height = Math.round(h * 2);
    let ctx = bg.getContext("2d");
    ctx.scale(2, 2);
    terrain(ctx, w, h, { s, mid, origin, xpos, ypos, ground: F.ground }, F.result.seed);
    cache = { bg, s, xpos, ypos, width: w, height: h };
    backgrounds.set(F, cache);
  }
  const { bg, s, xpos, ypos } = cache;
  c.drawImage(bg, 0, 0, w, h);
  const n = Math.min(F.frames.length - 1, frame),
    f = F.frames[n],
    finish = n === F.frames.length - 1;
  const x = xpos(f[0]),
    y = ypos(f[1]);
  c.setLineDash([2, 5]);
  c.lineCap = "round";
  line(
    c,
    F.frames
      .slice(0, n + 1)
      .filter((_, i) => i % 2 === 0)
      .map((pt) => [xpos(pt[0]), ypos(pt[1])]),
    "#b6ebffb0",
    1.9,
  );
  c.setLineDash([]);
  const scale = Math.max(0.67, Math.min(1.45, s / 29));
  drawShip(c, x, y, scale, f, n);
  const isFail =
    advanced &&
    (f[11] ||
      (config.fuel && f[10] > 0.0 && config.fuel - f[10] < 0.03) ||
      (n >= config.start && config.thrust < 1));
  const cls = finish ? (F.result.on_pad ? mint : orange) : isFail ? orange : mint;
  const event = f[11]
    ? "SENSOR FAULT"
    : config.fuel && config.fuel - f[10] < 0.03
      ? "LOW FUEL"
      : "THRUST LOSS";
  let status = finish ? F.result.outcome.toUpperCase() : isFail ? event : "IN FLIGHT";
  if (n === 0) status = "READY";
  disc(c, 23, 26, 4, cls);
  txt(c, status, 36, 31, 14, cls, "left", mono, 600);
  txt(c, "T+ " + (n / 50).toFixed(2) + " s", right, 31, 14, "#c6d7e7", "right");
  txt(c, name, 20, 55, dual && name.length > 28 ? 14 : dual ? 16 : 18, "#fff", "left", sans, 620);
  if (!dual && w > 610) {
    const label = ["COAST", "LEFT JET", "MAIN ENGINE", "RIGHT JET"][f[7]];
    txt(c, label, right, 55, 13, f[7] ? orange : "#a6bed4", "right");
  }
  if (advanced && w > 440) {
    let maximum = config.fuel || 0,
      amt = maximum ? Math.max(0, maximum - f[10]) : f[10];
    let label = maximum ? "FUEL LEFT" : "FUEL USED";
    txt(c, label + " " + amt.toFixed(1), right, h - 106, 13, "#ffffff", "right");
    if (maximum) {
      line(
        c,
        [
          [w - 136, h - 97],
          [right, h - 97],
        ],
        "#3b4c61",
        4,
      );
      line(
        c,
        [
          [w - 136, h - 97],
          [w - 136 + (114 * amt) / maximum, h - 97],
        ],
        amt / maximum < 0.25 ? orange : mint,
        4,
      );
    }
  }
  if (!advanced && w > 400) {
    txt(
      c,
      (dual ? "SHAPED  " : "TRAINING SCORE   ") + f[9].toFixed(1),
      right,
      h - 108,
      dual ? 13 : 14,
      "#e0ebf0",
      "right",
    );
  }
  c.fillStyle = "#102033";
  c.fillRect(0, h - 74, w, 74);
  line(
    c,
    [
      [0, h - 74],
      [w, h - 74],
    ],
    "#ffffff24",
  );
  const vals =
    dual || w < 640
      ? [
          ["HEIGHT", f[1], "m"],
          ["V SPEED", f[3], "m/s"],
          ["SCORE", f[8], ""],
        ]
      : [
          ["HEIGHT", f[1], "m"],
          ["V SPEED", f[3], "m/s"],
          ["H SPEED", f[2], "m/s"],
          ["TILT", f[4], "°"],
          ["SCORE", f[8], ""],
        ];
  vals.forEach(([key, val, unit], j) => {
    const a = (w / vals.length) * j + 19;
    if (j)
      line(
        c,
        [
          [a - 18, h - 57],
          [a - 18, h - 16],
        ],
        "#304052",
      );
    txt(c, key, a, h - 48, 13, "#aec2d6");
    const str = val.toFixed(key === "SCORE" || key === "TILT" ? 1 : 2);
    txt(c, str, a, h - 18, dual ? 20 : 23, key === "SCORE" ? mint : "#fff", "left", mono, 550);
    const offset = c.measureText(str).width + 5;
    txt(c, unit, a + offset, h - 19, 13, "#b5c8d9");
  });
}
function drawScene(canvas, flights, frame, labels, advanced, config) {
  const box = canvas.getBoundingClientRect(),
    r = box.width / box.height;
  if (!isFinite(r) || r === 0 || !flights.length) return;
  const small = box.width < 550,
    dual = flights.length === 2,
    stack = small && dual;
  const W = small ? 600 : Math.max(dual ? 900 : 735, Math.min(1120, box.width * 1.22));
  const H = W / r,
    split = dual && !stack ? W / 2 : W,
    sh = stack ? H / 2 : H;
  const px = Math.min(2, 1800 / W);
  if (canvas.width !== Math.round(W * px) || canvas.height !== Math.round(H * px)) {
    canvas.width = Math.round(W * px);
    canvas.height = Math.round(H * px);
  }
  const c = canvas.getContext("2d");
  c.setTransform(px, 0, 0, px, 0, 0);
  flights.forEach((F, j) => {
    c.save();
    c.translate(stack ? 0 : j * split, stack ? j * sh : 0);
    c.beginPath();
    c.rect(0, 0, split, sh);
    c.clip();
    paintFlight(c, F, split, sh, frame, labels[F.result.controller], advanced, config, dual);
    c.restore();
  });
  if (dual)
    line(
      c,
      stack
        ? [
            [0, sh],
            [W, sh],
          ]
        : [
            [split, 0],
            [split, H],
          ],
      "#8c9eac88",
      2,
    );
}
