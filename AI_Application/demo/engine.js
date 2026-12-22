// Detection engine for the demo page: CFAR and the trained U-Net, plain JavaScript, no libraries.
// Maps are 11 range rows x 61 Doppler columns, in dB above the map's median (row-major Float32Array).
const NR = 11, ND = 61;
const CFAR_GUARD = [1, 3], CFAR_TRAIN = [5, 30];     // (range, Doppler) half-widths, same as real/evaluate_real.py

// ---------- CFAR ----------
// For every pixel: power / average power of the pixels around it (not counting a guard box around the pixel).
function cfarCell(power, r, d) {
  let sum = 0, n = 0;
  for (let rr = Math.max(0, r - CFAR_TRAIN[0]); rr <= Math.min(NR - 1, r + CFAR_TRAIN[0]); rr++) {
    const inGuardRows = Math.abs(rr - r) <= CFAR_GUARD[0];
    for (let k = -CFAR_TRAIN[1]; k <= CFAR_TRAIN[1]; k++) {
      if (inGuardRows && Math.abs(k) <= CFAR_GUARD[1]) continue;
      sum += power[rr * ND + ((d + k) % ND + ND) % ND]; n++;
    }
  }
  return { mean: sum / n, n };
}
function toPower(map) { const p = new Float64Array(NR * ND); for (let i = 0; i < p.length; i++) p[i] = Math.pow(10, map[i] / 10); return p; }
function cfarScores(map) {
  const p = toPower(map), s = new Float32Array(NR * ND);
  for (let r = 0; r < NR; r++) for (let d = 0; d < ND; d++) s[r * ND + d] = p[r * ND + d] / cfarCell(p, r, d).mean;
  return s;
}

// ---------- U-Net ----------
// weights: {d1:[[W,b],[W,b]], d2, d3, u2, u1, head:[W,b]}; W is flat [out][in][3][3] (head: [out][in]); BatchNorm already folded in.
function conv3(x, C, H, W, w, b, O) {
  const y = new Float32Array(O * H * W);
  for (let o = 0; o < O; o++) {
    const base = o * H * W;
    y.fill(b[o], base, base + H * W);
    for (let c = 0; c < C; c++) {
      const wk = (o * C + c) * 9, xc = c * H * W;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
        const wv = w[wk + i * 3 + j]; if (wv === 0) continue;
        const di = i - 1, dj = j - 1;
        for (let h = Math.max(0, -di); h < Math.min(H, H - di); h++) {
          const ro = base + h * W, rx = xc + (h + di) * W + dj;
          for (let v = Math.max(0, -dj); v < Math.min(W, W - dj); v++) y[ro + v] += wv * x[rx + v];
        }
      }
    }
  }
  for (let i = 0; i < y.length; i++) if (y[i] < 0) y[i] = 0;
  return y;
}
function block(x, C, H, W, pair) {
  const O = pair[0][1].length;
  const a = conv3(x, C, H, W, pair[0][0], pair[0][1], O);
  return conv3(a, O, H, W, pair[1][0], pair[1][1], pair[1][1].length);
}
function pool(x, C, H, W) {
  const h2 = H >> 1, w2 = W >> 1, y = new Float32Array(C * h2 * w2);
  for (let c = 0; c < C; c++) for (let h = 0; h < h2; h++) for (let v = 0; v < w2; v++) {
    const i = c * H * W + 2 * h * W + 2 * v;
    y[c * h2 * w2 + h * w2 + v] = Math.max(x[i], x[i + 1], x[i + W], x[i + W + 1]);
  }
  return y;
}
function upCat(u, Cu, H, W, skip, Cs) {   // nearest-neighbour x2 of u, then skip appended as extra channels
  const h2 = H * 2, w2 = W * 2, y = new Float32Array((Cu + Cs) * h2 * w2);
  for (let c = 0; c < Cu; c++) for (let h = 0; h < h2; h++) for (let v = 0; v < w2; v++)
    y[c * h2 * w2 + h * w2 + v] = u[c * H * W + (h >> 1) * W + (v >> 1)];
  y.set(skip, Cu * h2 * w2);
  return y;
}
// Returns {logits: Float32Array(11*61), taps: {input,d1,d2,d3,u2,u1}} (taps only if wanted)
function unetForward(wt, map, wantTaps) {
  const x = new Float32Array(12 * 64);                     // input padded to 12 x 64, scaled by 1/20
  for (let r = 0; r < NR; r++) for (let d = 0; d < ND; d++) x[r * 64 + d] = map[r * ND + d] / 20;
  const a = block(x, 1, 12, 64, wt.d1);                    // 16 x 12 x 64
  const b = block(pool(a, 16, 12, 64), 16, 6, 32, wt.d2);  // 32 x 6 x 32
  const c = block(pool(b, 32, 6, 32), 32, 3, 16, wt.d3);   // 64 x 3 x 16
  const b2 = block(upCat(c, 64, 3, 16, b, 32), 96, 6, 32, wt.u2);   // 32 x 6 x 32
  const a2 = block(upCat(b2, 32, 6, 32, a, 16), 48, 12, 64, wt.u1); // 16 x 12 x 64
  const [hw, hb] = wt.head, out = new Float32Array(NR * ND);
  for (let r = 0; r < NR; r++) for (let d = 0; d < ND; d++) {
    let s = hb[0];
    for (let c2 = 0; c2 < 16; c2++) s += hw[c2] * a2[c2 * 768 + r * 64 + d];
    out[r * ND + d] = s;
  }
  return { logits: out, taps: wantTaps ? { input: x, d1: a, d2: b, d3: c, u2: b2, u1: a2 } : null };
}

// ---------- detections and scoring ----------
// Connected groups (8 neighbours, Doppler wraps) of pixels over the threshold.
function detections(scores, thr) {
  const seen = new Uint8Array(NR * ND), out = [];
  for (let i = 0; i < NR * ND; i++) {
    if (seen[i] || !(scores[i] > thr)) continue;
    const stack = [i], cells = []; seen[i] = 1;
    while (stack.length) {
      const j = stack.pop(); cells.push(j);
      const r = (j / ND) | 0, d = j % ND;
      for (let dr = -1; dr <= 1; dr++) for (let dd = -1; dd <= 1; dd++) {
        const rr = r + dr; if (rr < 0 || rr >= NR) continue;
        const k = rr * ND + ((d + dd) % ND + ND) % ND;
        if (!seen[k] && scores[k] > thr) { seen[k] = 1; stack.push(k); }
      }
    }
    let best = cells[0]; for (const c of cells) if (scores[c] > scores[best]) best = c;
    out.push({ cells, peak: best, r: (best / ND) | 0, d: best % ND, score: scores[best] });
  }
  return out;
}

// ---------- Tracking: a port of ../tracker/ (Marwa): CFAR/AI points -> Kalman filter per track ----------
const WAVELENGTH = 299792458 / 8.75e9, RANGE_CELL_M = 0.878, SPEED_CELL_MPS = 0.34 / 3.6;
const DOPPLER_CELL_HZ = 2 * SPEED_CELL_MPS / WAVELENGTH, ACCEL_NOISE = 0.05, DT = 0.2;
const RANGE_SIGMA = RANGE_CELL_M / Math.sqrt(12), SPEED_SIGMA = WAVELENGTH / 2 * DOPPLER_CELL_HZ / Math.sqrt(12);
const GATE = 13.8, HITS_TO_CONFIRM = 4, MAX_MISSES = 10, CFAR_POINT_THRESHOLD = 8.0;
// every cell above the threshold that is the strongest within 1 range cell and 2 Doppler cells; returns points
function findPoints(scores, thr) {
  const pts = [];
  for (let r = 0; r < NR; r++) for (let d = 0; d < ND; d++) {
    const v = scores[r * ND + d]; if (!(v > thr)) continue;
    let best = -Infinity;
    for (let rr = Math.max(0, r - 1); rr <= Math.min(NR - 1, r + 1); rr++) for (let k = -2; k <= 2; k++) best = Math.max(best, scores[rr * ND + ((d + k) % ND + ND) % ND]);
    if (v === best) { const dc = d > (ND >> 1) ? d - ND : d; pts.push({ r, d, range: r * RANGE_CELL_M, doppler: dc * DOPPLER_CELL_HZ }); }
  }
  return pts;
}
const toMeas = p => [p.range, -WAVELENGTH / 2 * p.doppler];
const R0 = [RANGE_SIGMA * RANGE_SIGMA, SPEED_SIGMA * SPEED_SIGMA];            // diagonal of R
class Track {
  constructor(number, pt) { this.number = number; this.x = toMeas(pt); this.P = [[R0[0], 0], [0, R0[1]]]; this.hits = 1; this.misses = 0; }
  get confirmed() { return this.hits >= HITS_TO_CONFIRM; }
  predict(dt) {
    const [a, b] = this.x, P = this.P, q = ACCEL_NOISE;
    this.x = [a + dt * b, b];
    const p00 = P[0][0] + dt * (P[1][0] + P[0][1]) + dt * dt * P[1][1] + q * dt ** 3 / 3, p01 = P[0][1] + dt * P[1][1] + q * dt * dt / 2;
    const p10 = P[1][0] + dt * P[1][1] + q * dt * dt / 2, p11 = P[1][1] + q * dt;
    this.P = [[p00, p01], [p10, p11]];
  }
  S() { return [[this.P[0][0] + R0[0], this.P[0][1]], [this.P[1][0], this.P[1][1] + R0[1]]]; }
  distance(pt) {                                                                // squared distance in "doubts"
    const m = toMeas(pt), e0 = m[0] - this.x[0], e1 = m[1] - this.x[1], S = this.S(), det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
    return (e0 * (S[1][1] * e0 - S[0][1] * e1) + e1 * (-S[1][0] * e0 + S[0][0] * e1)) / det;
  }
  correct(pt) {
    const m = toMeas(pt), e = [m[0] - this.x[0], m[1] - this.x[1]], S = this.S(), det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
    const Si = [[S[1][1] / det, -S[0][1] / det], [-S[1][0] / det, S[0][0] / det]], P = this.P;
    const K = [[P[0][0] * Si[0][0] + P[0][1] * Si[1][0], P[0][0] * Si[0][1] + P[0][1] * Si[1][1]],
               [P[1][0] * Si[0][0] + P[1][1] * Si[1][0], P[1][0] * Si[0][1] + P[1][1] * Si[1][1]]];
    this.x = [this.x[0] + K[0][0] * e[0] + K[0][1] * e[1], this.x[1] + K[1][0] * e[0] + K[1][1] * e[1]];
    this.P = [[P[0][0] - (K[0][0] * P[0][0] + K[0][1] * P[1][0]), P[0][1] - (K[0][0] * P[0][1] + K[0][1] * P[1][1])],
              [P[1][0] - (K[1][0] * P[0][0] + K[1][1] * P[1][0]), P[1][1] - (K[1][0] * P[0][1] + K[1][1] * P[1][1])]];
  }
  finished() { return this.misses > (this.confirmed ? MAX_MISSES : 1); }
}
class Tracker {
  constructor() { this.tracks = []; this.next = 1; }
  update(points, dt) {
    points = points.slice();
    for (const t of this.tracks.slice().sort((a, b) => b.hits - a.hits)) {
      t.predict(dt);
      let nearest = null, nd = Infinity;
      for (const p of points) { const dd = t.distance(p); if (dd < nd) { nd = dd; nearest = p; } }
      if (nearest && nd < GATE) { t.correct(nearest); t.hits++; t.misses = 0; points.splice(points.indexOf(nearest), 1); } else t.misses++;
    }
    this.tracks = this.tracks.filter(t => !t.finished());
    for (const p of points) this.tracks.push(new Track(this.next++, p));
    return this.tracks.filter(t => t.confirmed);
  }
}
const dDist = (a, b) => { const x = Math.abs(a - b); return Math.min(x, ND - x); };
// truth: [{r,d}]. Found = a detection group touches the 3x3 around the target. False alarm = a group that does
// not touch the 5 x 13 area around any target (those cells are neither hit nor false alarm, as in the report).
function judge(dets, truth) {
  const found = truth.map(t => dets.some(g => g.cells.some(c => Math.abs(((c / ND) | 0) - t.r) <= 1 && dDist(c % ND, t.d) <= 1)));
  const falseAlarms = dets.filter(g => !truth.some(t => g.cells.some(c =>
    Math.abs(((c / ND) | 0) - t.r) <= 2 && dDist(c % ND, t.d) <= 6)));
  return { found, falseAlarms };
}
function median(a) { const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; }
function timeIt(fn, reps) { const t = []; for (let i = 0; i < reps; i++) { const t0 = performance.now(); fn(); t.push(performance.now() - t0); } return median(t); }

const Engine = { Tracker, findPoints, toMeas, RANGE_CELL_M, SPEED_CELL_MPS, DOPPLER_CELL_HZ, WAVELENGTH, DT, CFAR_POINT_THRESHOLD, NR, ND, CFAR_GUARD, CFAR_TRAIN, cfarCell, toPower, cfarScores, unetForward, detections, judge, timeIt, median };
if (typeof module !== "undefined") module.exports = Engine;
