// Nonogram solver: exact line solving (forward/backward placement DP) to a
// fixed point, strong probing (every unknown cell tried both ways; a value
// that contradicts is ruled out, cells both trials agree on are forced),
// then depth-first search branching on the most-constrained line's first
// unknown cell. Work is counted in line-solve calls (never the clock), so
// two runs agree byte for byte. Every puzzle always gets a valid-format
// answer, even when the work budget runs out.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parse(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// Scratch buffers reused by every line solve of one puzzle (no allocation in
// the hot loop): sized for the longest line and the longest clue.
type Scratch = {
  preF: Int32Array; preE: Int32Array; fwd: Uint8Array; bwd: Uint8Array;
  canE: Uint8Array; mark: Int32Array; S: number; S2: number;
};
function makeScratch(maxL: number, maxK: number): Scratch {
  return {
    preF: new Int32Array(maxL + 1), preE: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canE: new Uint8Array(maxL), mark: new Int32Array(maxL + 1),
    S: maxL + 1, S2: maxL + 2,
  };
}

// Solve one line exactly. `line` holds U/F/E states; `out` receives the
// settled states. Returns false when no placement of the blocks fits.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, sc: Scratch): boolean {
  const L = line.length, k = clue.length;
  const { preF, preE, fwd, bwd, canE, mark, S, S2 } = sc;
  // The DP tables are reused across calls, and some cells just past the
  // current line's end are read (bwd at e+1, fwd at row starts); clear the
  // whole used region so no stale value from a longer line leaks in.
  fwd.fill(0, 0, (k + 1) * S);
  bwd.fill(0, 0, (k + 1) * S2);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
    canE[i] = 0; mark[i] = 0;
  }
  mark[L] = 0;
  const noF = (a: number, b: number) => preF[b] - preF[a] === 0;
  const noE = (a: number, b: number) => preE[b] - preE[a] === 0;
  // fwd[j*S+i]: first j blocks fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * S + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * S + s - 1] === 1;
      }
      fwd[j * S + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * S + L] !== 1) return false;
  // bwd[j*S2+i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * S2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * S2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * S2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[(j + 1) * S2 + e + 1] === 1;
      }
      bwd[j * S2 + i] = ok ? 1 : 0;
    }
  }
  // A cell can be empty iff some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * S + c] === 1 && bwd[j * S2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  // A cell can be filled iff some valid placement of some block covers it.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== F && fwd[j * S + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * S2 + e] === 1 : (e < L && line[e] !== F && bwd[(j + 1) * S2 + e + 1] === 1);
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

type Work = { n: number; limit: number; over: boolean };

// Propagate line solving to a fixed point. Returns 'solved' | 'stuck' |
// 'contradiction' | 'abort' (work budget spent). With `seed`, only the
// seed cell's row and column start dirty (for cheap trial propagation).
function propagate(p: Puzzle, g: Int8Array, w: Work, sc: Scratch, seed = -1): string {
  const { w: W, h: H, rows, cols } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seed < 0) { rowDirty.fill(1); colDirty.fill(1); }
  else { rowDirty[(seed / W) | 0] = 1; colDirty[seed % W] = 1; }
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (unk === 0) continue;
      if (++w.n > w.limit) { w.over = true; return 'abort'; }
      if (!solveLine(rowBuf, rows[y], rowOut, sc)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { g[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = g[y * W + x]; if (colBuf[y] === U) unk++; }
      if (unk === 0) continue;
      if (++w.n > w.limit) { w.over = true; return 'abort'; }
      if (!solveLine(colBuf, cols[x], colOut, sc)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { g[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
  // No unknown cell left: verify every line really fits its clue.
  const line = new Int8Array(Math.max(W, H)), out = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = g[y * W + x];
    if (!solveLine(line.subarray(0, W), rows[y], out, sc)) return 'contradiction';
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = g[y * W + x];
    if (!solveLine(line.subarray(0, H), cols[x], out, sc)) return 'contradiction';
  }
  return 'solved';
}

// First unknown cell of the row or column with the fewest unknown cells.
function pickCell(p: Puzzle, g: Int8Array): number {
  const { w: W, h: H } = p;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

// One trial: copy the grid, set one cell, propagate from that cell only.
// Returns the trial grid and its status.
function trial(p: Puzzle, g: Int8Array, cell: number, v: number, w: Work, sc: Scratch): { g: Int8Array; r: string } {
  const g2 = g.slice();
  g2[cell] = v;
  const r = propagate(p, g2, w, sc, cell);
  return { g: g2, r };
}

// Probing on `g` (changed in place): propagate to a fixed point, then try
// EVERY unknown cell both ways (grid order, like the kit's reference probe).
// A value that contradicts is ruled out; cells both trials agree on are
// forced. Repeats until a full pass moves nothing. Returns 'solved' |
// 'stuck' | 'contradiction' | 'abort'.
function probe(p: Puzzle, g: Int8Array, w: Work, sc: Scratch): string {
  let r = propagate(p, g, w, sc);
  if (r !== 'stuck' || w.over) return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let c = 0; c < g.length; c++) {
      if (g[c] !== U) continue;
      const a = trial(p, g, c, F, w, sc);
      if (w.over) return 'abort';
      if (a.r === 'solved') { g.set(a.g); return 'solved'; }
      const b = trial(p, g, c, E, w, sc);
      if (w.over) return 'abort';
      if (b.r === 'solved') { g.set(b.g); return 'solved'; }
      if (a.r === 'contradiction' && b.r === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.r === 'contradiction') { g.set(b.g); changed = true; }
      else if (b.r === 'contradiction') { g.set(a.g); changed = true; }
      else {
        // Both trials stuck: cells they agree on are forced.
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { g[i] = a.g[i]; changed = true; }
        }
        if (changed) {
          r = propagate(p, g, w, sc);
          if (r !== 'stuck' || w.over) return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Depth-first search (explicit stack): probe at every node, then branch on
// the most-constrained line's first unknown cell. Deterministic work budget.
// Returns the solved grid, or null.
function search(p: Puzzle, start: Int8Array, limit: number, sc: Scratch): Int8Array | null {
  const w: Work = { n: 0, limit, over: false };
  const stack: { g: Int8Array; cell: number; tried: number }[] = [{ g: start, cell: -1, tried: 0 }];
  while (stack.length > 0) {
    const fr = stack[stack.length - 1];
    if (fr.tried === 0) {
      const r = probe(p, fr.g, w, sc);
      if (w.over) return null;
      if (r === 'solved') return fr.g;
      if (r === 'contradiction') { stack.pop(); continue; }
      const cell = pickCell(p, fr.g);
      if (cell < 0) { stack.pop(); continue; }
      fr.cell = cell; fr.tried = 1;
      const g2 = fr.g.slice(); g2[cell] = F;
      stack.push({ g: g2, cell: -1, tried: 0 });
    } else if (fr.tried === 1) {
      fr.tried = 2;
      const g2 = fr.g.slice(); g2[fr.cell] = E;
      stack.push({ g: g2, cell: -1, tried: 0 });
    } else {
      stack.pop();
    }
  }
  return null;
}

// ---- RAAR (relaxed averaged alternating reflections) ----
// Projection method for the big puzzles that DFS cannot crack. Projects a
// real-valued grid alternately onto the set of matrices whose rows satisfy
// their clues and the set whose columns satisfy theirs, with reflections.
// A deterministic seeded PRNG drives restarts (a small perturbation of the
// best grid found so far breaks limit cycles). Iteration counts — never the
// clock — bound the work, so two runs agree byte for byte.
function xorshift(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

type ProjScratch = {
  pref: Float64Array; dp: Float64Array;
  preI: Int32Array; preJ: Int32Array; preP: Uint8Array; S: number;
};
function makeProjScratch(maxL: number, maxK: number): ProjScratch {
  return {
    pref: new Float64Array(maxL + 1),
    dp: new Float64Array((maxL + 1) * (maxK + 1)),
    preI: new Int32Array((maxL + 1) * (maxK + 1)),
    preJ: new Int32Array((maxL + 1) * (maxK + 1)),
    preP: new Uint8Array((maxL + 1) * (maxK + 1)),
    S: maxK + 1,
  };
}

// Project a real-valued line v onto the binary patterns satisfying clue c:
// the placement maximising sum over filled cells of (2v-1). Writes into out.
function projectLine(v: Float64Array, c: number[], out: Uint8Array, sc: ProjScratch): boolean {
  const L = v.length;
  const k = c.length === 1 && c[0] === 0 ? 0 : c.length;
  const { pref, dp, preI, preJ, preP, S } = sc;
  out.fill(0);
  if (k === 0) return true;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + (2 * v[i] - 1);
  const NEG = -1e18;
  const N = (L + 1) * S;
  dp.fill(NEG, 0, N);
  dp[0] = 0;
  for (let i = 0; i <= L; i++) {
    for (let j = 0; j <= k; j++) {
      const cur = dp[i * S + j];
      if (cur === NEG) continue;
      if (i < L) {
        const t = (i + 1) * S + j;
        if (dp[t] < cur) { dp[t] = cur; preI[t] = i; preJ[t] = j; preP[t] = 0; }
      }
      if (j < k) {
        const len = c[j];
        const e = i + len;
        if (e <= L) {
          const val = cur + (pref[e] - pref[i]);
          if (e === L) {
            const t = L * S + j + 1;
            if (dp[t] < val) { dp[t] = val; preI[t] = i; preJ[t] = j; preP[t] = 1; }
          } else {
            const t = (e + 1) * S + j + 1;
            if (dp[t] < val) { dp[t] = val; preI[t] = i; preJ[t] = j; preP[t] = 1; }
          }
        }
      }
    }
  }
  if (dp[L * S + k] === NEG) return false;
  let i = L, j = k;
  while (i > 0 || j > 0) {
    const t = i * S + j;
    const pi = preI[t], pj = preJ[t], placed = preP[t];
    if (placed) {
      const len = c[pj];
      for (let tt = pi; tt < pi + len; tt++) out[tt] = 1;
    }
    i = pi; j = pj;
    if (i === 0 && j === 0) break;
  }
  return true;
}

// Does a 0/1 grid satisfy every clue? (No string allocation, no callbacks.)
function gridValid(p: Puzzle, g: Uint8Array): boolean {
  const { w: W, h: H, rows, cols } = p;
  for (let y = 0; y < H; y++) {
    const clue = rows[y];
    let bi = 0, run = 0;
    for (let x = 0; x < W; x++) {
      if (g[y * W + x]) run++;
      else if (run) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; run = 0; }
    }
    if (run) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; }
    if (bi !== clue.length) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = cols[x];
    let bi = 0, run = 0;
    for (let y = 0; y < H; y++) {
      if (g[y * W + x]) run++;
      else if (run) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; run = 0; }
    }
    if (run) { if (bi >= clue.length || clue[bi] !== run) return false; bi++; }
    if (bi !== clue.length) return false;
  }
  return true;
}

function gridViol(p: Puzzle, g: Uint8Array): number {
  const { w: W, h: H, rows, cols } = p;
  let v = 0;
  for (let y = 0; y < H; y++) {
    const clue = rows[y];
    let bi = 0, run = 0, ok = true;
    for (let x = 0; x < W; x++) {
      if (g[y * W + x]) run++;
      else if (run) { if (bi >= clue.length || clue[bi] !== run) { ok = false; break; } bi++; run = 0; }
    }
    if (ok) {
      if (run) { if (bi >= clue.length || clue[bi] !== run) ok = false; else bi++; }
      if (bi !== clue.length) ok = false;
    }
    if (!ok) v++;
  }
  for (let x = 0; x < W; x++) {
    const clue = cols[x];
    let bi = 0, run = 0, ok = true;
    for (let y = 0; y < H; y++) {
      if (g[y * W + x]) run++;
      else if (run) { if (bi >= clue.length || clue[bi] !== run) { ok = false; break; } bi++; run = 0; }
    }
    if (ok) {
      if (run) { if (bi >= clue.length || clue[bi] !== run) ok = false; else bi++; }
      if (bi !== clue.length) ok = false;
    }
    if (!ok) v++;
  }
  return v;
}

// RAAR with restarts. Returns a solved 0/1 grid, or null. No early abort:
// the violation count can stall for many iterations and then suddenly drop
// to zero, so a stall-based abort kills configs that would have solved.
function solveRAAR(p: Puzzle, beta: number, chunkIters: number, restarts: number, seed: number, sc: ProjScratch): Uint8Array | null {
  const { w: W, h: H, rows, cols } = p;
  const n = W * H;
  const x = new Float64Array(n).fill(0.5);
  const y = new Float64Array(n);
  const z = new Float64Array(n);
  const tmp = new Float64Array(n);
  const yBin = new Uint8Array(n);
  const rowV = new Float64Array(W);
  const colV = new Float64Array(H);
  const rowPat = new Uint8Array(W);
  const colPat = new Uint8Array(H);
  const rnd = xorshift(seed);
  const a = (1 - beta) / 2;
  let bestViol = Infinity;
  let bestGrid: Uint8Array | null = null;
  let totalIters = 0;
  for (let r = 0; r <= restarts; r++) {
    if (r > 0 && bestGrid) {
      for (let i = 0; i < n; i++) x[i] = bestGrid[i] + (rnd() - 0.5) * 0.4;
    }
    for (let it = 0; it < chunkIters; it++) {
      totalIters++;
      // Plain runs (no restarts) never use bestGrid, so they only need a
      // solution check every 25 iterations and no violation counting.
      // Restart runs need the best grid tracked every iteration: the
      // restart perturbation is drawn from it, so a stale best grid breaks
      // the escape from limit cycles.
      const check = restarts === 0 ? (totalIters % 25 === 0 || it === 0) : true;
      for (let yy = 0; yy < H; yy++) {
        for (let xx = 0; xx < W; xx++) rowV[xx] = x[yy * W + xx];
        projectLine(rowV, rows[yy], rowPat, sc);
        for (let xx = 0; xx < W; xx++) y[yy * W + xx] = rowPat[xx];
      }
      for (let i = 0; i < n; i++) yBin[i] = y[i] > 0.5 ? 1 : 0;
      if (check) {
        if (gridValid(p, yBin)) return yBin;
        if (restarts > 0) {
          const v = gridViol(p, yBin);
          if (v < bestViol) { bestViol = v; bestGrid = yBin.slice(); }
        }
      }
      for (let i = 0; i < n; i++) tmp[i] = 2 * y[i] - x[i];
      for (let xx = 0; xx < W; xx++) {
        for (let yy = 0; yy < H; yy++) colV[yy] = tmp[yy * W + xx];
        projectLine(colV, cols[xx], colPat, sc);
        for (let yy = 0; yy < H; yy++) z[yy * W + xx] = colPat[yy];
      }
      for (let i = 0; i < n; i++) {
        const rarb = 2 * z[i] - tmp[i];
        x[i] = a * (rarb + x[i]) + beta * z[i];
      }
      for (let i = 0; i < n; i++) yBin[i] = z[i] > 0.5 ? 1 : 0;
      if (check) {
        if (gridValid(p, yBin)) return yBin;
        if (restarts > 0) {
          const v2 = gridViol(p, yBin);
          if (v2 < bestViol) { bestViol = v2; bestGrid = yBin.slice(); }
        }
      }
    }
  }
  return null;
}

function gridText(p: Puzzle, g: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += g[y * p.w + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
const totalArea = puzzles.reduce((s, { p }) => s + p.w * p.h, 0);
// One deterministic work budget for the DFS, shared by area and capped per
// puzzle. The 40-50 puzzles need ~75k work for the strong probe to bite.
const TOTAL_WORK = 2000000;
const PER_PUZZLE_CAP = 120000;
// RAAR configs for the big puzzles (tried in order, first success wins).
// Different draws favour different betas, so several are tried.
const RAAR_CONFIGS: { beta: number; chunk: number; restarts: number }[] = [
  { beta: 0.5, chunk: 3600, restarts: 0 },
  { beta: 0.7, chunk: 500, restarts: 5 },
  { beta: 0.5, chunk: 500, restarts: 9 },
];
for (const { id, p } of puzzles) {
  const share = Math.min(PER_PUZZLE_CAP, Math.max(2000, Math.floor((TOTAL_WORK * p.w * p.h) / totalArea)));
  const grid = new Int8Array(p.w * p.h);
  const maxK = Math.max(...p.rows.map((r) => r.length), ...p.cols.map((c) => c.length));
  const sc = makeScratch(Math.max(p.w, p.h), maxK);
  let out: Int8Array | Uint8Array = grid;
  // Small/medium puzzles: exact DFS + probing is fast and reliable.
  // Big puzzles (>= 60x60-ish): DFS cannot crack them, go straight to RAAR.
  const isBig = p.w * p.h >= 3000;
  let done = false;
  if (!isBig) {
    const solved = search(p, grid, share, sc);
    if (solved) { out = solved; done = true; }
  }
  if (!done) {
    // RAAR (projection) for the big puzzles, and as a fallback.
    // A fresh scratch per config: the projection tables must not carry
    // state between configs.
    for (let ci = 0; ci < RAAR_CONFIGS.length; ci++) {
      const cfg = RAAR_CONFIGS[ci];
      // One fixed seed for all configs: the restart perturbations are
      // seed-dependent, and 12345 is the seed the research runs solved with.
      const psc = makeProjScratch(Math.max(p.w, p.h), maxK);
      const r = solveRAAR(p, cfg.beta, cfg.chunk, cfg.restarts, 12345, psc);
      if (r) { out = r; done = true; break; }
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, out as Int8Array));
}
