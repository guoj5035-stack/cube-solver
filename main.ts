// cube-solver: a two-phase Rubik's Cube solver written for make.fun's
// "Build the best Rubik's Cube solver, 6 December 2026" bounty.
//
// Approach (Herbert Kociemba's two-phase idea, implemented from scratch):
//   Phase 1 drives the cube into the subgroup <U, D, R2, F2, L2, B2>:
//   every corner's U/D sticker back on a U/D face, every edge oriented,
//   and the four slice edges (FR, FL, BL, BR) back in the slice.
//   Phase 2 finishes the cube inside that subgroup's ten moves.
// Both phases are IDA* searches over small integer coordinates, pruned by
// breadth-first distance tables that are generated deterministically at
// start-up (nothing is shipped as a lookup file, so the repo stays tiny).
//
// To beat a plain first-solution search, each cube is attacked from
// six "views": three choices of which axis plays the U/D role (the
// cube itself and the cube conjugated by the two quarter-turn rotations
// that move the U/D axis onto the F/B and R/L axes), each with its
// inverse. A solution found in a rotated view is mapped back move by
// move; a solution of the inverse cube is reversed and inverted.
// All views share one incumbent bound, so every view only searches for
// something strictly shorter than the best so far, phase-2 results
// are cached by subgroup state across views and cubes, and each
// phase-2 completion is the shortest one for its endpoint: lengths
// up to eight come from a meet-in-the-middle table of exact phase-2
// distances (breadth-first from the solved subgroup state, one extra
// step covers nine), longer ones from a phase-2 search that deepens
// iteratively from its pruning-table lower bound. The set's node
// budget is spent in two stages: shallow runs (phase 1 up to 12
// moves) over all six views, round-robin across cubes, then
// concentrated deep runs (phase 1 past 12, where endpoints with a
// short phase 2 can still win), allocated by remaining score room
// discounted by nodes already spent.
//
// Determinism: the search budget is counted in search nodes, never in
// wall-clock time, and nothing reads the clock, randomness or the
// environment (the two directory overrides below only locate the input
// and output folders for local runs, exactly as the kit's starter does).
// Two runs on the same set therefore produce byte-identical answers.
//
// I/O: reads /input/<id>/cube.txt (54 facelets, faces U R F D L B),
// writes /output/<id>/solution.txt (space-separated half-turn-metric
// moves). One run answers the whole set of ten cubes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------
// Geometry. Axes: 0 = x (R/L), 1 = y (U/D), 2 = z (F/B). A cubie
// position is a triple with each coordinate in {-1, 0, 1}. Corner
// positions have no zero coordinate, edge positions exactly one.
// Cubies are numbered by their home (solved) position.
// ---------------------------------------------------------------------

const CORNER_POS = [];
for (const y of [1, -1])
  for (const z of [1, -1])
    for (const x of [1, -1]) CORNER_POS.push([x, y, z]);

const EDGE_POS = [];
for (const y of [1, -1])
  for (const x of [1, -1]) EDGE_POS.push([x, y, 0]);
for (const y of [1, -1])
  for (const z of [1, -1]) EDGE_POS.push([0, y, z]);
for (const z of [1, -1])
  for (const x of [1, -1]) EDGE_POS.push([x, 0, z]);
// EDGE_POS[0..7] are the U/D-layer edges, EDGE_POS[8..11] the slice edges.

const posKey = (p) => (p[0] + 1) + 3 * (p[1] + 1) + 9 * (p[2] + 1);
const CORNER_AT = new Map(CORNER_POS.map((p, i) => [posKey(p), i]));
const EDGE_AT = new Map(EDGE_POS.map((p, i) => [posKey(p), i]));

// Faces in the order of the facelet string: U R F D L B.
// n = outward normal, up/right = the picture's up and right directions
// when the face is viewed from outside (F at the bottom of U's picture,
// F at the top of D's, U up for the side faces).
const FACES = [
  { ch: 'U', n: [0, 1, 0], up: [0, 0, -1], right: [1, 0, 0] },
  { ch: 'R', n: [1, 0, 0], up: [0, 1, 0], right: [0, 0, -1] },
  { ch: 'F', n: [0, 0, 1], up: [0, 1, 0], right: [1, 0, 0] },
  { ch: 'D', n: [0, -1, 0], up: [0, 0, 1], right: [1, 0, 0] },
  { ch: 'L', n: [-1, 0, 0], up: [0, 1, 0], right: [0, 0, 1] },
  { ch: 'B', n: [0, 0, -1], up: [0, 1, 0], right: [-1, 0, 0] },
];
const FACE_AXIS = [1, 0, 2, 1, 0, 2]; // axis of each face's normal
const FACE_SIGN = [1, 1, 1, -1, -1, -1];
const FACE_OF_NORMAL = new Map(FACES.map((f, i) => [posKey(f.n), i]));

// Facelet slot s (0..53): position and sticker axis.
const SLOT_POS = [];
const SLOT_AXIS = [];
for (let f = 0; f < 6; f++) {
  const { n, up, right } = FACES[f];
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) {
      SLOT_POS.push([
        n[0] + right[0] * (c - 1) + up[0] * (1 - r),
        n[1] + right[1] * (c - 1) + up[1] * (1 - r),
        n[2] + right[2] * (c - 1) + up[2] * (1 - r),
      ]);
      SLOT_AXIS.push(FACE_AXIS[f]);
    }
}

// Corner twist value of a corner whose U/D sticker lies on `axis` at
// position `pos`: 0 when the sticker is on the y axis, else 1 or 2 by
// the cyclic order of the three axes around the outward diagonal.
// This is the usual orientation: twists of a legal cube sum to 0 mod 3.
function twistOfAxis(pos, axis) {
  if (axis === 1) return 0;
  const s = pos[0] * pos[1] * pos[2];
  const next = s > 0 ? 2 : 0; // axis after y in the cyclic order
  return axis === next ? 1 : 2;
}
function axisOfTwist(pos, twist) {
  if (twist === 0) return 1;
  const s = pos[0] * pos[1] * pos[2];
  const next = s > 0 ? 2 : 0;
  return twist === 1 ? next : 3 - 1 - next;
}
// Edge orientation: 0 when the edge's primary sticker (its U/D sticker
// for U/D edges, its F/B sticker for slice edges) lies on the position's
// primary axis (y for U/D positions, z for slice positions).
const edgePrimaryAxis = (pos) => (pos[1] !== 0 ? 1 : 2);
function flipOfAxis(pos, axis) {
  return axis === edgePrimaryAxis(pos) ? 0 : 1;
}
function axisOfFlip(pos, flip) {
  const p = edgePrimaryAxis(pos);
  if (flip === 0) return p;
  for (let a = 0; a < 3; a++) if (a !== p && pos[a] !== 0) return a;
  return p;
}

// ---------------------------------------------------------------------
// Cube state: cp/co for corners, ep/eo for edges. cp[i] is the cubie
// sitting at position i; co[i] its twist; likewise ep/eo.
// A move is stored as the state it produces from the solved cube:
// applying move M to state S gives cp'[i] = S.cp[M.cp[i]] and
// co'[i] = (S.co[M.cp[i]] + M.co[i]) mod 3 (likewise for edges).
// ---------------------------------------------------------------------

function solvedState() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
function cloneState(s) {
  return { cp: s.cp.slice(), co: s.co.slice(), ep: s.ep.slice(), eo: s.eo.slice() };
}
function applyMoveInPlace(s, m) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = s.cp[m.cp[i]];
    co[i] = (s.co[m.cp[i]] + m.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = s.ep[m.ep[i]];
    eo[i] = (s.eo[m.ep[i]] + m.eo[i]) & 1;
  }
  s.cp = cp; s.co = co; s.ep = ep; s.eo = eo;
  return s;
}
function composeMoves(a, b) {
  // the move that applies a first, then b
  const s = cloneState(a);
  return applyMoveInPlace(s, b);
}
function invertState(s) {
  const inv = solvedState();
  for (let i = 0; i < 8; i++) {
    inv.cp[s.cp[i]] = i;
    inv.co[s.cp[i]] = (3 - s.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[s.ep[i]] = i;
    inv.eo[s.ep[i]] = s.eo[i];
  }
  return inv;
}
function isSolved(s) {
  for (let i = 0; i < 8; i++) if (s.cp[i] !== i || s.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (s.ep[i] !== i || s.eo[i] !== 0) return false;
  return true;
}

// Rotate a vector by +90 degrees (right-hand rule) about `axis`.
function rotPlus90(v, axis) {
  const b = (axis + 1) % 3;
  const c = (axis + 2) % 3;
  const out = [0, 0, 0];
  out[axis] = v[axis];
  out[c] = v[b];
  out[b] = -v[c];
  return out;
}
function rotVec(v, axis, quarterTurns) {
  let out = v.slice();
  const k = ((quarterTurns % 4) + 4) % 4;
  for (let i = 0; i < k; i++) out = rotPlus90(out, axis);
  return out;
}

// Apply a geometric rotation (whole cube, or one layer when layerSign
// is given) to a state described by sticker axes, returning the
// (cp, co, ep, eo) move it corresponds to. Used once at start-up to
// derive every move table from the geometry above.
function geometricMove(axis, quarterTurns, layerSign) {
  const cAxis = new Array(8).fill(1);
  const eAxis = EDGE_POS.map((p) => edgePrimaryAxis(p));
  const cp = [0, 1, 2, 3, 4, 5, 6, 7];
  const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
  const ncp = cp.slice();
  const nca = cAxis.slice();
  const nep = ep.slice();
  const nea = eAxis.slice();
  const turn = (pos, stickerAxis, table, dest) => {
    if (layerSign !== null && pos[axis] !== layerSign) return;
    const np = rotVec(pos, axis, quarterTurns);
    const dir = [0, 0, 0];
    dir[stickerAxis] = pos[stickerAxis];
    const nd = rotVec(dir, axis, quarterTurns);
    let na = 0;
    for (let a = 0; a < 3; a++) if (nd[a] !== 0) na = a;
    dest(table.get(posKey(np)), na);
  };
  for (let i = 0; i < 8; i++)
    turn(CORNER_POS[i], cAxis[i], CORNER_AT, (j, na) => { ncp[j] = cp[i]; nca[j] = na; });
  for (let i = 0; i < 12; i++)
    turn(EDGE_POS[i], eAxis[i], EDGE_AT, (j, na) => { nep[j] = ep[i]; nea[j] = na; });
  const co = ncp.map((_, i) => twistOfAxis(CORNER_POS[i], nca[i]));
  const eo = nep.map((_, i) => flipOfAxis(EDGE_POS[i], nea[i]));
  return { cp: ncp, co, ep: nep, eo };
}

// The 18 moves: index = face * 3 + power, power 0/1/2 = one, two or
// three clockwise quarter turns of that face seen from outside.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  // Clockwise from outside = -90 deg about the outward normal axis,
  // i.e. +90 deg about the positive axis times -sign.
  const q = geometricMove(FACE_AXIS[f], -FACE_SIGN[f], FACE_SIGN[f]);
  MOVES.push(q);
  MOVES.push(composeMoves(q, q));
  MOVES.push(composeMoves(composeMoves(q, q), q));
}
const moveFace = (m) => (m / 3) | 0;
const moveName = (m) => FACES[moveFace(m)].ch + ['', '2', "'"][m % 3];
const invertMove = (m) => moveFace(m) * 3 + (2 - (m % 3));

// Whole-cube rotations used as extra views: about x and about z by
// +90 degrees, which carry the U/D axis onto the F/B and R/L axes.
const ROT_X = geometricMove(0, 1, null);
const ROT_Z = geometricMove(2, 1, null);
function conjugateState(s, rot) {
  // rot . s . rot^-1, as a state
  const t = cloneState(invertState(rot));
  applyMoveInPlace(t, s);
  applyMoveInPlace(t, rot);
  return t;
}
function mapMoveThroughRotation(m, rotAxis) {
  // the move R^-1 . m . R, where R is the +90 rotation about rotAxis:
  // its face normal is R^-1 applied to m's face normal, power unchanged.
  const n = FACES[moveFace(m)].n;
  const rn = rotVec(n, rotAxis, -1);
  const f = FACE_OF_NORMAL.get(posKey(rn));
  return f * 3 + (m % 3);
}

// Parse a 54-letter facelet string into a state.
function parseFacelets(text) {
  const s = text.trim();
  if (!/^[URFDLB]{54}$/.test(s)) throw new Error('cube.txt is not a 54-letter facelet string');
  const state = solvedState();
  // Group slots by cubie position.
  const byPos = new Map();
  for (let slot = 0; slot < 54; slot++) {
    const key = posKey(SLOT_POS[slot]);
    if (!byPos.has(key)) byPos.set(key, []);
    byPos.get(key).push(slot);
  }
  for (const slots of byPos.values()) {
    if (slots.length === 1) continue; // centre
    const pos = SLOT_POS[slots[0]];
    // The cubie's home position is the sum of its stickers' colour
    // direction vectors.
    const home = [0, 0, 0];
    for (const slot of slots) {
      const f = FACES.findIndex((x) => x.ch === s[slot]);
      home[0] += FACES[f].n[0];
      home[1] += FACES[f].n[1];
      home[2] += FACES[f].n[2];
    }
    if (slots.length === 3) {
      const ci = CORNER_AT.get(posKey(pos));
      state.cp[ci] = CORNER_AT.get(posKey(home));
      const udSlot = slots.find((slot) => s[slot] === 'U' || s[slot] === 'D');
      state.co[ci] = twistOfAxis(pos, SLOT_AXIS[udSlot]);
    } else {
      const ei = EDGE_AT.get(posKey(pos));
      const cubie = EDGE_AT.get(posKey(home));
      state.ep[ei] = cubie;
      const primaryHomeAxis = edgePrimaryAxis(home);
      const primarySlot = slots.find((slot) => FACE_AXIS[FACES.findIndex((x) => x.ch === s[slot])] === primaryHomeAxis);
      state.eo[ei] = flipOfAxis(pos, SLOT_AXIS[primarySlot]);
    }
  }
  return state;
}

// ---------------------------------------------------------------------
// Coordinates. Each coordinate is a small integer naming one aspect of
// the cube; move tables say how each of the 18 moves changes it.
//   twist  3^7 = 2187    corner twists (the 8th is forced)
//   flip   2^11 = 2048   edge flips (the 12th is forced)
//   slice  C(12,4) = 495 which positions hold the four slice edges
//   cperm  8! = 40320    corner permutation
//   eperm  8! = 40320    permutation of the eight U/D edges (phase 2)
//   sperm  4! = 24       permutation of the slice edges (phase 2)
// ---------------------------------------------------------------------

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_CPERM = 40320;
const N_EPERM = 40320;
const N_SPERM = 24;

const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++)
    BINOM[n].push(k === 0 || k === n ? 1 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function twistCoord(s) {
  let v = 0;
  for (let i = 6; i >= 0; i--) v = v * 3 + s.co[i];
  return v;
}
function flipCoord(s) {
  let v = 0;
  for (let i = 10; i >= 0; i--) v = v * 2 + s.eo[i];
  return v;
}
function sliceCoord(s) {
  // positions of the slice cubies (8..11), counted from position 11
  // down so that the solved slice is coordinate 0.
  const pos = [];
  for (let i = 0; i < 12; i++) if (s.ep[i] >= 8) pos.push(11 - i);
  pos.sort((a, b) => a - b);
  let v = 0;
  for (let j = 0; j < 4; j++) v += BINOM[pos[j]][j + 1];
  return v;
}
function permCoord(perm, n) {
  let v = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (perm[j] < perm[i]) smaller++;
    v = v * (n - i) + smaller;
  }
  return v;
}
function permFromCoord(v, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (v / f) | 0;
    v -= k * f;
    out[i] = avail.splice(k, 1)[0];
  }
  return out;
}
const cpermCoord = (s) => permCoord(s.cp, 8);
const epermCoord = (s) => permCoord(s.ep.slice(0, 8), 8);
const spermCoord = (s) => permCoord(s.ep.slice(8, 12).map((x) => x - 8), 4);

// Representative states, one per coordinate value, used to build the
// move tables: set the coordinate, apply the move, read it back.
function stateWithTwist(v) {
  const s = solvedState();
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    s.co[i] = v % 3;
    sum += s.co[i];
    v = (v / 3) | 0;
  }
  s.co[7] = (3 - (sum % 3)) % 3;
  return s;
}
function stateWithFlip(v) {
  const s = solvedState();
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    s.eo[i] = v % 2;
    sum += s.eo[i];
    v = (v / 2) | 0;
  }
  s.eo[11] = sum % 2;
  return s;
}
function stateWithSlice(v) {
  const s = solvedState();
  const pos = [];
  let rest = v;
  for (let j = 3; j >= 0; j--) {
    let p = j;
    while (BINOM[p + 1][j + 1] <= rest) p++;
    pos[j] = p;
    rest -= BINOM[p][j + 1];
  }
  const slicePos = pos.map((p) => 11 - p).sort((a, b) => a - b);
  const others = [];
  for (let i = 0; i < 12; i++) if (!slicePos.includes(i)) others.push(i);
  slicePos.forEach((p, j) => { s.ep[p] = 8 + j; });
  others.forEach((p, j) => { s.ep[p] = j; });
  return s;
}
// Move tables, built by applying each move to a representative state
// of every coordinate value and reading the coordinate back. The
// representatives are manipulated as bare arrays (no allocation in
// the inner loops) so start-up stays fast.
function buildTwistMove() {
  const table = new Int32Array(N_TWIST * 18);
  const co = new Int32Array(8);
  const out = new Int32Array(8);
  for (let v = 0; v < N_TWIST; v++) {
    let x = v;
    let sum = 0;
    for (let i = 0; i < 7; i++) {
      co[i] = x % 3;
      sum += co[i];
      x = (x / 3) | 0;
    }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let i = 0; i < 8; i++) out[i] = (co[mv.cp[i]] + mv.co[i]) % 3;
      let w = 0;
      for (let i = 6; i >= 0; i--) w = w * 3 + out[i];
      table[v * 18 + m] = w;
    }
  }
  return table;
}
function buildFlipMove() {
  const table = new Int32Array(N_FLIP * 18);
  const eo = new Int32Array(12);
  const out = new Int32Array(12);
  for (let v = 0; v < N_FLIP; v++) {
    let x = v;
    let sum = 0;
    for (let i = 0; i < 11; i++) {
      eo[i] = x % 2;
      sum += eo[i];
      x = (x / 2) | 0;
    }
    eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let i = 0; i < 12; i++) out[i] = (eo[mv.ep[i]] + mv.eo[i]) & 1;
      let w = 0;
      for (let i = 10; i >= 0; i--) w = w * 2 + out[i];
      table[v * 18 + m] = w;
    }
  }
  return table;
}
function buildSliceMove() {
  const table = new Int32Array(N_SLICE * 18);
  const ep = new Int32Array(12);
  const out = new Int32Array(12);
  const readSlice = (arr) => {
    let v = 0;
    let j = 0;
    // positions of slice cubies counted from position 11 down
    const pos = [];
    for (let i = 0; i < 12; i++) if (arr[i] >= 8) pos.push(11 - i);
    pos.sort((a, b) => a - b);
    for (j = 0; j < 4; j++) v += BINOM[pos[j]][j + 1];
    return v;
  };
  for (let v = 0; v < N_SLICE; v++) {
    const base = stateWithSlice(v);
    for (let i = 0; i < 12; i++) ep[i] = base.ep[i];
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let i = 0; i < 12; i++) out[i] = ep[mv.ep[i]];
      table[v * 18 + m] = readSlice(out);
    }
  }
  return table;
}
function buildPermMove(size, n, movePerms, offset) {
  // movePerms[m] = source-index array of move m for this cubie set
  const table = new Int32Array(size * 18);
  const perm = new Int32Array(n);
  const out = new Int32Array(n);
  for (let v = 0; v < size; v++) {
    const p = permFromCoord(v, n);
    for (let i = 0; i < n; i++) perm[i] = p[i];
    for (let m = 0; m < 18; m++) {
      const src = movePerms[m];
      for (let i = 0; i < n; i++) out[i] = perm[src[i] - offset];
      table[v * 18 + m] = permCoord(out, n);
    }
  }
  return table;
}

const twistMove = buildTwistMove();
const flipMove = buildFlipMove();
const sliceMove = buildSliceMove();
const cpermMove = buildPermMove(N_CPERM, 8, MOVES.map((m) => m.cp), 0);
const epermMove = buildPermMove(N_EPERM, 8, MOVES.map((m) => m.ep.slice(0, 8)), 0);
const spermMove = buildPermMove(N_SPERM, 4, MOVES.map((m) => m.ep.slice(8, 12)), 8);

// cperm6: where cubies 0..5 sit and in what order (C(8,6) * 6! = 20160).
// Combined with the slice coordinate it gives a phase-1 bound that
// watches six corners and the slice edges at once.
const N_CPERM6 = 20160;
function cperm6Coord(cp) {
  const pos = [];
  const order = [];
  for (let i = 0; i < 8; i++)
    if (cp[i] < 6) {
      pos.push(i);
      order.push(cp[i]);
    }
  let comb = 0;
  for (let j = 0; j < 6; j++) comb += BINOM[pos[j]][j + 1];
  return comb * 720 + permCoord(order, 6);
}
function buildCperm6Move() {
  const table = new Int32Array(N_CPERM6 * 18);
  const cp = new Int32Array(8);
  const out = new Int32Array(8);
  for (let v = 0; v < N_CPERM6; v++) {
    const comb = (v / 720) | 0;
    const perm = permFromCoord(v % 720, 6);
    const pos = [];
    let rest = comb;
    for (let j = 5; j >= 0; j--) {
      let p = j;
      while (BINOM[p + 1][j + 1] <= rest) p++;
      pos[j] = p;
      rest -= BINOM[p][j + 1];
    }
    const used = new Set(pos);
    const others = [];
    for (let i = 0; i < 8; i++) if (!used.has(i)) others.push(i);
    pos.forEach((p, j) => { cp[p] = perm[j]; });
    others.forEach((p, j) => { cp[p] = 6 + j; });
    for (let m = 0; m < 18; m++) {
      const src = MOVES[m].cp;
      for (let i = 0; i < 8; i++) out[i] = cp[src[i]];
      table[v * 18 + m] = cperm6Coord(out);
    }
  }
  return table;
}
const cperm6Move = buildCperm6Move();

// Phase 2 moves: U, U2, U', R2, F2, D, D2, D', L2, B2.
const PHASE2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IS_PHASE2 = new Uint8Array(18);
for (const m of PHASE2_MOVES) IS_PHASE2[m] = 1;

// Moves allowed after a move of face `last` (6 = start): never the same
// face twice, and of two opposite faces only in the order U before D,
// R before L, F before B (opposite turns commute, so this loses no
// solutions and removes duplicates).
function allowedAfter(last, phase2Only) {
  const out = [];
  for (let m = 0; m < 18; m++) {
    if (phase2Only && !IS_PHASE2[m]) continue;
    const f = moveFace(m);
    if (last !== 6) {
      if (f === last) continue;
      if (FACE_AXIS[f] === FACE_AXIS[last] && f < last) continue;
    }
    out.push(m);
  }
  return Int32Array.from(out);
}
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last < 7; last++) {
  NEXT1.push(allowedAfter(last, false));
  NEXT2.push(allowedAfter(last, true));
}

// ---------------------------------------------------------------------
// Pruning tables: exact breadth-first distances in coordinate
// projections, hence admissible lower bounds for the searches.
//   sliceTwist, sliceFlip   phase 1: moves to reach the subgroup
//   cornerAll               phase 1: moves to permute the corners home
//   cperm6Slice             phase 1: moves to permute six corners
//                           home and bring the slice edges into the
//                           slice (a phase-2-aware bound: it watches
//                           what phase 2 will still have to do)
//   cornerSlice, edgeSlice  phase 2 bounds
// ---------------------------------------------------------------------

// Breadth-first distances over a pair of coordinates (index =
// a * sizeB + b), expanding every state by the given moves. Written
// as one tight loop per table shape so start-up stays fast.
function bfsPair(sizeA, sizeB, moveA, moveB, moves) {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  // Pre-scale the A transitions by sizeB so the inner loop is two
  // lookups and an add.
  const moveAScaled = new Int32Array(moveA.length);
  for (let i = 0; i < moveA.length; i++) moveAScaled[i] = moveA[i] * sizeB;
  const allMoves = moves.length === 18;
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    const a = (cur / sizeB) | 0;
    const b = cur - a * sizeB;
    const aBase = a * 18;
    const bBase = b * 18;
    if (allMoves) {
      for (let m = 0; m < 18; m++) {
        const nxt = moveAScaled[aBase + m] + moveB[bBase + m];
        if (dist[nxt] === 255) {
          dist[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    } else {
      for (let k = 0; k < moves.length; k++) {
        const m = moves[k];
        const nxt = moveAScaled[aBase + m] + moveB[bBase + m];
        if (dist[nxt] === 255) {
          dist[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    }
  }
  return dist;
}
function bfsSingle(size, move, moves) {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    const base = cur * 18;
    for (let k = 0; k < moves.length; k++) {
      const nxt = move[base + moves[k]];
      if (dist[nxt] === 255) {
        dist[nxt] = d;
        queue[tail++] = nxt;
      }
    }
  }
  return dist;
}
const ALL_MOVES = Array.from({ length: 18 }, (_, m) => m);

const sliceTwistDist = bfsPair(N_SLICE, N_TWIST, sliceMove, twistMove, ALL_MOVES);
const sliceFlipDist = bfsPair(N_SLICE, N_FLIP, sliceMove, flipMove, ALL_MOVES);
const twistFlipDist = bfsPair(N_TWIST, N_FLIP, twistMove, flipMove, ALL_MOVES);
const cornerAllDist = bfsSingle(N_CPERM, cpermMove, ALL_MOVES);
const cperm6SliceDist = bfsPair(N_CPERM6, N_SLICE, cperm6Move, sliceMove, ALL_MOVES);
const cornerSliceDist = bfsPair(N_CPERM, N_SPERM, cpermMove, spermMove, PHASE2_MOVES);
const edgeSliceDist = bfsPair(N_EPERM, N_SPERM, epermMove, spermMove, PHASE2_MOVES);
// edgeDist2: exact phase-2 distance to bring the U/D edges home
// (slice order ignored); an ordering signal for phase-1 children.
const edgeDist2 = bfsSingle(N_EPERM, epermMove, PHASE2_MOVES);
// cornerDist2: exact phase-2 distance to bring the corners home
// (edges ignored); an ordering signal for phase-1 children.
const cornerDist2 = bfsSingle(N_CPERM, cpermMove, PHASE2_MOVES);

// Cache of phase-2 results by subgroup state (see startPhase2).
const phase2Cache = new Map();

// Phase-2 meet-in-the-middle table: exact phase-2 distances up to
// MEET_DEPTH, by BFS from the solved subgroup state over
// (cperm, eperm, sperm). Entries are packed as key * 4096 +
// move * 16 + dist in a sorted Float64Array (key < 2^36, so the
// packing is exact); `move` is the BFS step that reached the
// state, so a shortest phase-2 solution is read off by walking
// inverse moves back to the solved state. An endpoint absent
// from the table needs at least MEET_DEPTH + 1 phase-2 moves.
const MEET_DEPTH = 8;
function buildMeetTable() {
  let visited = new Float64Array([0]);
  let frontier = new Float64Array([0]);
  for (let d = 0; d < MEET_DEPTH; d++) {
    const cand = [];
    for (let i = 0; i < frontier.length; i++) {
      const key = Math.floor(frontier[i] / 4096);
      const sperm = key % N_SPERM;
      const eperm = Math.floor(key / N_SPERM) % N_EPERM;
      const cperm = Math.floor(key / (N_SPERM * N_EPERM));
      const cBase = cperm * 18;
      const eBase = eperm * 18;
      const sBase = sperm * 18;
      for (let k = 0; k < PHASE2_MOVES.length; k++) {
        const m = PHASE2_MOVES[k];
        const nk = (cpermMove[cBase + m] * N_EPERM + epermMove[eBase + m]) * N_SPERM + spermMove[sBase + m];
        cand.push(nk * 4096 + m * 16 + (d + 1));
      }
    }
    const candArr = Float64Array.from(cand);
    candArr.sort();
    const fresh = [];
    let prevKey = -1;
    for (let i = 0; i < candArr.length; i++) {
      const key = Math.floor(candArr[i] / 4096);
      if (key === prevKey) continue;
      prevKey = key;
      fresh.push(candArr[i]);
    }
    const freshArr = Float64Array.from(fresh);
    const merged = new Float64Array(visited.length + freshArr.length);
    const added = [];
    let a = 0;
    let b = 0;
    let w = 0;
    while (a < visited.length && b < freshArr.length) {
      const ka = Math.floor(visited[a] / 4096);
      const kb = Math.floor(freshArr[b] / 4096);
      if (ka < kb) merged[w++] = visited[a++];
      else if (kb < ka) { merged[w++] = freshArr[b]; added.push(freshArr[b]); b++; }
      else { merged[w++] = visited[a++]; b++; }
    }
    while (a < visited.length) merged[w++] = visited[a++];
    while (b < freshArr.length) { merged[w++] = freshArr[b]; added.push(freshArr[b]); b++; }
    visited = merged.subarray(0, w);
    frontier = Float64Array.from(added);
  }
  return visited;
}
const meetTable = buildMeetTable();

function meetLookup(key) {
  const target = key * 4096;
  let lo = 0;
  let hi = meetTable.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const p = meetTable[mid];
    if (p < target) lo = mid + 1;
    else if (p >= target + 4096) hi = mid - 1;
    else return p;
  }
  return -1;
}
function meetMoves(cperm, eperm, sperm) {
  const moves = [];
  let c = cperm;
  let e = eperm;
  let s = sperm;
  for (;;) {
    const p = meetLookup((c * N_EPERM + e) * N_SPERM + s);
    if (p % 16 === 0) break;
    const inv = invertMove(Math.floor((p % 4096) / 16));
    moves.push(inv);
    c = cpermMove[c * 18 + inv];
    e = epermMove[e * 18 + inv];
    s = spermMove[s * 18 + inv];
  }
  return moves;
}

// Merge adjacent same-face moves (combining quarter turns,
// dropping cancellations). Never lengthens a solution; applied
// to candidates whose phase-2 part came from the meet table,
// whose first move may share the phase-1 last move's face.
function mergeMoves(moves) {
  const stack = [];
  for (const m of moves) {
    let cur = m;
    while (stack.length && moveFace(stack[stack.length - 1]) === moveFace(cur)) {
      const top = stack.pop();
      const r = ((top % 3) + 1 + (cur % 3) + 1) % 4;
      if (r === 0) { cur = -1; break; }
      cur = moveFace(top) * 3 + (r - 1);
    }
    if (cur >= 0) stack.push(cur);
  }
  return stack;
}

// Combined transition tables for the phase-1 inner loop: one
// lookup yields the child's slice and twist (or flip) together.
// STtrans[(slice * N_TWIST + twist) * 18 + m] = slice' | twist' << 9
// SFtrans[(slice * N_FLIP + flip) * 18 + m]   = slice' | flip' << 9
function buildSTtrans() {
  const table = new Int32Array(N_SLICE * N_TWIST * 18);
  for (let s = 0; s < N_SLICE; s++) {
    for (let t = 0; t < N_TWIST; t++) {
      const base = (s * N_TWIST + t) * 18;
      const sBase = s * 18;
      const tBase = t * 18;
      for (let m = 0; m < 18; m++) table[base + m] = sliceMove[sBase + m] | (twistMove[tBase + m] << 9);
    }
  }
  return table;
}
function buildSFtrans() {
  const table = new Int32Array(N_SLICE * N_FLIP * 18);
  for (let s = 0; s < N_SLICE; s++) {
    for (let f = 0; f < N_FLIP; f++) {
      const base = (s * N_FLIP + f) * 18;
      const sBase = s * 18;
      const fBase = f * 18;
      for (let m = 0; m < 18; m++) table[base + m] = sliceMove[sBase + m] | (flipMove[fBase + m] << 9);
    }
  }
  return table;
}
const STtrans = buildSTtrans();
const SFtrans = buildSFtrans();


// ---------------------------------------------------------------------
// The search. One Search object owns the incumbent (best solution so
// far, shared across views) and a node budget for the current view.
// ---------------------------------------------------------------------

class Search {
  constructor() {
    this.best = Infinity;
    this.bestMoves = null;
    this.nodes = 0;
  }

  // Search one view (a cube state) for a solution shorter than the
  // incumbent, spending at most `budget` nodes. Phase 1 is
  // enumerated by increasing exact length, trying an optimal
  // phase-2 completion at each subgroup endpoint; shallow mode
  // stops at length 12 (the subgroup is never farther than that),
  // deep mode continues past 12, where endpoints with a short
  // phase 2 can still beat the incumbent. Returns true when the
  // mode's search space was exhausted, i.e. it holds no solution
  // shorter than the incumbent.
  runView(state, budget, deep, skipShallow) {
    const twistMoveL = twistMove;
    const flipMoveL = flipMove;
    const sliceMoveL = sliceMove;
    const cpermMoveL = cpermMove;
    const cperm6MoveL = cperm6Move;
    const cperm6SliceL = cperm6SliceDist;
    const twistFlipL = twistFlipDist;
    const cornerAllL = cornerAllDist;
    const epermMoveL = epermMove;
    const spermMoveL = spermMove;
    const sliceTwistL = sliceTwistDist;
    const sliceFlipL = sliceFlipDist;
    const cornerSliceL = cornerSliceDist;
    const edgeSliceL = edgeSliceDist;
    const next1L = NEXT1;
    const next2L = NEXT2;
    const isPhase2L = IS_PHASE2;

    const path = new Int32Array(64);
    const candStack = [];
    for (let d = 0; d < 40; d++) candStack.push(new Int32Array(18));
    // Edge permutation along the current phase-1 path in one flat
    // array (12 slots per depth), updated per move so an endpoint's
    // phase-2 coordinates are read off directly instead of
    // replaying the path from the start state.
    const epFlat = new Int32Array(40 * 12);
    const epSrc = MOVES.map((mv) => Int32Array.from(mv.ep));
    const spermScratch = new Int32Array(4);
    const seqScratch = new Int32Array(8);

    let nodes = 0;
    let stop = false;

    const b1 = (twist, flip, slice) => {
      let b = sliceTwistL[slice * N_TWIST + twist];
      const f = sliceFlipL[slice * N_FLIP + flip];
      if (f > b) b = f;
      const t = twistFlipL[twist * N_FLIP + flip];
      if (t > b) b = t;
      return b;
    };
    const b2 = (cperm, eperm, sperm) => {
      const c = cornerSliceL[cperm * N_SPERM + sperm];
      const e = edgeSliceL[eperm * N_SPERM + sperm];
      return c > e ? c : e;
    };

    // Bounded phase-2 dive: find any completion within `remaining`
    // moves, trying children in order of their bound. On success the
    // moves sit in path[d1..] and the total length is in `foundLen`.
    let foundLen = -1;
    const phase2 = (depth, remaining, cperm, eperm, sperm, lastFace) => {
      if (++nodes > budget) {
        stop = true;
        return false;
      }
      if (cperm === 0 && eperm === 0 && sperm === 0) {
        foundLen = depth;
        return true;
      }
      if (remaining === 0) return false;
      if (b2(cperm, eperm, sperm) > remaining) return false;
      const next = next2L[lastFace];
      const buf = candStack[depth];
      let n = 0;
      const cBase = cperm * 18;
      const eBase = eperm * 18;
      const sBase = sperm * 18;
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const c2 = cpermMoveL[cBase + m];
        const e2 = epermMoveL[eBase + m];
        const s2 = spermMoveL[sBase + m];
        const bb = b2(c2, e2, s2);
        if (bb > remaining - 1) continue;
        buf[n++] = bb * 32 + m;
      }
      // insertion sort of packed keys (bound, then move): deterministic
      for (let i = 1; i < n; i++) {
        const v = buf[i];
        let j = i - 1;
        while (j >= 0 && buf[j] > v) {
          buf[j + 1] = buf[j];
          j--;
        }
        buf[j + 1] = v;
      }
      for (let i = 0; i < n; i++) {
        const m = buf[i] & 31;
        path[depth] = m;
        if (phase2(depth + 1, remaining - 1, cpermMoveL[cBase + m], epermMoveL[eBase + m], spermMoveL[sBase + m], (m / 3) | 0)) return true;
        if (stop) return false;
      }
      return false;
    };

    const startPhase2 = (d1, cperm) => {
      const epOff = d1 * 12;
      const eperm = permCoord(epFlat.subarray(epOff, epOff + 8), 8);
      for (let i = 0; i < 4; i++) spermScratch[i] = epFlat[epOff + 8 + i] - 8;
      const sperm = permCoord(spermScratch, 4);
      // Only a completion that beats the incumbent is worth diving
      // for; before any incumbent exists, cap the total at 30 (a
      // phase 1 of at most 12 plus a phase 2 of at most 18 always
      // fits, so some endpoint passes).
      const cap = this.best === Infinity ? 30 : this.best - 1;
      const limit = cap - d1;
      if (limit < 0 || b2(cperm, eperm, sperm) > limit) return;
      const lastFace = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
      // The meet table gives the exact phase-2 length whenever it
      // is at most MEET_DEPTH (one extra step covers MEET_DEPTH +
      // 1), so most good endpoints never pay for a dive. A
      // candidate is merged at the phase junction before it is
      // measured, since a meet-table completion may start with
      // the phase-1 last move's face.
      const recordCandidate = (moves2) => {
        const full = Array.from(path.subarray(0, d1));
        for (const m of moves2) full.push(m);
        const merged = mergeMoves(full);
        if (merged.length < this.best) {
          this.best = merged.length;
          this.bestMoves = merged;
        }
      };
      const mp = meetLookup((cperm * N_EPERM + eperm) * N_SPERM + sperm);
      if (mp >= 0) {
        nodes++;
        if ((mp % 16) <= limit) recordCandidate(meetMoves(cperm, eperm, sperm));
        return;
      }
      if (limit >= MEET_DEPTH + 1) {
        const cBase2 = cperm * 18;
        const eBase2 = eperm * 18;
        const sBase2 = sperm * 18;
        for (let k = 0; k < PHASE2_MOVES.length; k++) {
          const m = PHASE2_MOVES[k];
          const cp = meetLookup((cpermMove[cBase2 + m] * N_EPERM + epermMove[eBase2 + m]) * N_SPERM + spermMove[sBase2 + m]);
          if (cp >= 0 && (cp % 16) === MEET_DEPTH) {
            nodes++;
            const moves2 = [m];
            for (const mm of meetMoves(cpermMove[cBase2 + m], epermMove[eBase2 + m], spermMove[sBase2 + m])) moves2.push(mm);
            recordCandidate(moves2);
            return;
          }
        }
      }
      // A subgroup state's phase-2 distance depends only on its
      // coordinates and the last face turned, so dive results are
      // cached across views and cubes: a cached entry either
      // proves the state needs more than some moves, or holds a
      // solution.
      const key = ((cperm * N_EPERM + eperm) * N_SPERM + sperm) * 7 + lastFace;
      const hit = phase2Cache.get(key);
      if (hit !== undefined) {
        nodes++; // a cache hit still costs a node of budget
        if (hit.moves !== null && hit.moves.length <= limit) {
          recordCandidate(hit.moves);
          return;
        }
        if (hit.lb > limit) return;
      }
      // Iterative deepening on the phase-2 length: dive with the
      // bound at the pruning-table lower bound, then one move more,
      // and so on. The first dive that succeeds therefore holds the
      // shortest phase-2 completion of this endpoint, not just any
      // completion inside the limit, so the incumbent tightens as
      // far as this endpoint allows and the cache entry below is an
      // exact distance rather than an upper bound mistaken for one.
      foundLen = -1;
      let solved2 = false;
      const diveLo = Math.max(b2(cperm, eperm, sperm), MEET_DEPTH + 2, hit !== undefined ? hit.lb : 0);
      for (let lim = diveLo; lim <= limit && !stop; lim++) {
        if (phase2(d1, lim, cperm, eperm, sperm, lastFace)) {
          solved2 = true;
          break;
        }
        phase2Cache.set(key, { lb: lim + 1, moves: hit !== undefined ? hit.moves : null });
      }
      if (solved2) {
        const moves = Array.from(path.subarray(d1, foundLen));
        phase2Cache.set(key, { lb: moves.length, moves });
        this.best = foundLen;
        this.bestMoves = Array.from(path.subarray(0, foundLen));
      } else if (!stop) {
        const prev = hit !== undefined ? hit.lb : 0;
        if (limit + 1 > prev) phase2Cache.set(key, { lb: limit + 1, moves: hit !== undefined ? hit.moves : null });
      }
    };

    // Phase 1 by increasing exact length: for each d1, enumerate the
    // phase-1 paths of that length that reach the subgroup, trying a
    // phase-2 completion at each endpoint. Children are tried in
    // order of their bound so promising endpoints surface early and
    // the incumbent (hence the pruning) tightens as the walk goes.
    const phase1 = (depth, remaining, twist, flip, slice, cperm, cperm6, lastFace) => {
      if (++nodes > budget) {
        stop = true;
        return;
      }
      if (remaining === 0) {
        if (twist === 0 && flip === 0 && slice === 0) {
          // Skip endpoints whose last move is a phase-2 move: the
          // same subgroup state is reached with a shorter phase 1.
          if (depth === 0 || !isPhase2L[path[depth - 1]]) startPhase2(depth, cperm);
        }
        return;
      }
      const b = b1(twist, flip, slice);
      if (b > remaining) return;
      let bound = b;
      const ca = cornerAllL[cperm];
      if (ca > bound) bound = ca;
      const c6 = cperm6SliceL[cperm6 * N_SLICE + slice];
      if (c6 > bound) bound = c6;
      if (depth + bound >= this.best) return;
      const next = next1L[lastFace];
      const buf = candStack[depth];
      let n = 0;
      const epOff = depth * 12;
      const stBase = (slice * N_TWIST + twist) * 18;
      const sfBase = (slice * N_FLIP + flip) * 18;
      const cBase = cperm * 18;
      const c6Base = cperm6 * 18;
      for (let k = 0; k < next.length; k++) {
        const m = next[k];
        const st = STtrans[stBase + m];
        const s2 = st & 511;
        const t2 = st >> 9;
        let bb = sliceTwistL[s2 * N_TWIST + t2];
        if (bb > remaining - 1) continue;
        const sf = SFtrans[sfBase + m];
        const f2 = sf >> 9;
        const sfb = sliceFlipL[s2 * N_FLIP + f2];
        if (sfb > bb) bb = sfb;
        if (bb > remaining - 1) continue;
        const tf = twistFlipL[t2 * N_FLIP + f2];
        if (tf > bb) bb = tf;
        if (bb > remaining - 1) continue;
        const c2 = cpermMoveL[cBase + m];
        let key = bb;
        const ca2 = cornerAllL[c2];
        if (ca2 > key) key = ca2;
        const c62 = cperm6SliceL[cperm6MoveL[c6Base + m] * N_SLICE + s2];
        if (c62 > key) key = c62;
        if (depth + 1 + key >= this.best) continue;
        buf[n++] = key * 1024 + cornerDist2[c2] * 32 + m;
      }
      for (let i = 1; i < n; i++) {
        const v = buf[i];
        let j = i - 1;
        while (j >= 0 && buf[j] > v) {
          buf[j + 1] = buf[j];
          j--;
        }
        buf[j + 1] = v;
      }
      for (let i = 0; i < n; i++) {
        const m = buf[i] & 31;
        const src = epSrc[m];
        for (let j = 0; j < 12; j++) epFlat[epOff + 12 + j] = epFlat[epOff + src[j]];
        path[depth] = m;
        const st = STtrans[stBase + m];
        const sf = SFtrans[sfBase + m];
        phase1(depth + 1, remaining - 1, st >> 9, sf >> 9, st & 511, cpermMoveL[cBase + m], cperm6MoveL[c6Base + m], (m / 3) | 0);
        if (stop) return;
      }
    };

    const twist0 = twistCoord(state);
    const flip0 = flipCoord(state);
    const slice0 = sliceCoord(state);
    const cperm0 = cpermCoord(state);
    const cperm60 = cperm6Coord(state.cp);
    for (let i = 0; i < 12; i++) epFlat[i] = state.ep[i];
    const lb = b1(twist0, flip0, slice0);

    // Exact phase-1 lengths in increasing order. Shallow mode stops
    // at 12; deep mode continues past 12 (skipping the shallow
    // lengths when the caller already exhausted them for this
    // view). The pass ends when d1 reaches the incumbent or the
    // budget runs out; with no incumbent yet it widens past 24
    // only if a cube ever needs it, which correctness never
    // depends on.
    const d1Start = deep && skipShallow && this.best !== Infinity ? Math.max(13, lb) : lb;
    let d1Max = 24;
    for (let d1 = d1Start; !stop; d1++) {
      if (this.best !== Infinity && d1 >= this.best) break;
      if (!deep && this.best !== Infinity && d1 > 12) break;
      if (this.best === Infinity && d1 > d1Max) {
        if (d1Max >= 30) break;
        d1Max += 2;
      }
      phase1(0, d1, twist0, flip0, slice0, cperm0, cperm60, 6);
    }
    this.nodes = nodes;
    return !stop;
  }
}

// The six views of a cube, each as {state, unmap}: unmap turns a
// solution of the view's state back into a solution of the original.
// Three choices of which axis plays the U/D role, each with its
// inverse.
function viewsOf(state) {
  const inv = invertState(state);
  const rx = conjugateState(state, ROT_X);
  const rz = conjugateState(state, ROT_Z);
  const invertSolution = (moves) => moves.slice().reverse().map(invertMove);
  return [
    { state, unmap: (mv) => mv },
    { state: inv, unmap: invertSolution },
    { state: rx, unmap: (mv) => mv.map((m) => mapMoveThroughRotation(m, 0)) },
    { state: invertState(rx), unmap: (mv) => invertSolution(mv).map((m) => mapMoveThroughRotation(m, 0)) },
    { state: rz, unmap: (mv) => mv.map((m) => mapMoveThroughRotation(m, 2)) },
    { state: invertState(rz), unmap: (mv) => invertSolution(mv).map((m) => mapMoveThroughRotation(m, 2)) },
  ];
}

// ---------------------------------------------------------------------
// Driver. Stage A runs the first four views (identity, inverse,
// and the two rotated views about the x axis) in shallow mode,
// round-robin across cubes so no cube starves, securing a solution
// for every cube. Stage B spends the remaining budget on deep runs
// (exact phase-1 lengths past 12) concentrated on the longest
// solutions, which have the most room for a deep endpoint to beat;
// its view cycle covers the remaining two views as well. Every run
// is a single view run with its own budget (no chunked restarts),
// and the whole allocation is a deterministic function of the
// input set: budgets are counted in nodes, never in time.
// ---------------------------------------------------------------------

const SHALLOW_VIEW_NODES = 1600000; // per shallow view run
const DEEP_VIEW_NODES = 6000000; // per deep view run
const STAGE_A_BUDGET = 22000000; // shallow stage across the set
const TOTAL_NODE_BUDGET = 34000000; // across the whole set
const TARGET_MOVES = 14; // at or under this, no cube can score more

function solveSet(states) {
  const jobs = states.map((state) => {
    const search = new Search();
    return {
      state,
      views: viewsOf(state),
      search,
      solution: null,
      shallowDone: new Set(),
      deepDone: new Set(),
      deepRuns: 0, deepStall: 0,
      nodes: 0,
    };
  });
  let spent = 0;

  // The Search incumbent length is shared across views while its
  // moves are view-local, so track improvements by comparing the
  // incumbent length around each view run and unmap on improvement.
  const runOne = (job, viewIndex, budget, deep) => {
    const before = job.search.best;
    const view = job.views[viewIndex];
    const exhausted = job.search.runView(view.state, budget, deep, job.shallowDone.has(viewIndex));
    spent += Math.min(job.search.nodes, budget);
    job.nodes += Math.min(job.search.nodes, budget);
    if (job.search.best < before) {
      job.solution = view.unmap(job.search.bestMoves);
    }
    return exhausted;
  };

  // Stage A: shallow runs over views 0-3, one view round at a time
  // across cubes, rotating the starting cube each round so a
  // budget cut mid-round never starves the same cubes twice.
  // Cubes already at 16 moves sit out the remaining shallow
  // rounds (the deep stage can still improve them).
  let emptyRounds = 0;
  for (let round = 0; (spent < STAGE_A_BUDGET || jobs.some((j) => j.solution === null)) && emptyRounds < 6; round++) {
    const viewIndex = round % 6;
    let anyWork = false;
    for (let k = 0; k < jobs.length; k++) {
      if (spent >= STAGE_A_BUDGET && jobs.every((j) => j.solution !== null)) break;
      const job = jobs[(round + k) % jobs.length];
      if (job.solution !== null && job.solution.length <= 16) continue;
      if (job.shallowDone.has(viewIndex)) continue;
      anyWork = true;
      const exhausted = runOne(job, viewIndex, SHALLOW_VIEW_NODES, false);
      if (exhausted) job.shallowDone.add(viewIndex);
      // A first solution usually appears far inside the budget,
      // but a view can spend its whole budget before reaching an
      // endpoint that completes; escalate the budget until the
      // cube has a solution (a shallow run that exhausts its
      // space always holds one, so this terminates).
      let secureBudget = SHALLOW_VIEW_NODES;
      while (job.solution === null) {
        secureBudget *= 4;
        const ex = runOne(job, viewIndex, secureBudget, false);
        if (ex) job.shallowDone.add(viewIndex);
      }
    }
    emptyRounds = anyWork ? 0 : emptyRounds + 1;
  }

  // Stage B: concentrated deep runs on the longest solutions
  // first, cycling each cube's views from the rotated views
  // onward (views 4 and 5 enter here, with their shallow lengths
  // included in the run).
  while (spent < TOTAL_NODE_BUDGET) {
    let pick = -1;
    let pickScore = -1;
    for (let i = 0; i < jobs.length; i++) {
      const job = jobs[i];
      if (job.solution === null) continue;
      if (job.solution.length <= TARGET_MOVES) continue;
      if (job.deepDone.size >= job.views.length) continue;
      if (job.deepStall >= 1) continue;
      const score = (job.solution.length - 13) / (1 + job.nodes / 2000000);
      if (score > pickScore) {
        pickScore = score;
        pick = i;
      }
    }
    if (pick < 0) break;
    const job = jobs[pick];
    let viewIndex = (2 + job.deepRuns) % job.views.length;
    while (job.deepDone.has(viewIndex)) viewIndex = (viewIndex + 1) % job.views.length;
    const budget = Math.min(DEEP_VIEW_NODES, TOTAL_NODE_BUDGET - spent);
    const lenBefore = job.solution.length;
    const exhausted = runOne(job, viewIndex, budget, true);
    job.deepRuns++;
    if (job.solution.length < lenBefore) job.deepStall = 0; else job.deepStall++;
    if (exhausted) job.deepDone.add(viewIndex);
  }
  return jobs.map((job) => job.solution);
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  const states = ids.map((id) => parseFacelets(readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8')));
  const solutions = solveSet(states);
  ids.forEach((id, i) => {
    const moves = solutions[i];
    // Internal consistency guard: never write a solution that does
    // not actually solve its cube.
    const check = cloneState(states[i]);
    for (const m of moves) applyMoveInPlace(check, MOVES[m]);
    if (!isSolved(check)) throw new Error(`internal error: solution for ${id} does not solve its cube`);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  });
}

main();
