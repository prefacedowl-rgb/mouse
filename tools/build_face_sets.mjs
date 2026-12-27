// Developer tool: turns the drawing code in design/Main.dc.html into
// assets/face_sets/<set>/face.json. Run from the project folder:
//   node tools/build_face_sets.mjs
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';

const html = readFileSync('design/Main.dc.html', 'utf8');
const code = html.slice(html.indexOf('const INK ='), html.indexOf('const P = (id'));
const art = new Function(code + '; return { COL, NAMES, STYLES, HALF, eye, ear, brow, lips };')();

const TINT = '#C010C0'; // stand-in for "the part's own colour"
const MOUTHS = { A: 'M', B: 'S', C: 'E', D: 'AA', E: 'O', F: 'OO', G: 'F', H: 'L', X: 'rest' };
const paint = c => (c === 'none' ? null : c === TINT ? 'tint' : c);
const layer = l => {
  if (l.t) { const m = /translate\((\S+) (\S+)\)/.exec(l.t); var move = [Number(m[1]), Number(m[2])]; }
  return { d: l.d, fill: paint(l.f), stroke: paint(l.s), width: l.w, opacity: l.o, ...(move ? { move } : {}) };
};
// With a shadow asked for, the first layer is the shadow, unless the art has none.
const withShadow = make => {
  const plain = make(0).map(layer), shaded = make(1).map(layer);
  const s = shaded.length > plain.length ? shaded[0] : null;
  return { shadow: s && { d: s.d, stroke_width: s.stroke ? s.width : 0 }, layers: plain };
};

for (const st of art.STYLES) {
  const big = st === 'toon', top = big ? -54 : -46, height = big ? 108 : 92;
  const eye = withShadow(k => art.eye(st, TINT, 0, [0, 0], k));
  // How far each eye layer follows the gaze: iris, pupil, then highlight.
  const follow = st === 'ink' ? [[1.25, 1], [1, 1]] : [[1.25, 1], [1.4, 1], [1, 1]];
  const first = st === 'clay' ? 2 : 1;
  follow.forEach((g, i) => { eye.layers[first + i].gaze = g; });
  // Layers after the highlight sit on top of the eyelid.
  eye.layers.slice(first + follow.length).forEach(l => { l.over_lid = true; });
  const outline = eye.layers[0].d;
  const lash = art.eye(st, TINT, 1, [0, 0], 0).map(layer).find(l => l.d.startsWith('M-31 10'));
  eye.lid = { outline, color: art.COL[st].lid, top, height, open: st === 'ink' ? 0 : 0.15,
    crease: st === 'paper', line: st === 'ink' ? 5 : big ? 7 : 0, lash };
  const part = (kind, body) => ({ half_size: art.HALF[kind], tint: art.COL[st][kind], ...body });
  const mouths = Object.fromEntries(Object.entries(MOUTHS).map(([k, key]) => [k, withShadow(s => art.lips(st, TINT, key, s))]));
  const face = {
    version: 1, name: art.NAMES[st], anchor: [0, 0],
    parts: {
      eye: part('eye', eye), ear: part('ear', withShadow(k => art.ear(st, TINT, k))),
      brow: part('brow', withShadow(k => art.brow(st, TINT, k))), lips: part('lips', { mouths }),
    },
  };
  mkdirSync(`assets/face_sets/${st}`, { recursive: true });
  writeFileSync(`assets/face_sets/${st}/face.json`, JSON.stringify(face, null, 1) + '\n');
  console.log(st, 'eye layers', eye.layers.length, 'mouths', Object.keys(mouths).join(''));
}
