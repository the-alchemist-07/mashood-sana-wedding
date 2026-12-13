// Face + metadata indexer for the wedding gallery.
// Runs in GitHub Actions (see .github/workflows/index.yml). For every photo in
// data/photos.json it downloads a resized copy from Google Drive, records the
// aspect ratio and an average colour, and stores 128-d face descriptors so the
// website can match a visitor's selfie entirely in the browser.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import * as tf from '@tensorflow/tfjs-node';
import * as faceapi from '@vladmandic/face-api';

const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const PHOTOS = path.join(ROOT, 'data/photos.json');
const OUT = path.join(ROOT, 'data/index.json');
const CONTACT = process.env.CONTACT === 'true' ? path.join(ROOT, 'contact/thumbs') : null;
const SIZE = Number(process.env.SIZE || 1600);
const LIMIT = Number(process.env.LIMIT || 0);
const Q = 290; // descriptor quantisation scale (int8)

const photos = JSON.parse(fs.readFileSync(PHOTOS, 'utf8')).photos;
let index = { v: 1, q: Q, items: {} };
if (fs.existsSync(OUT)) {
  try { index = JSON.parse(fs.readFileSync(OUT, 'utf8')); } catch { /* start fresh */ }
}
index.q = Q;
if (CONTACT) fs.mkdirSync(CONTACT, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const urls = (id) => [
  `https://lh3.googleusercontent.com/d/${id}=w${SIZE}-h${SIZE}`,
  `https://drive.google.com/thumbnail?id=${id}&sz=w${SIZE}`,
];

async function download(id) {
  let last;
  for (let attempt = 0; attempt < 6; attempt++) {
    for (const u of urls(id)) {
      try {
        const res = await fetch(u, { redirect: 'follow', headers: { 'User-Agent': 'Mozilla/5.0 wedding-indexer' } });
        const type = res.headers.get('content-type') || '';
        if (res.ok && type.startsWith('image/')) return Buffer.from(await res.arrayBuffer());
        last = new Error(`${res.status} ${type} ${u}`);
      } catch (e) { last = e; }
    }
    await sleep(1500 * 2 ** attempt);
  }
  throw last;
}

function quant(desc) {
  const b = Buffer.alloc(desc.length);
  for (let i = 0; i < desc.length; i++) b.writeInt8(Math.max(-127, Math.min(127, Math.round(desc[i] * Q))), i);
  return b.toString('base64');
}

function hex(rgb) {
  return '#' + rgb.map((v) => Math.round(v).toString(16).padStart(2, '0')).join('');
}

async function processOne(id, buf, ordinal) {
  const img = tf.node.decodeImage(buf, 3);
  try {
    const [h, w] = img.shape;
    const mean = tf.tidy(() => img.mean([0, 1]).arraySync());
    const dets = await faceapi
      .detectAllFaces(img, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.35, maxResults: 80 }))
      .withFaceLandmarks()
      .withFaceDescriptors();
    const faces = [];
    for (const d of dets) {
      const b = d.detection.box;
      if (b.width < 22 || b.height < 22) continue; // too small for a reliable descriptor
      faces.push([
        Math.round((b.x / w) * 1000), Math.round((b.y / h) * 1000),
        Math.round((b.width / w) * 1000), Math.round((b.height / h) * 1000),
        Math.round(d.detection.score * 100), quant(d.descriptor),
      ]);
    }
    if (CONTACT) {
      const th = 220;
      const tw = Math.round((w / h) * th);
      const small = tf.tidy(() => tf.image.resizeBilinear(img, [th, tw]).toInt());
      const jpg = await tf.node.encodeJpeg(small, 'rgb', 82);
      small.dispose();
      fs.writeFileSync(path.join(CONTACT, `${String(ordinal).padStart(4, '0')}_${id}.jpg`), jpg);
    }
    return { w, h, c: hex(mean), f: faces };
  } finally {
    img.dispose();
  }
}

// index.json is the resumable master copy; the site loads two lighter files:
// meta.json (size + colour, needed for layout) and faces.json (lazy, Find Me only).
function save() {
  fs.writeFileSync(OUT, JSON.stringify(index));
  const meta = {}, faces = {};
  for (const [id, it] of Object.entries(index.items)) {
    // [width, height, colour, face count, tallest face (per-mille of photo height)]
    meta[id] = [it.w, it.h, it.c, it.f.length, it.f.reduce((m, f) => Math.max(m, f[3]), 0)];
    if (it.f.length) faces[id] = it.f;
  }
  fs.writeFileSync(path.join(ROOT, 'data/meta.json'), JSON.stringify(meta));
  fs.writeFileSync(path.join(ROOT, 'data/faces.json'), JSON.stringify({ v: 1, q: index.q, faces }));
}

async function main() {
  const modelDir = path.join(path.dirname(require.resolve('@vladmandic/face-api/package.json')), 'model');
  await faceapi.nets.ssdMobilenetv1.loadFromDisk(modelDir);
  await faceapi.nets.faceLandmark68Net.loadFromDisk(modelDir);
  await faceapi.nets.faceRecognitionNet.loadFromDisk(modelDir);
  console.log('models loaded, backend', tf.getBackend());

  const todo = photos
    .map((p, i) => ({ id: p[0], i }))
    .filter((p) => CONTACT || !index.items[p.id]);
  const work = LIMIT ? todo.slice(0, LIMIT) : todo;
  console.log(`photos ${photos.length}, to process ${work.length}`);

  // Prefetch downloads with limited concurrency while detection runs serially.
  const CONC = 6;
  const pending = new Map();
  let next = 0;
  const kick = () => {
    while (next < work.length && pending.size < CONC) {
      const p = work[next++];
      pending.set(p.id, download(p.id).then((b) => ({ ok: b }), (e) => ({ err: e })));
    }
  };
  kick();
  let done = 0, failed = 0, faces = 0;
  const t0 = Date.now();
  for (const p of work) {
    const r = await pending.get(p.id);
    pending.delete(p.id);
    kick();
    if (r.err) { failed++; console.warn('download failed', p.id, String(r.err)); continue; }
    try {
      const item = await processOne(p.id, r.ok, p.i);
      index.items[p.id] = item;
      faces += item.f.length;
    } catch (e) { failed++; console.warn('process failed', p.id, String(e)); }
    done++;
    if (done % 25 === 0) {
      save();
      const rate = done / ((Date.now() - t0) / 1000);
      console.log(`${done}/${work.length}  faces=${faces}  failed=${failed}  ${rate.toFixed(2)}/s`);
    }
  }
  save();
  const summary = `processed=${done} failed=${failed} faces=${faces} indexed=${Object.keys(index.items).length}/${photos.length}`;
  console.log(summary);
  fs.writeFileSync(path.join(ROOT, 'data/index-status.txt'), summary + '\n' + new Date().toISOString() + '\n');
}

main().catch((e) => { console.error(e); save(); process.exit(1); });
