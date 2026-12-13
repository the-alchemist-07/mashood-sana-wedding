/* Find Me — match a visitor's selfie against the precomputed face index.
   Everything runs in the browser: the selfie never leaves the device. */

const FACEAPI = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/dist/face-api.esm.js';
const MODELS = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/model';
const DEFAULT_T = 0.5;

const $ = (s) => document.querySelector(s);
let ctx = null; // { photos, onResult, onShow, lockScroll }
let faceapi = null;
let ready = null; // promise: models + index
let index = null; // [{ id, d: Float32Array(n*128), n }]
let stream = null, liveTimer = null;
const queries = []; // Float32Array(128)[]
let threshold = DEFAULT_T;
let lastMatches = null;

const el = {};
function bind() {
  Object.assign(el, {
    fm: $('#fm'), arch: $('#fmArch'), video: $('#fmVideo'), canvas: $('#fmCanvas'),
    step: $('#fmStep'), title: $('#fmTitle'), msg: $('#fmMsg'), meter: $('#fmMeter'),
    tune: $('#fmTune'), strict: $('#fmStrict'), actions: $('#fmActions'), thumbs: $('#fmThumbs'),
    file: $('#fmFile'), close: $('#fmClose'),
  });
  el.close.onclick = close;
  el.fm.addEventListener('click', (e) => { if (e.target === el.fm) close(); });
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && !el.fm.hidden) close(); });
  el.strict.addEventListener('input', () => {
    // slider runs "more photos" (loose) -> "more precise" (strict)
    threshold = 1 - Number(el.strict.value);
    if (queries.length) showResult(match());
  });
}

export function init(c) {
  ctx = c;
  bind();
}

function meter(v) {
  el.meter.hidden = v == null;
  el.meter.style.setProperty('--m', v ?? 0);
}

function setText(step, title, msg) {
  el.step.textContent = step;
  el.title.innerHTML = title;
  el.msg.textContent = msg;
}

function actions(list) {
  el.actions.innerHTML = '';
  for (const a of list) {
    if (a.upload) {
      const l = document.createElement('label');
      l.className = 'btn btn--ghost';
      l.textContent = a.label;
      l.htmlFor = 'fmFileInput';
      const inp = document.createElement('input');
      inp.type = 'file'; inp.accept = 'image/*'; inp.id = 'fmFileInput'; inp.hidden = true;
      inp.onchange = () => inp.files[0] && fromFile(inp.files[0]);
      l.append(inp);
      el.actions.append(l);
      continue;
    }
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'btn ' + (a.solid ? 'btn--solid' : 'btn--ghost');
    b.textContent = a.label;
    b.onclick = a.do;
    el.actions.append(b);
  }
}

/* ---------------------------------------------------------- data + models */
function prepare() {
  if (ready) return ready;
  let loaded = 0;
  const bump = () => { loaded++; if (!el.meter.hidden) meter(0.15 + (loaded / 5) * 0.85); };
  ready = (async () => {
    const idxP = fetch('data/faces.json').then((r) => (r.ok ? r.json() : null)).catch(() => null).then((j) => { bump(); return j; });
    faceapi = await import(FACEAPI);
    bump();
    try { await faceapi.tf.setBackend('webgl'); } catch { await faceapi.tf.setBackend('cpu'); }
    await faceapi.tf.ready();
    await Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(MODELS).then(bump),
      faceapi.nets.ssdMobilenetv1.loadFromUri(MODELS),
      faceapi.nets.faceLandmark68Net.loadFromUri(MODELS),
      faceapi.nets.faceRecognitionNet.loadFromUri(MODELS).then(bump),
    ]);
    bump();
    const j = await idxP;
    if (!j?.faces) throw new Error('no-index');
    const q = j.q || 290;
    index = [];
    for (const [id, faces] of Object.entries(j.faces)) {
      const d = new Float32Array(faces.length * 128);
      faces.forEach((f, k) => {
        const bin = atob(f[5]);
        for (let i = 0; i < 128; i++) {
          let v = bin.charCodeAt(i);
          if (v > 127) v -= 256;
          d[k * 128 + i] = v / q;
        }
      });
      index.push({ id, d, n: faces.length });
    }
  })();
  ready.catch(() => { ready = null; });
  return ready;
}

/* ------------------------------------------------------------- matching */
function match() {
  const out = new Map();
  for (const it of index) {
    let best = Infinity;
    for (let k = 0; k < it.n; k++) {
      const o = k * 128;
      for (const q of queries) {
        let s = 0;
        for (let i = 0; i < 128; i++) { const t = it.d[o + i] - q[i]; s += t * t; }
        if (s < best) best = s;
      }
    }
    const dist = Math.sqrt(best);
    if (dist < threshold) out.set(it.id, +dist.toFixed(3));
  }
  return out;
}

/* --------------------------------------------------------------- camera */
async function startCamera() {
  stopCamera();
  el.arch.classList.remove('is-captured', 'is-scanning', 'is-face');
  setText('Step 1 of 2', 'Look into the <em>arch</em>', 'Centre your face in the oval, in good light. Remove sunglasses if you can.');
  actions([{ label: 'Starting camera…', do: () => {} }]);
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false });
  } catch (e) {
    setText('Camera unavailable', 'No camera? <em>No problem.</em>', 'We could not open your camera. You can upload a clear photo of yourself instead.');
    actions([{ label: 'Upload a photo', upload: true, solid: true }, { label: 'Try again', do: startCamera }]);
    return;
  }
  el.video.srcObject = stream;
  await el.video.play().catch(() => {});
  el.arch.classList.add('is-live');
  actions([{ label: 'Capture', solid: true, do: capture }, { label: 'Upload instead', upload: true }]);
  prepare().catch(() => {});
  // live guidance with the tiny detector once models are in
  const loop = async () => {
    if (!stream) return;
    try {
      if (faceapi?.nets.tinyFaceDetector.isLoaded && el.video.readyState >= 2) {
        const d = await faceapi.detectSingleFace(el.video, new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.5 }));
        const ok = d && d.box.height / el.video.videoHeight > 0.2;
        el.arch.classList.toggle('is-face', !!ok);
        if (d && !ok) el.msg.textContent = 'Move a little closer.';
        else if (ok) el.msg.textContent = 'Perfect — hold still and tap capture.';
      }
    } catch { /* ignore frame errors */ }
    liveTimer = setTimeout(loop, 260);
  };
  loop();
}

function stopCamera() {
  clearTimeout(liveTimer);
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  el.arch?.classList.remove('is-live', 'is-face');
}

function capture() {
  const v = el.video;
  if (!v.videoWidth) return;
  const c = el.canvas;
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  c.style.transform = 'scaleX(-1)';
  stopCamera();
  analyse(c);
}

function fromFile(file) {
  stopCamera();
  const img = new Image();
  img.onload = () => {
    const c = el.canvas;
    const s = Math.min(1, 1400 / Math.max(img.width, img.height));
    c.width = Math.round(img.width * s); c.height = Math.round(img.height * s);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    c.style.transform = 'none';
    URL.revokeObjectURL(img.src);
    analyse(c);
  };
  img.onerror = () => { el.msg.textContent = 'That file could not be read. Try a JPG or PNG photo.'; };
  img.src = URL.createObjectURL(file);
}

async function analyse(canvas) {
  el.arch.classList.add('is-captured', 'is-scanning');
  setText('Step 2 of 2', 'Searching every <em>moment</em>…', `Looking through ${ctx.photos.length.toLocaleString()} photos from both days.`);
  actions([]);
  meter(0.1);
  try {
    await prepare();
  } catch (e) {
    el.arch.classList.remove('is-scanning');
    meter(null);
    const noIndex = String(e?.message) === 'no-index';
    setText('Almost there', noIndex ? 'The album is still being <em>prepared</em>' : 'Something went <em>wrong</em>',
      noIndex ? 'Face search will be ready shortly. Please check back in a little while.' : 'We could not load face search. Check your connection and try again.');
    actions([{ label: 'Try again', solid: true, do: () => analyse(canvas) }]);
    return;
  }
  meter(1);
  const dets = await faceapi
    .detectAllFaces(canvas, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 }))
    .withFaceLandmarks()
    .withFaceDescriptors();
  // the biggest, most confident face is "you"
  const best = dets.sort((a, b) => b.detection.box.area * b.detection.score - a.detection.box.area * a.detection.score)[0];
  await new Promise((r) => setTimeout(r, 700)); // let the scan breathe
  el.arch.classList.remove('is-scanning');
  meter(null);
  if (!best || best.detection.box.height < 60) {
    setText('Try once more', "We couldn't see your <em>face</em>", 'Face the camera straight on, in brighter light, and fill more of the frame.');
    actions([{ label: 'Retake', solid: true, do: startCamera }, { label: 'Upload a photo', upload: true }]);
    return;
  }
  queries.push(best.descriptor);
  addThumb(canvas, best.detection.box);
  showResult(match());
}

function addThumb(canvas, b) {
  const t = document.createElement('canvas');
  const s = 96;
  t.width = s; t.height = s;
  const m = b.width * 0.35;
  const g = t.getContext('2d');
  if (canvas.style.transform.includes('-1')) { g.translate(s, 0); g.scale(-1, 1); }
  g.drawImage(canvas, b.x - m, b.y - m, b.width + 2 * m, b.height + 2 * m, 0, 0, s, s);
  const im = new Image();
  im.src = t.toDataURL('image/jpeg', 0.8);
  im.alt = 'Your selfie';
  el.thumbs.append(im);
}

function showResult(map) {
  lastMatches = map;
  const n = map.size;
  el.tune.hidden = false;
  ctx.onResult(map);
  if (n) {
    setText('Found you', `You're in <em>${n.toLocaleString()}</em> photo${n === 1 ? '' : 's'}`,
      queries.length < 3 ? 'Add another selfie from a different angle to catch even more of your moments.' : 'Use the slider to fine-tune the matches.');
    actions([
      { label: 'Show my photos', solid: true, do: () => { close(); ctx.onShow(); } },
      ...(queries.length < 4 ? [{ label: 'Add another selfie', do: startCamera }] : []),
    ]);
  } else {
    setText('No matches yet', "We couldn't find <em>you</em>", 'Try a clearer selfie, or slide towards "More photos" to loosen the match.');
    actions([{ label: 'Retake', solid: true, do: startCamera }, { label: 'Upload a photo', upload: true }]);
  }
}

/* --------------------------------------------------------------- open/close */
export function open(mode = 'intro') {
  el.fm.hidden = false;
  ctx.lockScroll(true);
  requestAnimationFrame(() => el.fm.classList.add('is-open'));
  prepare().catch(() => {});
  if (mode === 'refine' && queries.length && index) { showResult(match()); return; }
  if (mode === 'refine' && !queries.length) {
    setText('Find me', 'Your <em>moments</em>', 'Take a new selfie to refresh or improve your matches.');
    el.tune.hidden = true;
    actions([{ label: 'Open camera', solid: true, do: startCamera }, { label: 'Upload a photo', upload: true }]);
    return;
  }
  if (!queries.length) {
    el.thumbs.innerHTML = '';
    el.arch.classList.remove('is-captured');
    el.tune.hidden = true;
    setText('Find me', "Let's find <em>your</em> moments", 'Look straight at the camera in good light. Your selfie stays on this device — nothing is uploaded or stored.');
    const hasCam = !!navigator.mediaDevices?.getUserMedia;
    actions(hasCam
      ? [{ label: 'Open camera', solid: true, do: startCamera }, { label: 'Upload a photo', upload: true }]
      : [{ label: 'Upload a photo', upload: true, solid: true }]);
  } else if (lastMatches) showResult(lastMatches);
}

export function close() {
  stopCamera();
  el.fm.classList.remove('is-open');
  setTimeout(() => { el.fm.hidden = true; }, 450);
  ctx.lockScroll(false);
}
