// Draws many meshes of one shader with a single call. Each mesh keeps its own culling, on/off switch and surface values.
import * as THREE from "three";

// glTF pads its packed attributes to 4 bytes. Keeping the padding as an unused component lets each one be copied as a block.
function padded(a) {
  const whole = a.isInterleavedBufferAttribute && a.offset === 0 && a.data.count === a.count && a.data.stride <= 4;
  return whole ? new THREE.BufferAttribute(a.data.array, a.data.stride, a.normalized) : a;
}

const layout = g => Object.keys(g.attributes).sort()
  .map(n => { const a = g.attributes[n]; return `${n} ${a.array.constructor.name} ${a.itemSize} ${a.normalized}`; }).join();

const TOO_SMALL = 2;      // a mesh whose radius is under this many pixels is not drawn: far bolts and valves cost most and show least
// A simpler shape is drawn once it differs from the real one by less than this many pixels. The viewer allows more while the camera moves.
export const LOOSE = 0.5, detail = { loose: LOOSE };
const SLICES = 64;        // depth steps for drawing near things first
const frustum = new THREE.Frustum(), matrix = new THREE.Matrix4(), sphere = new THREE.Sphere(), eye = new THREE.Vector3(), ahead = new THREE.Vector3();

// Chooses what to draw as three.js 0.170 does, but works out each mesh's place once (nothing moves) and skips what is too small to see.
// Shapes come with simpler versions of themselves (see simpler() in compress.mjs), and each mesh gets the simplest that looks the same from here.
class Batch extends THREE.BatchedMesh {
  onBeforeRender(renderer, scene, camera, geometry, material) {
    const info = this._instanceInfo, n = info.length;
    if (!this.places) {   // x, y, z, radius
      this.places = new Float32Array(n * 4); this.depths = new Float32Array(n); this.slices = new Uint8Array(n);
      this.levels = new Uint8Array(n); this.kept = new Uint32Array(n);
      for (let i = 0; i < n; i++) {
        this.getMatrixAt(i, matrix);
        this.getBoundingSphereAt(info[i].geometryIndex, sphere).applyMatrix4(matrix);
        this.places.set([sphere.center.x, sphere.center.y, sphere.center.z, sphere.radius], i * 4);
      }
    }
    const { places, depths, slices, levels, kept } = this, shapes = this._geometryInfo;
    frustum.setFromProjectionMatrix(matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(this.matrixWorld), renderer.coordinateSystem);
    const sides = Float64Array.from(frustum.planes.flatMap(({ normal, constant }) => [normal.x, normal.y, normal.z, constant]));
    matrix.copy(this.matrixWorld).invert();
    eye.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(matrix);
    ahead.set(0, 0, -1).transformDirection(camera.matrixWorld).transformDirection(matrix);
    const flat = camera.isOrthographicCamera;   // the sun's view for shadows
    const height = renderer.getRenderTarget()?.height ?? renderer.domElement.height;
    const pixel = (flat ? 1 : renderer.getPixelRatio()) / (camera.projectionMatrix.elements[5] * height / 2);   // its size in metres, 1 m away
    const smallest = TOO_SMALL * pixel;

    const inSlice = new Uint32Array(SLICES + 1);
    let far = 1, count = 0;
    choose: for (let i = 0; i < n; i++) {
      if (!info[i].visible || !info[i].active) continue;
      const x = places[i * 4], y = places[i * 4 + 1], z = places[i * 4 + 2], r = places[i * 4 + 3];
      const depth = (x - eye.x) * ahead.x + (y - eye.y) * ahead.y + (z - eye.z) * ahead.z;
      if (r < smallest * (flat ? 1 : Math.max(depth, 0))) continue;
      for (let k = 0; k < 24; k += 4) if (sides[k] * x + sides[k + 1] * y + sides[k + 2] * z + sides[k + 3] < -r) continue choose;
      const { details } = shapes[info[i].geometryIndex], error = flat ? 0 : detail.loose * pixel * (depth - r);   // shadows keep every detail: they are drawn once
      let level = 0;
      while (level + 1 < details.length && details[level + 1].error <= error) level++;
      if (!details[level].count) continue;   // nothing of it is wide enough to see
      levels[i] = level; depths[i] = Math.max(depth, 0); kept[count++] = i;
      if (depth > far) far = depth;
    }
    // near to far in SLICES steps; the square root makes the near ones thinner
    for (let j = 0; j < count; j++) {
      const i = kept[j];
      slices[i] = Math.min(SLICES - 1, Math.floor(Math.sqrt(depths[i] / far) * SLICES));
      inSlice[slices[i] + 1]++;
    }
    for (let s = 0; s < SLICES; s++) inSlice[s + 1] += inSlice[s];
    const order = this._indirectTexture.image.data;
    const lines = material.wireframe ? 2 : 1;   // three.js forgets that a wireframe has two indices for each one of the solid mesh
    const bytes = geometry.index.array.BYTES_PER_ELEMENT;
    for (let j = 0; j < count; j++) {
      const i = kept[j], k = inSlice[slices[i]]++, shape = shapes[info[i].geometryIndex].details[levels[i]];
      order[k] = i; this._multiDrawStarts[k] = shape.start * bytes * lines; this._multiDrawCounts[k] = shape.count * lines;
    }
    this._indirectTexture.needsUpdate = true;
    this._multiDrawCount = count;
    this._visibilityChanged = false;
  }
}

// An index holds the real shape and then the simpler ones: [{ start, count, error }], where error (m) is how far each is from the real one.
// The file only says [count, error, count, error...].
function detailsOf(g) {
  const list = g.userData.details ?? [g.index.count, 0], details = [];
  for (let i = 0, start = 0; i < list.length; start += list[i], i += 2) details.push({ start, count: list[i], error: list[i + 1] });
  return details;
}

// Takes the meshes out of the scene and returns [{ batch, meshes }], where instance i of a batch draws meshes[i].
// The meshes' world matrices must be up to date.
export function makeBatches(meshes, materialFor) {
  const kinds = new Map(), known = new Map();   // copies of a part share one geometry, which is stored once
  for (const m of meshes) {
    const g = known.get(m.geometry) ?? new THREE.BufferGeometry();
    if (!known.has(m.geometry)) known.set(m.geometry, g);
    for (const [name, a] of Object.entries(m.geometry.attributes)) g.setAttribute(name, padded(a));
    g.setIndex(m.geometry.index); g.userData = m.geometry.userData;
    g.boundingBox = m.geometry.boundingBox; g.boundingSphere = m.geometry.boundingSphere;   // from the file; slow to work out
    const key = `${m.castShadow} ${layout(g)}`;
    if (!kinds.has(key)) kinds.set(key, []);
    kinds.get(key).push({ m, g });
  }
  return [...kinds.values()].map(items => {
    const single = [...new Set(items.map(({ g }) => g))], stored = new Map(), list = items.map(({ m }) => m);
    const total = f => single.reduce((n, g) => n + f(g), 0);
    const batch = new Batch(items.length, total(g => g.attributes.position.count), total(g => g.index.count), materialFor(list));
    for (const { m, g } of items) {
      if (!stored.has(g)) {
        const id = batch.addGeometry(g), shape = batch._geometryInfo[id];
        shape.details = detailsOf(g).map(d => ({ ...d, start: d.start + shape.start }));
        shape.count = shape.details[0].count;   // raycasts meet the real shape
        stored.set(g, id);
      }
      batch.setMatrixAt(batch.addInstance(stored.get(g)), m.matrixWorld);
      m.removeFromParent();
    }
    batch.castShadow = list[0].castShadow; batch.receiveShadow = true;
    batch.frustumCulled = false;   // it culls its meshes one by one
    return { batch, meshes: list };
  });
}
