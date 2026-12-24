// A person on foot: stands on the models, climbs stairs, falls off edges and is stopped by walls. fly.js handles the mouse and keys.
// run.js moves faster and by other rules, but with the same body.
import * as THREE from "three";

// Metres. Measured on a person in a hard hat who stands on the pipes of Pad 2's flame deflector (SpaceX's episode of 10 July 2026,
// 6:07), scaled by the pipes under their feet, 0.219 m apart: top of the hat 1.81 to 1.86, eyes 1.63 to 1.67.
export const HEIGHT = 1.83, EYES = 1.65, RADIUS = 0.25;
export const STEP = 0.45;           // the highest step taken without jumping: a stair, a kerb, a pipe on the ground
const WALK = 2.4, RUN = 9;   // m/s: brisk, because the site is kilometres long
const GRAVITY = 9.81, FASTEST_FALL = 50;
const JUMP = 1.2;             // metres: twice what most people manage, to get over kerbs, pipes and low walls
const EARLY = 0.15;           // seconds: a jump asked for just before landing still counts
export const STRIDE = 0.12;         // longest move between two collision checks; shorter than RADIUS, so no wall is skipped
// How the head moves, walking and running: metres up and down, metres to each side, and radians of roll and nod
const GAIT = { walk: [0.020, 0.015, 0.0028, 0.0021], run: [0.032, 0.025, 0.0070, 0.0049] };
export const CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;   // some people get sick from this: then keep the head still
const CHUNK = 64;            // triangles per bounding box
const SOFT = /^(vLeaf|vPalm|frShrub|frFrond|frGrassy)$/;   // materials of plants, which you walk through

// Finds the triangles near a point. Neighbours in a mesh's index are mostly neighbours in space, so a box around
// every 64 triangles skips nearly all of them. A mesh gets its boxes the first time you come near it.
class Solid {
  constructor(mesh) {
    const g = mesh.geometry, a = g.attributes.position;
    this.mesh = mesh;
    this.array = a.isInterleavedBufferAttribute ? a.data.array : a.array;
    this.stride = a.isInterleavedBufferAttribute ? a.data.stride : a.itemSize;
    this.offset = a.isInterleavedBufferAttribute ? a.offset : 0;
    this.index = g.index?.array;
    this.count = g.index?.count ?? a.count;
    const unit = a.normalized ? THREE.MathUtils.denormalize(1, this.array) : 1;
    this.matrix = new THREE.Matrix4().makeScale(unit, unit, unit).premultiply(mesh.matrixWorld);
    if (!g.boundingBox) g.computeBoundingBox();
    this.box = g.boundingBox.clone().applyMatrix4(mesh.matrixWorld).expandByScalar(0.01);
    this.chunks = null;
  }

  corner(i, to) {
    const at = (this.index ? this.index[i] : i) * this.stride + this.offset;
    return to.set(this.array[at], this.array[at + 1], this.array[at + 2]);
  }

  build() {
    const p = new THREE.Vector3();
    this.chunks = [];
    for (let from = 0; from < this.count; from += CHUNK * 3) {
      const to = Math.min(from + CHUNK * 3, this.count), box = new THREE.Box3();
      for (let i = from; i < to; i++) box.expandByPoint(this.corner(i, p));
      this.chunks.push({ from, to, box: box.applyMatrix4(this.matrix) });
    }
  }
}

const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), corners = [a, b, c];

// The part of the triangle a, b, c between two heights, seen from above, as [x, z, x, z...]
function slice(low, high) {
  let shape = corners.map(p => [p.x, p.y, p.z]);
  for (const [height, side] of [[low, 1], [high, -1]]) {
    const kept = [];
    shape.forEach((p, i) => {
      const q = shape[(i + 1) % shape.length], dp = (p[1] - height) * side, dq = (q[1] - height) * side;
      if (dp >= 0) kept.push(p);
      if (dp >= 0 !== dq >= 0) kept.push(p.map((v, k) => v + (q[k] - v) * dp / (dp - dq)));
    });
    shape = kept;
  }
  return shape.flatMap(p => [p[0], p[2]]);
}

// meshes(): every mesh that can be stood on or walked into, visible ones only
export function makeWalker(meshes) {
  const solids = new Map(), around = new THREE.Box3();
  const feet = new THREE.Vector3();
  let landed = false, fall = 0, wanted = 0, eyes = 0;   // fall: m/s, negative on the way up. wanted: seconds a jump is still asked for. eyes: the camera's height, which follows the feet smoothly up a stair

  // The gait follows the distance really covered, so walking into a wall does not bob
  let phase = 0, effort = 0, pace = 0, covered = 0;   // phase: 2 pi for a left and a right step. effort: 0 standing, 1 moving. pace: m/s
  let dip = 0, dipSpeed = 0;   // the knees giving way after a fall: m, m/s
  function stand() {
    phase = effort = pace = covered = dip = dipSpeed = 0;
  }

  // run.js asks about the same few metres many times per frame. gather() copies the triangles there, and near() reads the copy
  // until forget(). Nothing above top is copied.
  let copy = null;
  function gather(x, z, reach, top) {
    const box = new THREE.Box3(new THREE.Vector3(x - reach, -1e4, z - reach), new THREE.Vector3(x + reach, top, z + reach)), list = [];
    forget();
    near(box, () => list.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z));
    copy = { box, list };
  }
  function forget() { copy = null; }

  const misses = box => Math.max(a.x, b.x, c.x) < box.min.x || Math.min(a.x, b.x, c.x) > box.max.x
    || Math.max(a.z, b.z, c.z) < box.min.z || Math.min(a.z, b.z, c.z) > box.max.z
    || Math.max(a.y, b.y, c.y) < box.min.y || Math.min(a.y, b.y, c.y) > box.max.y;

  // Calls use() for each triangle that reaches into the box, with its corners in a, b and c
  function near(box, use) {
    if (copy?.box.containsBox(box)) {
      for (let i = 0; i < copy.list.length; i += 9) {
        corners.forEach((p, k) => p.fromArray(copy.list, i + 3 * k));
        if (!misses(box)) use();
      }
      return;
    }
    for (const mesh of meshes()) {
      if (SOFT.test(mesh.material.name)) continue;
      if (!solids.has(mesh)) solids.set(mesh, new Solid(mesh));
      const solid = solids.get(mesh);
      if (!solid.box.intersectsBox(box)) continue;
      if (!solid.chunks) solid.build();
      for (const chunk of solid.chunks) {
        if (!chunk.box.intersectsBox(box)) continue;
        for (let i = chunk.from; i < chunk.to; i += 3) {
          corners.forEach((p, k) => solid.corner(i + k, p).applyMatrix4(solid.matrix));
          if (!misses(box)) use();
        }
      }
    }
  }

  // Height of the highest and lowest surface under a foot print, no higher than top. The foot is wide enough to bridge a grating.
  const FOOT = 0.15, PRINT = [[0, 0], [FOOT, 0], [-FOOT, 0], [0, FOOT], [0, -FOOT]];
  function ground(x, z, top) {
    let highest = -Infinity, lowest = Infinity;
    around.min.set(x - FOOT, -1e4, z - FOOT);
    around.max.set(x + FOOT, top, z + FOOT);
    near(around, () => {
      const area = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
      if (Math.abs(area) < 1e-9) return;   // upright: nothing to stand on
      for (const [dx, dz] of PRINT) {
        const px = x + dx - c.x, pz = z + dz - c.z;
        const u = ((b.z - c.z) * px + (c.x - b.x) * pz) / area, v = ((c.z - a.z) * px + (a.x - c.x) * pz) / area;
        if (u < -1e-6 || v < -1e-6 || u + v > 1 + 1e-6) continue;
        const y = u * a.y + v * b.y + (1 - u - v) * c.y;
        if (y > top) continue;
        highest = Math.max(highest, y);
        lowest = Math.min(lowest, y);
      }
    });
    return { highest, lowest };
  }

  // How far the body, an upright cylinder above step height, is inside something, and the way out: x and z
  function contact(x, y, z, radius = RADIUS, height = HEIGHT) {
    const low = y + STEP, high = y + height, worst = { depth: 0, x: 0, z: 0 };
    around.min.set(x - radius, low, z - radius);
    around.max.set(x + radius, high, z + radius);
    near(around, () => {
      const s = slice(low, high);
      let closest = Infinity, cx = 0, cz = 0, left = 0, right = 0;
      for (let i = 0; i < s.length; i += 2) {
        const px = x - s[i], pz = z - s[i + 1], j = (i + 2) % s.length, ex = s[j] - s[i], ez = s[j + 1] - s[i + 1];
        const t = THREE.MathUtils.clamp((px * ex + pz * ez) / (ex * ex + ez * ez || 1), 0, 1);
        const dx = px - t * ex, dz = pz - t * ez, d = Math.hypot(dx, dz);
        if (d < closest) [closest, cx, cz] = [d, dx, dz];
        const turn = ex * pz - ez * px;
        if (turn > 1e-9) left++;
        else if (turn < -1e-9) right++;
        else { left++; right++; }
      }
      const over = s.length >= 6 && (!left || !right);   // a low ceiling or a steep slope: no way out to the side
      const depth = over ? radius : radius - closest;
      if (depth > worst.depth) Object.assign(worst, { depth, x: over || !closest ? 0 : cx / closest, z: over || !closest ? 0 : cz / closest });
    });
    return worst;
  }
  const TOUCH = 0.01;   // resting against a wall
  const blocked = (x, y, z, height) => contact(x, y, z, RADIUS, height).depth > TOUCH;

  // One short move: slide along walls, then follow the ground. onWall(x, z): the way out of each wall met.
  // Returns false when there was no way to move.
  function stride(dx, dz, height = HEIGHT, onWall = null) {
    let x = feet.x + dx, z = feet.z + dz;
    for (let i = 0; i < 4; i++) {
      const hit = contact(x, feet.y, z, RADIUS, height);
      if (hit.depth <= TOUCH / 2) break;
      onWall?.(hit.x, hit.z);
      x += hit.x * hit.depth;
      z += hit.z * hit.depth;
    }
    const y = Math.max(feet.y, ground(x, z, feet.y + STEP).highest);
    // If you are inside something already, such as a model that was just switched on, let you walk out
    if (blocked(x, y, z, height) && !blocked(feet.x, feet.y, feet.z, height)) return false;
    feet.set(x, y, z);
    return true;
  }

  // Stand at the free spot nearest to x, z. From above, that is open ground with some room around it, or else the next best thing.
  function standNear(x, z, top) {
    const TURN = 2.4, ROOM = 3;   // TURN, in radians: the golden angle spreads the tries evenly
    let tight = null, roof = null;
    for (let i = 0; i < 400; i++) {
      const r = 3 * Math.sqrt(i), px = x + r * Math.cos(i * TURN), pz = z + r * Math.sin(i * TURN);
      const { highest, lowest } = ground(px, pz, top);
      if (highest === -Infinity || blocked(px, highest, pz)) continue;
      const spot = new THREE.Vector3(px, highest, pz);
      if (top < Infinity) return spot;
      if (highest - lowest > 3) roof ??= spot;
      else if (contact(px, highest, pz, ROOM).depth) tight ??= spot;
      else return spot;
    }
    return tight ?? roof;
  }

  return {
    body: { feet, ground, blocked, stride, gather, forget },   // for run.js
    // Step out of the air. camera: where it is now. target: the point it looks at, or null for the sky.
    // Close to the ground you drop straight down. From higher up you land a short way in front of the target.
    // Returns false when there is no ground yet.
    land(camera, target) {
      const NEAR = 10, AWAY = 40;
      const below = ground(camera.x, camera.z, camera.y).highest;
      let spot = null;
      if (camera.y - below < NEAR) spot = standNear(camera.x, camera.z, camera.y);
      else {
        const from = camera.clone();
        if (target) {
          const back = new THREE.Vector3(camera.x - target.x, 0, camera.z - target.z);
          from.copy(target).add(back.clampLength(0, AWAY));
        }
        spot = standNear(from.x, from.z, Infinity);
      }
      landed = !!spot;
      if (!spot) return false;
      feet.copy(spot);
      fall = wanted = 0;
      stand();
      eyes = feet.y + EYES;
      camera.set(feet.x, eyes, feet.z);
      return true;
    },
    get landed() { return landed; },
    speed: running => running ? RUN : WALK,
    jump() { wanted = EARLY; },
    // Moves the camera for one frame. velocity: metres per second, level.
    move(camera, velocity, dt) {
      const { x, z } = feet;
      const steps = Math.max(1, Math.ceil(Math.hypot(velocity.x, velocity.z) * dt / STRIDE));
      for (let i = 0; i < steps; i++) {
        if (velocity.x || velocity.z) stride(velocity.x * dt / steps, velocity.z * dt / steps);
        const floor = ground(feet.x, feet.z, feet.y + STEP).highest;
        if (floor === -Infinity) { fall = 0; continue; }   // the ground is switched off: stay level
        if (wanted > 0 && !fall && feet.y - floor <= STEP) {
          fall = -Math.sqrt(2 * GRAVITY * JUMP);
          wanted = 0;
        }
        if (feet.y - floor <= STEP && !fall) feet.y = floor;   // a step down, not a fall
        else {
          fall = Math.min(fall + GRAVITY * dt / steps, FASTEST_FALL);
          const up = -fall * dt / steps;
          if (up > 0 && blocked(feet.x, feet.y + up, feet.z) && !blocked(feet.x, feet.y, feet.z)) fall = 0.01;   // hit the head: come down
          else feet.y += up;
          if (feet.y <= floor) {
            feet.y = floor;
            dipSpeed -= Math.min(0.65 * fall, 9);
            fall = 0;
          }
        }
      }
      wanted -= dt;
      const gap = feet.y + EYES - eyes;
      eyes = fall || Math.abs(gap) < 0.001 || Math.abs(gap) > 1 ? feet.y + EYES : eyes + gap * (1 - Math.exp(-14 * dt));
      camera.set(feet.x, eyes, feet.z);
      covered = Math.hypot(feet.x - x, feet.z - z);
    },
    // Adds the bob of the head to a camera that move() has just placed and that looks straight ahead, without roll
    bob(camera, dt) {
      if (CALM || !dt) return;
      const speed = covered / dt, ease = 1 - Math.exp(-9 * dt);
      effort += ((speed > 0.3 && !fall ? 1 : 0) - effort) * ease;
      if (speed > 0.3) pace += (speed - pace) * ease;   // when you stop, the last steps fade out instead of changing shape
      if (effort < 0.001) effort = phase = 0;           // exactly still, so the page can sleep
      const step = 0.55 + 0.2 * pace;                   // metres: longer steps when faster, 2.3 a second walking and 3.8 running
      if (!fall) phase = (phase + Math.PI * covered / step) % (2 * Math.PI);

      const SPRING = 12, slow = Math.exp(-SPRING * dt), push = dipSpeed + SPRING * dip;   // back up without bouncing, at any frame rate
      dip = (dip + push * dt) * slow;
      dipSpeed = (dipSpeed - SPRING * push * dt) * slow;
      if (Math.abs(dip) < 1e-4 && Math.abs(dipSpeed) < 1e-3) dip = dipSpeed = 0;

      const running = THREE.MathUtils.smoothstep(pace, WALK, RUN);
      const [rise, side, roll, nod] = GAIT.walk.map((w, i) => effort * THREE.MathUtils.lerp(w, GAIT.run[i], running));
      const sway = Math.sin(phase), bounce = -Math.cos(2 * phase);   // lowest as each foot lands, highest between
      camera.translateX(side * sway);
      camera.position.y += rise * bounce + dip;
      camera.rotateX(nod * bounce);
      camera.rotateZ(-roll * sway);
    },
  };
}
