// First-person flying, walking and running for the viewer. F, G or T, or their buttons, start them; the same key or Esc goes back to orbiting.
import * as THREE from "three";
import { makeRunner } from "./run.js";
import { makeWalker } from "./walk.js";

// Right, up, forward
const KEYS = {
  KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyD: [1, 0, 0], KeyA: [-1, 0, 0],
  KeyE: [0, 1, 0], KeyQ: [0, -1, 0], Space: [0, 1, 0], ShiftLeft: [0, -1, 0], ShiftRight: [0, -1, 0],
  KeyC: [0, 0, 0],   // slides when running
};
const SHIFT = ["ShiftLeft", "ShiftRight"], DUCK = [...SHIFT, "KeyC"];
const FOV = 60, LOOK = 0.0022;
const CLOSE = 0.05;   // nearest thing drawn when on foot (m), so a wall you stand against is not cut open
const RETRY = 250, GIVE_UP = 3000;   // ms: how often, and for how long, to ask again for a mouse the browser refused

// lens: { get, set } the vertical angle of a 16:9 picture, in degrees, and widen(by) for a passing change to it. floor(): the lowest camera height.
// pick(raycaster): the nearest visible hit. solids(): the visible meshes, to walk on. onChange(): called after a mode starts or stops.
export function makeFly({ camera, controls, dom, pick, solids, lens, floor, onChange }) {
  const walker = makeWalker(solids), runner = makeRunner(walker.body), FAR_NEAR = camera.near;
  const held = new Set(), velocity = new THREE.Vector3(), wish = new THREE.Vector3(), euler = new THREE.Euler(0, 0, 0, "YXZ");
  let mode = "", dragging = false, speed = 30, last = 0;   // mode: "fly", "walk", "run", or "" when orbiting
  let releasing = false, retryUntil = 0, retry = 0;
  const onFoot = () => mode === "walk" || mode === "run";
  const forward = () => new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);

  // Distance to whatever is in the middle of the view
  function viewDistance() {
    const hit = pick(new THREE.Raycaster(camera.position, forward(), 1, 3000));
    return hit ? hit.distance : camera.position.distanceTo(controls.target);
  }

  // Drop the momentum OrbitControls keeps after a drag, so it cannot carry over into another view
  function settle() {
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
  }

  const locked = () => document.pointerLockElement === dom;

  // Hide the cursor and capture the mouse, so looking needs no dragging. If the browser refuses, dragging still works.
  function capture() {
    clearTimeout(retry);
    if (!mode || locked() || releasing) return;   // a release still under way captures again when it is done
    dom.requestPointerLock?.()?.catch?.(() => {});   // a refusal also fires pointerlockerror
  }

  // The browser lets go a moment later, and reports it with pointerlockchange
  function release() {
    clearTimeout(retry);
    if (!locked() || releasing) return;
    releasing = true;
    document.exitPointerLock();
  }

  // Leave the air for the ground, still looking at the same thing. Tried again every frame until the ground has loaded.
  function land() {
    const hit = pick(new THREE.Raycaster(camera.position, forward(), 1, 5000));
    if (!walker.land(camera.position, hit?.point ?? null)) return;
    if (hit && hit.point.distanceTo(camera.position) > 2) camera.lookAt(hit.point);
    euler.setFromQuaternion(camera.quaternion);
    euler.x = THREE.MathUtils.clamp(euler.x, -0.35, 0.35);   // keep the horizon in view
    euler.z = 0;
    runner.begin();
  }

  function setNear(near) {
    camera.near = near;
    camera.updateProjectionMatrix();
  }

  function start(next = "fly") {
    if (mode === next) return;
    if (!mode) settle();
    const looking = onFoot() ? euler.clone() : null;
    mode = next;
    controls.enabled = false;
    held.clear();
    lens.widen(0);
    setNear(onFoot() ? CLOSE : FAR_NEAR);
    if (onFoot()) {
      if (lens.get() < (mode === "run" ? FOV : 40)) lens.set(FOV);
    } else if (lens.get() < 40) {
      // The video's lens is a long telephoto. Widen it and move closer, so the subject stays the same size.
      const far = viewDistance();
      const near = far * Math.tan(THREE.MathUtils.degToRad(lens.get() / 2)) / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      camera.position.addScaledVector(forward(), far - near);
      lens.set(FOV);
    }
    euler.setFromQuaternion(camera.quaternion);
    euler.z = 0;
    if (onFoot()) {
      land();
      if (looking) euler.copy(looking);   // from walking to running or back: nothing to turn for
    }
    velocity.set(0, 0, 0);
    last = performance.now();
    document.activeElement?.blur();   // the keys now move you, so the clicked button must not keep the focus
    retryUntil = last + GIVE_UP;
    capture();
    onChange();
  }

  function stop() {
    if (!mode) return;
    mode = "";
    dragging = false;
    lens.widen(0);
    setNear(FAR_NEAR);
    held.clear();
    release();
    controls.target.copy(camera.position).addScaledVector(forward(), viewDistance());   // orbit what you are looking at
    controls.enabled = true;
    onChange();
  }

  function look(e) {
    if (!mode || !(dragging || locked())) return;
    euler.y -= e.movementX * LOOK;
    euler.x = THREE.MathUtils.clamp(euler.x - e.movementY * LOOK, -1.55, 1.55);
  }

  addEventListener("keydown", e => {
    if (!mode || e.ctrlKey || e.metaKey || e.altKey || !KEYS[e.code]) return;
    held.add(e.code);
    if (onFoot() && e.code === "Space" && !e.repeat) (mode === "run" ? runner : walker).jump();
    e.preventDefault();
  });
  addEventListener("keyup", e => {
    held.delete(e.code);
    if (mode && e.code === "Space") e.preventDefault();   // do not press the last clicked button
  });
  // The browser keeps Esc for itself while it holds the mouse, so releasing the mouse is what ends the flight
  document.addEventListener("pointerlockchange", () => {
    if (locked()) {
      if (mode) onChange();
      else release();
    } else if (releasing) {
      // Our own release, perhaps of an earlier flight: it must not end one that has started since
      releasing = false;
      capture();
    } else stop();
  });
  // Browsers refuse the mouse for about a second after Esc, so keep asking for a moment
  document.addEventListener("pointerlockerror", () => {
    clearTimeout(retry);
    if (mode && performance.now() < retryUntil) retry = setTimeout(capture, RETRY);
  });
  addEventListener("blur", () => { held.clear(); dragging = false; });
  dom.addEventListener("pointerdown", e => {
    if (!mode || locked()) return;
    dragging = true;
    dom.setPointerCapture(e.pointerId);
    capture();
  });
  dom.addEventListener("pointerup", () => { dragging = false; });
  dom.addEventListener("pointercancel", () => { dragging = false; });
  dom.addEventListener("pointermove", look);
  dom.addEventListener("wheel", e => {
    if (!mode) return;
    e.preventDefault();
    if (onFoot()) return;
    // Browsers turn Shift+wheel into sideways scrolling, so read either direction
    speed = THREE.MathUtils.clamp(speed * ((e.deltaY || e.deltaX) < 0 ? 1.15 : 1 / 1.15), 2, 400);
  }, { passive: false });

  return {
    start,
    stop,
    settle,
    // The page stops calling update() when nothing happens. Call this first when it starts again, or the pause counts as flying time.
    resume() { last = performance.now(); },
    get mode() { return mode; },
    get locked() { return locked(); },
    get speed() { return mode === "run" ? runner.speed : speed; },   // m/s: when flying, the one you set
    // Call once per frame. Returns true unless orbiting.
    update() {
      if (!mode) return false;
      const now = performance.now(), dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      if (onFoot() && !walker.landed) land();
      camera.quaternion.setFromEuler(euler);
      wish.set(0, 0, 0);
      if (mode === "run") {
        const sum = axis => [...held].reduce((n, k) => n + KEYS[k][axis], 0);
        const keys = { right: sum(0), ahead: sum(2), jump: held.has("Space"), duck: DUCK.some(k => held.has(k)) };
        if (walker.landed) runner.move(camera, keys, euler.y, dt);
        lens.widen(runner.wider);
        controls.target.copy(camera.position).addScaledVector(forward(), 50);
        return true;
      }
      if (mode === "walk") {
        const ahead = new THREE.Vector3(-Math.sin(euler.y), 0, -Math.cos(euler.y));   // level, wherever you look
        const right = new THREE.Vector3(-ahead.z, 0, ahead.x);
        for (const k of held) wish.addScaledVector(right, KEYS[k][0]).addScaledVector(ahead, KEYS[k][2]);
        if (wish.lengthSq() > 1e-6) wish.normalize().multiplyScalar(walker.speed(SHIFT.some(k => held.has(k))));
        velocity.lerp(wish, 1 - Math.exp(-10 * dt));
        if (velocity.lengthSq() < 1e-6) velocity.set(0, 0, 0);
        if (walker.landed) walker.move(camera.position, velocity, dt);
        controls.target.copy(camera.position).addScaledVector(forward(), 50);
        if (walker.landed) walker.bob(camera, dt);
        return true;
      }
      for (const k of held) {
        const [x, y, z] = KEYS[k];
        wish.addScaledVector(new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion), x).addScaledVector(forward(), z);
        wish.y += y;
      }
      if (wish.lengthSq()) wish.normalize().multiplyScalar(speed);
      velocity.lerp(wish, 1 - Math.exp(-10 * dt));   // ease in and out
      camera.position.addScaledVector(velocity, dt);
      camera.position.y = Math.max(camera.position.y, floor());
      controls.target.copy(camera.position).addScaledVector(forward(), 50);
      return true;
    },
  };
}
