// First-person flying for the viewer. F or the Fly button starts it; F or Esc goes back to orbiting.
import * as THREE from "three";

// Right, up, forward
const KEYS = {
  KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyD: [1, 0, 0], KeyA: [-1, 0, 0],
  KeyE: [0, 1, 0], KeyQ: [0, -1, 0], Space: [0, 1, 0], ShiftLeft: [0, -1, 0], ShiftRight: [0, -1, 0],
};
const FOV = 60, LOOK = 0.0022;

// lens: { get, set } the vertical angle of a 16:9 picture, in degrees. floor(): the lowest camera height.
// pick(raycaster): the nearest visible hit. onChange(): called after flying starts or stops.
export function makeFly({ camera, controls, dom, pick, lens, floor, onChange }) {
  const held = new Set(), velocity = new THREE.Vector3(), wish = new THREE.Vector3(), euler = new THREE.Euler(0, 0, 0, "YXZ");
  let active = false, dragging = false, speed = 30, last = 0;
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

  function start() {
    if (active) return;
    settle();
    active = true;
    controls.enabled = false;
    if (lens.get() < 40) {
      // The video's lens is a long telephoto. Widen it and move closer, so the subject stays the same size.
      const far = viewDistance();
      const near = far * Math.tan(THREE.MathUtils.degToRad(lens.get() / 2)) / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      camera.position.addScaledVector(forward(), far - near);
      lens.set(FOV);
    }
    euler.setFromQuaternion(camera.quaternion);
    euler.z = 0;
    velocity.set(0, 0, 0);
    last = performance.now();
    // Capture the mouse, so looking needs no dragging. If the browser refuses, dragging still works.
    dom.requestPointerLock?.()?.catch?.(() => {});
    onChange();
  }

  function stop() {
    if (!active) return;
    active = dragging = false;
    held.clear();
    if (document.pointerLockElement === dom) document.exitPointerLock();
    controls.target.copy(camera.position).addScaledVector(forward(), viewDistance());   // orbit what you are looking at
    controls.enabled = true;
    onChange();
  }

  function look(e) {
    if (!active || !(dragging || document.pointerLockElement === dom)) return;
    euler.y -= e.movementX * LOOK;
    euler.x = THREE.MathUtils.clamp(euler.x - e.movementY * LOOK, -1.55, 1.55);
  }

  addEventListener("keydown", e => {
    if (!active || e.ctrlKey || e.metaKey || e.altKey || !KEYS[e.code]) return;
    held.add(e.code);
    e.preventDefault();
  });
  addEventListener("keyup", e => {
    held.delete(e.code);
    if (active && e.code === "Space") e.preventDefault();   // do not press the last clicked button
  });
  // The browser keeps Esc for itself while it holds the mouse, so releasing the mouse is what ends the flight
  document.addEventListener("pointerlockchange", () => {
    const locked = document.pointerLockElement === dom;
    if (!locked) stop();
    else if (!active) document.exitPointerLock();
    else onChange();
  });
  addEventListener("blur", () => { held.clear(); dragging = false; });
  dom.addEventListener("pointerdown", e => { if (active) { dragging = true; dom.setPointerCapture(e.pointerId); } });
  dom.addEventListener("pointerup", () => { dragging = false; });
  dom.addEventListener("pointercancel", () => { dragging = false; });
  dom.addEventListener("pointermove", look);
  dom.addEventListener("wheel", e => {
    if (!active) return;
    e.preventDefault();
    // Browsers turn Shift+wheel into sideways scrolling, so read either direction
    speed = THREE.MathUtils.clamp(speed * ((e.deltaY || e.deltaX) < 0 ? 1.15 : 1 / 1.15), 2, 400);
  }, { passive: false });

  return {
    start,
    stop,
    settle,
    // The page stops calling update() when nothing happens. Call this first when it starts again, or the pause counts as flying time.
    resume() { last = performance.now(); },
    get active() { return active; },
    get locked() { return document.pointerLockElement === dom; },
    get speed() { return speed; },
    // Call once per frame. Returns true while flying.
    update() {
      if (!active) return false;
      const now = performance.now(), dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      camera.quaternion.setFromEuler(euler);
      wish.set(0, 0, 0);
      for (const k of held) {
        const [x, y, z] = KEYS[k];
        wish.addScaledVector(new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion), x).addScaledVector(forward(), z);
        wish.y += y;
      }
      if (wish.lengthSq()) wish.normalize().multiplyScalar(this.speed);
      velocity.lerp(wish, 1 - Math.exp(-10 * dt));   // ease in and out
      camera.position.addScaledVector(velocity, dt);
      camera.position.y = Math.max(camera.position.y, floor());
      controls.target.copy(camera.position).addScaledVector(forward(), 50);
      return true;
    },
  };
}
