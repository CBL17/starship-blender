// Game-style movement on foot: run, slide, and hop to gain speed. The rules are Quake's, which browser shooters still follow.
// The body and what it bumps into are walk.js's; run.test.mjs checks both.
import * as THREE from "three";
import { CALM, EYES, HEIGHT, STEP, STRIDE } from "./walk.js";

const TICK = 1 / 120;        // seconds: the physics always takes steps of this length, so every frame rate plays the same
const SPEED = 9, CREEP = 4;  // m/s: running, and ducking when too slow to slide
const TOP = 22;              // m/s: nothing gets you faster than this
const GRIP = 80;             // m/s2: how hard the feet push on the ground
const FRICTION = 6, STOP = 3;   // 1/s: how fast the ground slows you. Below STOP (m/s) it brakes as hard as at STOP.
const GRAVITY = 20;          // m/s2: twice the real one, so a jump takes 0.7 s and not a second
const JUMP = Math.sqrt(2 * GRAVITY * 1.2);   // m/s: 1.2 m high, as in walk mode
const FASTEST_FALL = 50;
const EARLY = 0.12, COYOTE = 0.1;   // seconds: a jump asked for just before landing, or just after running off an edge, still counts

// In the air the keys may only add speed while you move slower than AIR in the direction they point. Pointing them sideways while
// you turn always leaves room for that, so your speed grows: this is what makes hopping a skill.
const AIR = 0.8, AIR_GRIP = 60;   // m/s, m/s2
const DRIFT = 3;             // m/s: a jump from standing can be steered up to this, to get onto things

const SLIDE = 6, SLIDE_END = 4;   // m/s: ducking slides from this speed, down to that
const SLIDE_DRAG = 4, SLIDE_TURN = 1.5;   // m/s2, radians/s
const BOOST = 3, BOOST_TOP = 15, REST = 1.5;   // m/s added when a slide starts, up to this speed, and not again for this many seconds
const LOW = 1.1, LOW_EYES = 0.92;   // metres: height of the body and the eyes when ducking or sliding

const LOST = 0.8;            // seconds of falling with nothing below, before you are put back
const WIDER = CALM ? 0 : 10, LEAN = CALM ? 0 : 0.02, SLIDE_LEAN = CALM ? 0 : 0.05;   // degrees of lens at full speed; radians of roll

// value, moved towards goal; exactly there in the end, so the page can sleep
function ease(value, goal, rate) {
  const next = value + (goal - value) * (1 - Math.exp(-rate * TICK));
  return Math.abs(next - goal) < 1e-4 ? goal : next;
}

export function makeRunner({ feet, ground, blocked, stride, gather, forget }) {
  const v = new THREE.Vector3(), safe = new THREE.Vector3();   // safe: the last good place to stand
  let grounded = true, low = false, sliding = false;
  let wanted = 0, coyote = 0, rest = 0, lost = 0, firm = 0;   // seconds
  let left = 0, lastYaw = null;   // left: time not yet simulated
  // The camera: eye height, how far it trails behind a step up or down, the knees giving way on landing, roll, wider lens
  let eyes = EYES, lag = 0, dip = 0, dipSpeed = 0, roll = 0, wider = 0;
  let now = [0, 0, 0, 0, 0], before = now;   // x, y, z, roll and lens after the last two ticks; the picture is drawn between them

  const speed = () => Math.hypot(v.x, v.z);
  const height = () => low ? LOW : HEIGHT;

  function scale(to) {   // keep the direction, change the speed
    const from = speed(), by = from ? THREE.MathUtils.clamp(to, 0, TOP) / from : 0;
    v.x *= by;
    v.z *= by;
  }

  // Speed up in the direction x, z until the speed in that direction is wish
  function push(x, z, wish, grip) {
    const add = Math.min(wish - (v.x * x + v.z * z), grip * TICK);
    if (add > 0) { v.x += add * x; v.z += add * z; }
  }

  // Lose the speed that goes into a wall. x, z: the way out of it.
  function clip(x, z) {
    const into = v.x * x + v.z * z;
    if (into < 0) { v.x -= into * x; v.z -= into * z; }
  }

  function steer(x, z) {
    if (!x && !z) return;
    const angle = Math.atan2(v.x * z - v.z * x, v.x * x + v.z * z);
    if (Math.abs(angle) > 2.5) return;   // the back key does not turn you round
    const most = SLIDE_TURN * TICK, turn = THREE.MathUtils.clamp(angle, -most, most), cos = Math.cos(turn), sin = Math.sin(turn);
    [v.x, v.z] = [v.x * cos - v.z * sin, v.x * sin + v.z * cos];
  }

  function moveLevel(dt) {
    if (!v.x && !v.z) return;
    const y = feet.y, dx = v.x * dt, dz = v.z * dt;
    if (!stride(dx, dz, height(), clip)) {   // a corner or a low beam: try along it
      if (stride(dx, 0, height())) v.z = 0;
      else if (stride(0, dz, height())) v.x = 0;
      else v.x = v.z = 0;
    }
    const step = feet.y - y;
    lag -= step;
    if (step && v.y > 0) v.y = Math.sqrt(Math.max(v.y * v.y - 2 * GRAVITY * step, 0));   // stepping up must not make a jump higher
  }

  function moveUpright(dt) {
    const floor = ground(feet.x, feet.z, feet.y + STEP).highest;
    if (floor === -Infinity && ground(safe.x, safe.z, safe.y + STEP).highest === -Infinity) {   // the ground is switched off: stay level
      v.y = 0;
      grounded = true;
      return;
    }
    if (grounded) {
      const drop = feet.y - floor;
      if (drop <= STEP) {   // a step down, not a fall
        feet.y = floor;
        lag += drop;
        return;
      }
      grounded = false;
      coyote = COYOTE;
    }
    lost = floor === -Infinity && v.y < 0 ? lost + dt : 0;
    const up = v.y * dt - GRAVITY * dt * dt / 2;
    v.y = Math.max(v.y - GRAVITY * dt, -FASTEST_FALL);
    if (up > 0 && blocked(feet.x, feet.y + up, feet.z, height()) && !blocked(feet.x, feet.y, feet.z, height())) v.y = 0;   // hit the head
    else feet.y += up;
    if (feet.y > floor || v.y > 0) return;
    if (!CALM) dipSpeed += Math.max(0.24 * v.y, -7);
    feet.y = floor;
    v.y = 0;
    grounded = true;
  }

  function tick(yaw, keys) {
    before = now;
    if (keys.jump) wanted = EARLY;   // holding the key keeps you hopping
    if (keys.duck) low = true;
    else if (low && !blocked(feet.x, feet.y, feet.z, HEIGHT)) low = false;   // room to stand up
    const sin = Math.sin(yaw), cos = Math.cos(yaw), both = Math.hypot(keys.right, keys.ahead) || 1;
    const x = (keys.right * cos - keys.ahead * sin) / both, z = (-keys.right * sin - keys.ahead * cos) / both;   // where the keys point

    if (wanted > 0 && (grounded || coyote > 0)) {   // before the friction, so a hop at the moment of landing costs no speed
      v.y = JUMP;
      grounded = false;
      wanted = coyote = 0;
    }
    if (grounded) {
      const fast = low && speed() > (sliding ? SLIDE_END : SLIDE);
      if (fast && !sliding && rest <= 0) {
        scale(Math.max(speed(), Math.min(speed() + BOOST, BOOST_TOP)));
        rest = REST;
      }
      sliding = fast;
      if (sliding) {
        scale(speed() - SLIDE_DRAG * TICK);
        steer(x, z);
      } else {
        scale(speed() - Math.max(speed(), STOP) * FRICTION * TICK);
        push(x, z, low ? CREEP : SPEED, GRIP);
      }
    } else {
      sliding = false;
      push(x, z, speed() < DRIFT ? DRIFT : AIR, AIR_GRIP);
    }
    if (speed() > TOP) scale(TOP);

    const y = feet.y, parts = Math.max(1, Math.ceil(speed() * TICK / STRIDE));   // short moves, so no wall is skipped
    for (let i = 0; i < parts; i++) {
      moveLevel(TICK / parts);
      moveUpright(TICK / parts);
    }
    if (sliding && grounded) scale(Math.sqrt(Math.max(speed() ** 2 + 2 * GRAVITY * (y - feet.y), 0)));   // faster downhill, slower uphill
    wanted -= TICK;
    coyote -= TICK;
    rest -= TICK;

    firm = grounded ? firm + TICK : 0;
    if (firm > 0.5) {
      firm = 0;
      const { highest, lowest } = ground(feet.x, feet.z, feet.y + STEP);
      if (highest - lowest < STEP) safe.copy(feet);
    }
    if (lost > LOST) return reset(safe);

    const SPRING = 12, slow = Math.exp(-SPRING * TICK), kick = dipSpeed + SPRING * dip;   // as in walk.js
    dip = (dip + kick * TICK) * slow;
    dipSpeed = (dipSpeed - SPRING * kick * TICK) * slow;
    if (Math.abs(dip) < 1e-4 && Math.abs(dipSpeed) < 1e-3) dip = dipSpeed = 0;
    lag = ease(THREE.MathUtils.clamp(lag, -0.6, 0.6), 0, 14);
    eyes = ease(eyes, low ? LOW_EYES : EYES, 14);
    roll = ease(roll, sliding ? SLIDE_LEAN : -LEAN * (v.x * cos - v.z * sin) / SPEED, 8);
    wider = ease(wider, WIDER * THREE.MathUtils.clamp((speed() - SPEED) / (TOP - SPEED), 0, 1), 5);
    now = [feet.x, feet.y + eyes + lag + dip, feet.z, roll, wider];
  }

  // Stand still at a spot
  function reset(spot) {
    feet.copy(spot);
    safe.copy(spot);
    v.set(0, 0, 0);
    grounded = true;
    low = sliding = false;
    wanted = coyote = rest = lost = firm = left = lag = dip = dipSpeed = roll = wider = 0;
    eyes = EYES;
    now = before = [feet.x, feet.y + eyes, feet.z, 0, 0];
  }

  return {
    // Take over the body where walk.js has put it
    begin() {
      reset(feet);
      lastYaw = null;
    },
    jump() { wanted = EARLY; },
    get speed() { return speed(); },
    get sliding() { return sliding; },
    get grounded() { return grounded; },
    get wider() { return before[4] + (now[4] - before[4]) * left / TICK; },   // degrees to add to the lens
    // Moves and rolls the camera for one frame. keys: { ahead, right: -1 to 1, jump, duck: held or not }. yaw: the way you look, in radians.
    move(camera, keys, yaw, dt) {
      lastYaw ??= yaw;
      if (dt > 0) {
        left += dt;
        if (left >= TICK - 1e-9) gather(feet.x, feet.z, 0.6 + Math.max(speed() + BOOST, SPEED) * dt, feet.y + HEIGHT + 1 + JUMP * dt);
        while (left >= TICK - 1e-9) {
          left = Math.max(left - TICK, 0);
          tick(yaw - (yaw - lastYaw) * Math.min(left / dt, 1), keys);   // the mouse turned evenly during the frame
        }
        forget();
        lastYaw = yaw;
      }
      const [x, y, z, tilt] = now.map((value, i) => before[i] + (value - before[i]) * left / TICK);
      camera.position.set(x, y, z);
      camera.rotateZ(tilt);
    },
  };
}
