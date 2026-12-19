// Solaris Run — auto-running 3-lane 3D runner, hardware path-traced live in ThreeRT.
// Warm daylight palette: sand, travertine causeway, terracotta, cypress green, brass. No neon, no blue-grey UI.
//
// Controls (events): left / right (one lane), jump, escalate (faster + golden-hour sun), go (start running).
// Obstacle rows (50): tall cypress hedges (dodge), terracotta walls (dodge or jump), brass bars across all
// lanes (jump), sliding terracotta blocks (time it). Gold rings mark the open lane. Hits never reset the run:
// the runner stumbles, loses speed for a moment, and the hit is counted.
import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  Scene,
  SkyAtmosphere,
  SphereGeometry,
  TorusGeometry,
  Vector3,
} from "@threert/scene";
import { defineGame, type FrameContext } from "@threert/gameplay";

const LANE_W = 2.0;
const R = 0.42;
const GRAVITY = 20;
const JUMP_V = 10;
const BASE_SPEED = 7.0;
const FAST_SPEED = 8.6;
const ROWS = 50;

type RowKind = "two" | "one" | "bar" | "slider";
type ObsKind = "hedge" | "block" | "bar" | "slider";
interface Obs {
  mesh: Mesh;
  extra: Mesh[];
  kind: ObsKind;
  lane: number;
  x: number;
  w: number;
  top: number;
  depth: number;
}
interface Row {
  z: number;
  kind: RowKind;
  free: number;
  obs: Obs[];
  done: boolean;
  hit: boolean;
  sliderCenter: number;
  phase: number;
}

let seed = 20261219;
function rand(): number {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const pick = <T,>(a: T[]): T => a[Math.floor(rand() * a.length)];

const rows: Row[] = [];
const ringPos: [number, number, number][] = [];
let goalZ = -840;

// Layout is generated once, deterministically, before setup builds meshes.
interface RowPlan {
  z: number;
  kind: RowKind;
  free: number;
  blocked: { lane: number; kind: ObsKind }[];
  sliderCenter: number;
}
const plans: RowPlan[] = [];
(function planCourse() {
  let z = -34;
  let prevFree = 0;
  for (let i = 0; i < ROWS; i++) {
    let kind: RowKind = "two";
    if (i % 8 === 5) kind = "bar";
    else if (i >= 30 && i % 4 === 1) kind = "slider";
    else if (i % 6 === 2) kind = "one";

    let free = prevFree;
    const blocked: { lane: number; kind: ObsKind }[] = [];
    let sliderCenter = 0;
    if (kind === "two" || kind === "one") {
      const reach = [-1, 0, 1].filter((l) => Math.abs(l - prevFree) <= 1);
      const moves = reach.filter((l) => l !== prevFree);
      free = rand() < 0.7 && moves.length ? pick(moves) : prevFree;
      const others = [-1, 0, 1].filter((l) => l !== free);
      if (kind === "two") {
        for (const l of others) blocked.push({ lane: l, kind: rand() < 0.6 ? "hedge" : "block" });
      } else {
        blocked.push({ lane: pick(others), kind: "hedge" });
      }
    } else if (kind === "bar") {
      blocked.push({ lane: 0, kind: "bar" });
    } else {
      // Static hedge on one edge lane, a block sliding between the other two lanes.
      const s = prevFree === 0 ? (rand() < 0.5 ? -1 : 1) : -prevFree;
      blocked.push({ lane: s, kind: "hedge" });
      const pair = [-1, 0, 1].filter((l) => l !== s);
      sliderCenter = ((pair[0] + pair[1]) / 2) * LANE_W;
      blocked.push({ lane: 0, kind: "slider" });
      free = pair.includes(prevFree) ? prevFree : 0;
    }
    plans.push({ z, kind, free, blocked, sliderCenter });

    // Rings: three before the row in its open lane; arcing over brass bars; none in front of sliders.
    if (kind === "two" || kind === "one") {
      for (let k = 0; k < 3; k++) ringPos.push([free * LANE_W, 0.9, z + 10 - k * 3]);
    } else if (kind === "bar") {
      ringPos.push([free * LANE_W, 1.3, z + 2.4], [free * LANE_W, 2.3, z], [free * LANE_W, 1.3, z - 2.4]);
    }
    prevFree = free;
    z -= kind === "bar" ? 18 : i >= 28 ? 17 : 16;
  }
  goalZ = z + 2;
})();

// Live state
let camRef: PerspectiveCamera | null = null;
let sunRef: DirectionalLight | null = null;
let player: Mesh | null = null;
let band: Mesh | null = null;
let ringMeshes: Mesh[] = [];
let ringTaken: boolean[] = [];
let marbles: Mesh[] = [];

const pos = new Vector3(0, R, 0);
let vy = 0;
let lane = 0;
let speed = 0;
let started = false;
let fast = false;
let fastT = 0;
let goal = false;
let rings = 0;
let hits = 0;
let cleared = 0;
let passed = 0;
let jumps = 0;
let laneChanges = 0;
let t = 0;
const camPos = new Vector3(0, 3.4, 6.8);
const camLook = new Vector3(0, 0.9, -9);

function grounded(): boolean {
  return pos.y <= R + 1e-3 && vy <= 0;
}

function log(event: string, extra: Record<string, unknown> = {}): void {
  console.log(
    `solaris ${JSON.stringify({
      event,
      lane,
      z: Number(pos.z.toFixed(2)),
      y: Number(pos.y.toFixed(2)),
      speed: Number(speed.toFixed(2)),
      rings,
      ringsTotal: ringPos.length,
      cleared,
      passed,
      rowsTotal: ROWS,
      hits,
      jumps,
      laneChanges,
      fast,
      goal,
      ...extra,
    })}`,
  );
}

export default defineGame({
  state: {},
  keys: { A: "left", Left: "left", D: "right", Right: "right", Space: "jump", W: "jump", Up: "jump", H: "escalate", G: "go" },
  setup() {
    const scene = new Scene();
    const sun = (sunRef = new DirectionalLight(0xffe8cc, 52000));
    sun.setSunAngles(26, -32);
    sun.angularDiameter = 1.4;
    scene.add(sun);
    scene.environment = new SkyAtmosphere({ sun, dynamic: true });

    const sand = new MeshStandardMaterial({ name: "sand", color: 0xd6b88c, roughness: 0.94 });
    const travertine = new MeshStandardMaterial({ name: "travertine", color: 0xefe5d3, roughness: 0.62 });
    const stoneWarm = new MeshStandardMaterial({ name: "stone_warm", color: 0xe3d5bd, roughness: 0.74 });
    const terracotta = new MeshStandardMaterial({ name: "terracotta", color: 0xc4532f, roughness: 0.55 });
    const cypress = new MeshStandardMaterial({ name: "cypress", color: 0x3f6147, roughness: 0.84 });
    const brass = new MeshStandardMaterial({ name: "brass", color: new Color().setRGB(0.95, 0.74, 0.34), metalness: 1, roughness: 0.2 });
    const glaze = new MeshPhysicalMaterial({ name: "vermilion", color: 0xd8301f, roughness: 0.15, clearcoat: 1, clearcoatRoughness: 0.05 });

    const box = (w: number, h: number, d: number) => new BoxGeometry(w, h, d);
    const put = (geo: BoxGeometry | CylinderGeometry, mat: MeshStandardMaterial, x: number, y: number, z: number, name = "") => {
      const m = new Mesh(geo, mat);
      if (name) m.name = name;
      m.position.set(x, y, z);
      scene.add(m);
      return m;
    };

    const zStart = 14;
    const zEnd = goalZ - 30;
    const len = zStart - zEnd;
    const zMid = (zStart + zEnd) / 2;

    put(box(4000, 0.4, 4000), sand, 0, -0.65, zMid, "sand");
    put(box(6.4, 0.5, len), travertine, 0, -0.25, zMid, "causeway");
    put(box(6.7, 0.12, len), terracotta, 0, -0.42, zMid, "causeway_trim");
    // Lane inlays and cross joints (speed parallax)
    for (const lx of [-1, 1]) put(box(0.06, 0.012, len), terracotta, lx * LANE_W * 0.5, 0.006, zMid);
    const joint = box(6.4, 0.012, 0.07);
    for (let z = zStart; z > zEnd; z -= 4) put(joint, terracotta, 0, 0.006, z);

    // Colonnades and cypress along both sides
    const col = new CylinderGeometry(0.34, 0.38, 5.6, 20);
    const cap = box(0.95, 0.24, 0.95);
    const base = box(0.95, 0.3, 0.95);
    const tree = new CylinderGeometry(0.16, 0.55, 4.4, 14);
    const pot = box(1.1, 0.7, 1.1);
    for (const side of [-1, 1]) {
      for (let z = zStart; z > zEnd; z -= 8) {
        put(base, stoneWarm, side * 5.0, -0.25, z);
        put(col, stoneWarm, side * 5.0, 2.7, z);
        put(cap, terracotta, side * 5.0, 5.62, z);
      }
      put(box(0.9, 0.55, len), stoneWarm, side * 5.0, 6.0, zMid);
      for (let z = zStart - 4; z > zEnd; z -= 16) {
        put(pot, terracotta, side * 7.4, -0.1, z);
        put(tree, cypress, side * 7.4, 2.4, z);
      }
    }

    // Obstacle rows
    const hedgeG = box(1.6, 2.1, 0.9);
    const hedgeBase = box(1.7, 0.25, 1.0);
    const wallG = box(1.7, 1.0, 0.8);
    const wallCap = box(1.74, 0.06, 0.84);
    const barG = box(6.2, 0.14, 0.18);
    const postG = box(0.22, 0.9, 0.22);
    rows.length = 0;
    plans.forEach((p, i) => {
      const row: Row = { z: p.z, kind: p.kind, free: p.free, obs: [], done: false, hit: false, sliderCenter: p.sliderCenter, phase: i * 1.7 };
      for (const b of p.blocked) {
        const x = b.lane * LANE_W;
        if (b.kind === "hedge") {
          const m = put(hedgeG, cypress, x, 1.3, p.z, `hedge_${i}`);
          const e = put(hedgeBase, terracotta, x, 0.125, p.z);
          row.obs.push({ mesh: m, extra: [e], kind: "hedge", lane: b.lane, x, w: 1.6, top: 2.35, depth: 0.9 });
        } else if (b.kind === "block") {
          const m = put(wallG, terracotta, x, 0.5, p.z, `wall_${i}`);
          const e = put(wallCap, brass, x, 1.03, p.z);
          row.obs.push({ mesh: m, extra: [e], kind: "block", lane: b.lane, x, w: 1.7, top: 1.06, depth: 0.8 });
        } else if (b.kind === "bar") {
          const m = put(barG, brass, 0, 0.55, p.z, `bar_${i}`);
          const e1 = put(postG, terracotta, -3.25, 0.45, p.z);
          const e2 = put(postG, terracotta, 3.25, 0.45, p.z);
          row.obs.push({ mesh: m, extra: [e1, e2], kind: "bar", lane: 0, x: 0, w: 6.2, top: 0.62, depth: 0.2 });
        } else {
          const m = put(wallG, terracotta, p.sliderCenter, 0.5, p.z, `slider_${i}`);
          const e = put(wallCap, brass, p.sliderCenter, 1.03, p.z);
          row.obs.push({ mesh: m, extra: [e], kind: "slider", lane: 0, x: p.sliderCenter, w: 1.7, top: 1.06, depth: 0.8 });
        }
      }
      rows.push(row);
    });

    // Finish arch
    const archCol = box(1.0, 7.0, 1.0);
    put(archCol, stoneWarm, -4.0, 3.3, goalZ - 2);
    put(archCol, stoneWarm, 4.0, 3.3, goalZ - 2);
    put(box(9.4, 0.9, 1.2), stoneWarm, 0, 7.2, goalZ - 2);
    put(box(9.0, 0.2, 1.28), terracotta, 0, 6.68, goalZ - 2);
    put(box(6.4, 0.02, 0.5), brass, 0, 0.01, goalZ);

    // Rings
    const ringG = new TorusGeometry(0.34, 0.07, 12, 28);
    ringMeshes = ringPos.map(([x, y, z], k) => {
      const m = new Mesh(ringG, brass);
      m.name = `ring_${k}`;
      m.position.set(x, y, z);
      scene.add(m);
      return m;
    });
    ringTaken = ringPos.map(() => false);

    // Finish celebration spheres (physical, parked below the world until the finish)
    const park = put(box(20, 0.4, 20), stoneWarm, 0, -40, goalZ);
    park.physics = "fixed";
    const marbleG = new SphereGeometry(0.22, 18, 10);
    const marbleMats = [terracotta, brass, travertine, cypress, glaze];
    marbles = [];
    for (let i = 0; i < 40; i++) {
      const m = new Mesh(marbleG, marbleMats[i % marbleMats.length]);
      m.position.set((i % 8) * 0.6 - 2.1, -39.4, goalZ + Math.floor(i / 8) * 0.6 - 1.2);
      m.physics = { type: "dynamic", density: 500, friction: 0.4, restitution: 0.7, ccd: true };
      scene.add(m);
      marbles.push(m);
    }

    player = new Mesh(new SphereGeometry(R, 40, 20), glaze);
    player.name = "player";
    scene.add(player);
    band = new Mesh(new TorusGeometry(R + 0.012, 0.04, 12, 40), brass);
    scene.add(band);

    pos.set(0, R, 0);
    vy = 0;
    lane = 0;
    speed = 0;
    started = false;
    fast = false;
    goal = false;
    rings = hits = cleared = passed = jumps = laneChanges = 0;
    t = 0;
    camPos.set(0, 3.4, 6.8);
    camLook.set(0, 0.9, -9);

    const camera = (camRef = new PerspectiveCamera(50, 16 / 9, 0.1, 3000));
    camera.position.copy(camPos);
    camera.lookAt(camLook);
    camera.setManualExposure(13.2);
    scene.add(camera);
    return { scene, camera, options: { name: "solaris-run", width: 1920, height: 1080, preset: "preview" as const } };
  },
  on: {
    go() {
      started = true;
      log("go");
    },
    left() {
      if (goal) return;
      if (lane > -1) {
        lane--;
        laneChanges++;
      }
      log("cmd", { cmd: "left" });
    },
    right() {
      if (goal) return;
      if (lane < 1) {
        lane++;
        laneChanges++;
      }
      log("cmd", { cmd: "right" });
    },
    jump() {
      if (goal) return;
      if (grounded()) {
        vy = JUMP_V;
        jumps++;
      }
      log("cmd", { cmd: "jump" });
    },
    escalate() {
      if (!fast) {
        fast = true;
        fastT = t;
      }
      log("escalate");
    },
  },
  frame(f: FrameContext<unknown>) {
    const dt = Math.min(f.dt, 0.05);
    t += dt;

    // Speed: ramps to target; a hit knocks it down and it recovers.
    const target = goal ? 0 : started ? (fast ? FAST_SPEED : BASE_SPEED) : 0;
    const accel = goal ? 6 : 3.2;
    speed += Math.sign(target - speed) * Math.min(Math.abs(target - speed), accel * dt);
    pos.z -= speed * dt;

    // Lateral and vertical motion
    pos.x += (lane * LANE_W - pos.x) * Math.min(1, dt * 12);
    vy -= GRAVITY * dt;
    pos.y += vy * dt;
    if (pos.y < R) {
      pos.y = R;
      vy = 0;
    }

    // Golden-hour sweep after escalation
    if (fast && sunRef && camRef) {
      const u = Math.min(1, (t - fastT) / 3);
      sunRef.setSunAngles(26 - 14 * u, -32 - 14 * u);
      sunRef.intensity = 52000 - 20000 * u;
      sunRef.color.setRGB(1.0, 0.91 - 0.12 * u, 0.8 - 0.28 * u);
      camRef.setManualExposure(13.2 - 1.0 * u);
    }

    // Obstacles: sliders move; collisions; row bookkeeping
    for (const row of rows) {
      if (row.kind === "slider") {
        const x = row.sliderCenter + Math.sin(t * ((2 * Math.PI) / 2.4) + row.phase) * (LANE_W / 2);
        for (const o of row.obs) {
          if (o.kind !== "slider") continue;
          o.x = x;
          o.mesh.position.x = x;
          for (const e of o.extra) e.position.x = x;
        }
      }
      if (row.done) continue;
      if (Math.abs(pos.z - row.z) < 0.9) {
        for (const o of row.obs) {
          if (row.hit) break;
          if (Math.abs(pos.z - row.z) > o.depth / 2 + R * 0.8) continue;
          if (Math.abs(pos.x - o.x) > o.w / 2 + R * 0.55) continue;
          if (pos.y - R >= o.top - 0.05) continue;
          row.hit = true;
          hits++;
          speed *= 0.55;
          vy = Math.max(vy, 3.5);
          log("hit", { row: rows.indexOf(row), obstacle: o.kind });
        }
      }
      if (pos.z < row.z - 1.0) {
        row.done = true;
        passed++;
        if (!row.hit) cleared++;
        log("row", { row: passed - 1, kind: row.kind, ok: !row.hit });
      }
    }

    // Rings
    for (let k = 0; k < ringMeshes.length; k++) {
      if (ringTaken[k]) continue;
      const [rx, ry, rz] = ringPos[k];
      if (rz - pos.z > 2) continue; // behind the camera side
      if (Math.abs(pos.z - rz) < 0.7 && Math.abs(pos.x - rx) < 0.9 && Math.abs(pos.y - ry) < 1.2) {
        ringTaken[k] = true;
        ringMeshes[k].visible = false;
        rings++;
        log("ring", { ring: k });
      }
    }

    // Finish
    if (!goal && pos.z <= goalZ) {
      goal = true;
      const v = new Vector3();
      const w0 = new Vector3();
      marbles.forEach((m, i) => {
        const a = (i / marbles.length) * Math.PI * 2;
        m.position.set(Math.cos(a) * 0.6, 3.0 + (i % 4) * 0.3, goalZ - 4 + Math.sin(a) * 0.6);
        m.setLinearVelocity(v.set(Math.cos(a) * (2 + (i % 5)), 5 + (i % 3) * 1.5, Math.sin(a) * (2 + (i % 5)) + 1.5));
        m.setAngularVelocity(w0);
      });
      log("goal");
    }

    if (player && band) {
      player.position.copy(pos);
      player.rotation.x -= (speed * dt) / R;
      band.position.copy(pos);
      band.rotation.x = player.rotation.x;
    }

    const eye = new Vector3(pos.x * 0.55, 3.4 + (pos.y - R) * 0.35, pos.z + 6.8);
    const look = new Vector3(pos.x * 0.5, 0.9, pos.z - 9);
    camPos.lerp(eye, Math.min(1, dt * 5));
    camLook.lerp(look, Math.min(1, dt * 6));
    if (camRef) {
      camRef.position.copy(camPos);
      camRef.lookAt(camLook);
    }
  },
});
