// Shrink a .glb for the web and split it in PARTS: node viewer/compress.mjs viewer/w3.glb writes w3_pad.glb and so on, then removes w3.glb
// Positions become 16-bit, normals 8-bit, then everything is packed with meshopt. No vertex or triangle is removed.
import { spawnSync } from "node:child_process";
import { statSync, unlinkSync } from "node:fs";
import { NodeIO, PropertyType } from "@gltf-transform/core";
import { EXTMeshoptCompression, KHRMeshQuantization } from "@gltf-transform/extensions";
import { prune, quantize, reorder } from "@gltf-transform/functions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";

// 16 bits spread over a mesh this wide (m) are steps of about 5 mm. Wider ones (sea, beach, soil: 120 km) keep exact positions.
const MAX_WIDTH = 300;
const MAX_ERROR = 0.005;
// Their positions are only rounded, to these steps (m; x, height, z): the zeros that leaves pack well. Height is finer, to keep thin layers apart.
const WIDE_STEP = [1 / 256, 1 / 2048, 1 / 256];

// The viewer loads the parts in this order, so the opening view comes first. "rest" gets every model that is not listed.
const PARTS = {
  pad: ["tower", "mount", "booster", "site", "apron", "leftside", "buildings"],
  farm: ["farm", "rackfield", "farm1", "tower1", "pad1", "asu"],
  rest: null,
};
const listed = Object.values(PARTS).flatMap(names => names ?? []);

const file = process.argv[2];
await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
const io = new NodeIO()
  .registerExtensions([EXTMeshoptCompression, KHRMeshQuantization])
  .registerDependencies({ "meshopt.encoder": MeshoptEncoder, "meshopt.decoder": MeshoptDecoder });

const meshNodes = doc => doc.getRoot().listNodes().filter(n => n.getMesh());
const positions = node => node.getMesh().listPrimitives().map(p => p.getAttribute("POSITION"));

function width(accessor) {
  const lo = accessor.getMin([]), hi = accessor.getMax([]);
  return Math.max(...hi.map((h, i) => h - lo[i]));
}

// x, y, z of every vertex in one flat array: an array per vertex runs out of memory on a scene this size
function worldPoints(node) {
  const m = node.getWorldMatrix(), accessors = positions(node), e = [];
  const points = new Float64Array(3 * accessors.reduce((n, a) => n + a.getCount(), 0));
  let at = 0;
  for (const a of accessors) {
    for (let i = 0; i < a.getCount(); i++) {
      const [x, y, z] = a.getElement(i, e);
      for (let k = 0; k < 3; k++) points[at++] = m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k];
    }
  }
  return points;
}

function rounded(accessor) {
  const a = accessor.clone(), e = [];
  for (let i = 0; i < a.getCount(); i++) a.setElement(i, a.getElement(i, e).map((v, k) => Math.round(v / WIDE_STEP[k]) * WIDE_STEP[k]));
  return a;
}

async function writePart(out, names) {
  const doc = await io.read(file);
  for (const n of doc.getRoot().listScenes().flatMap(s => s.listChildren())) {
    const name = n.getName().replace("GRP_", "");
    if (names ? names.includes(name) : !listed.includes(name)) continue;
    n.traverse(child => child.dispose());
  }
  await doc.transform(prune({ keepAttributes: true, keepSolidTextures: true }));
  await doc.transform(reorder({ encoder: MeshoptEncoder }));
  const original = new Map(meshNodes(doc).map(n => [n.getName(), worldPoints(n)]));
  const wide = meshNodes(doc)
    .filter(n => positions(n).some(a => width(a) > MAX_WIDTH))
    .map(n => ({ node: n, matrix: n.getMatrix(), exact: positions(n).map(rounded) }));
  await doc.transform(quantize({ quantizePosition: 16, quantizeNormal: 8, cleanup: false }));
  for (const { node, matrix, exact } of wide) {
    node.setMatrix(matrix);
    node.getMesh().listPrimitives().forEach((p, i) => p.setAttribute("POSITION", exact[i]));
  }
  await doc.transform(prune({ propertyTypes: [PropertyType.ACCESSOR], keepAttributes: true }));
  doc.createExtension(EXTMeshoptCompression)
    .setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.QUANTIZE });
  const packed = await io.writeBinary(doc);

  // Read it back and compare every vertex before replacing the file
  let worst = 0, vertices = 0;
  const unpacked = new Map(meshNodes(await io.readBinary(packed)).map(n => [n.getName(), worldPoints(n)]));
  for (const [name, points] of original) {
    const now = unpacked.get(name);
    if (now?.length !== points.length) throw new Error(`${name} lost vertices in compression`);
    vertices += points.length / 3;
    for (let i = 0; i < points.length; i += 3) {
      const moved = Math.hypot(points[i] - now[i], points[i + 1] - now[i + 1], points[i + 2] - now[i + 2]);
      if (!(moved <= worst)) worst = moved; // also keeps NaN, which then fails the test below
    }
  }
  if (!(worst <= MAX_ERROR)) throw new Error(`compression moved a vertex by ${worst.toFixed(4)} m`);
  await io.write(out, doc);
  return { size: statSync(out).size, worst, vertices };
}

// Each part gets a process of its own: three in one process run into the memory limit of scripts/slot.sh
const part = process.argv[3];
if (part) {
  const out = file.replace(".glb", `_${part}.glb`);
  const { size, worst, vertices } = await writePart(out, PARTS[part]);
  if (!vertices) throw new Error(`${out} is empty`);
  console.log(`COMPRESSED ${out} ${(size / 1e6).toFixed(1)} MB, ${vertices} vertices moved at most ${(worst * 1000).toFixed(1)} mm`);
} else {
  const before = statSync(file).size;
  for (const name of Object.keys(PARTS)) {
    const { status, signal } = spawnSync(process.execPath, [process.argv[1], file, name], { stdio: "inherit" });
    if (status !== 0) throw new Error(`compressing part "${name}" failed (${signal ?? status})`);
  }
  unlinkSync(file);
  console.log(`was ${(before / 1e6).toFixed(1)} MB`);
}
