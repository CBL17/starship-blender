// Shrink a .glb in place for the web: node viewer/compress.mjs viewer/w3.glb
// Positions become 16-bit, normals 8-bit, then everything is packed with meshopt. No vertex or triangle is removed.
import { statSync } from "node:fs";
import { NodeIO, PropertyType } from "@gltf-transform/core";
import { EXTMeshoptCompression, KHRMeshQuantization } from "@gltf-transform/extensions";
import { prune, quantize, reorder } from "@gltf-transform/functions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";

// 16 bits spread over a mesh this wide (m) are steps of about 5 mm. Wider ones (sea, beach, soil: 120 km) keep exact positions.
const MAX_WIDTH = 300;
const MAX_ERROR = 0.005;

const file = process.argv[2];
const before = statSync(file).size;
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

function worldPoints(node) {
  const m = node.getWorldMatrix(), points = [], e = [];
  for (const a of positions(node)) {
    for (let i = 0; i < a.getCount(); i++) {
      const [x, y, z] = a.getElement(i, e);
      points.push([0, 1, 2].map(k => m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k]));
    }
  }
  return points;
}

const doc = await io.read(file);
await doc.transform(reorder({ encoder: MeshoptEncoder }));
const original = new Map(meshNodes(doc).map(n => [n.getName(), worldPoints(n)]));
const wide = meshNodes(doc)
  .filter(n => positions(n).some(a => width(a) > MAX_WIDTH))
  .map(n => ({ node: n, matrix: n.getMatrix(), exact: positions(n).map(a => a.clone()) }));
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
let worst = 0;
const unpacked = new Map(meshNodes(await io.readBinary(packed)).map(n => [n.getName(), worldPoints(n)]));
for (const [name, points] of original) {
  const now = unpacked.get(name);
  if (now?.length !== points.length) throw new Error(`${name} lost vertices in compression`);
  points.forEach((p, i) => { worst = Math.max(worst, Math.hypot(...p.map((v, k) => v - now[i][k]))); });
}
if (!(worst <= MAX_ERROR)) throw new Error(`compression moved a vertex by ${worst.toFixed(4)} m`);
await io.write(file, doc);
console.log(`COMPRESSED ${(before / 1e6).toFixed(1)} -> ${(statSync(file).size / 1e6).toFixed(1)} MB, vertices moved at most ${(worst * 1000).toFixed(1)} mm`);
