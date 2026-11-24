// Cook Box3D's hull topology for engine-free CUDA rows. Run with bun.
import { createApp } from "@dylanebert/shallot";
import { createHull, type HullData, makeBoxHull } from "@dylanebert/shallot/standard/physics";
import { berkeleyModel } from "../src/berkeley-rows";
import { Go1Plugin } from "../src/go1";
import { go1Model } from "../src/go1-rows";
import { op3Model } from "../src/op3-rows";

const app = await createApp({ defaults: false, plugins: [Go1Plugin] });
const vec = ({ x, y, z }: { x: number; y: number; z: number }) => [x, y, z];
function pack(h: HullData) {
    if (h.vertexCount > 64 || h.faceCount > 64 || h.edgeCount > 256)
        throw new Error("Menagerie hull exceeds CUDA topology limits");
    return {
        center: vec(h.center),
        innerRadius: h.innerRadius,
        points: h.points.map(vec),
        planes: h.planes.map(({ normal, offset }) => [...vec(normal), offset]),
        vertexEdges: h.vertices.map(({ edge }) => edge),
        faceEdges: h.faces.map(({ edge }) => edge),
        edges: h.edges.map(({ origin, face, next, twin }, i) => {
            if (twin !== (i ^ 1)) throw new Error("CUDA hull expects paired half-edges");
            return [origin, face, next];
        }),
    };
}
try {
    const entries = [["box", pack(makeBoxHull(1, 1, 1, app.world))]] as [
        string,
        ReturnType<typeof pack>,
    ][];
    for (const [prefix, model] of Object.entries({
        go1: go1Model(),
        berkeley: berkeleyModel(),
        op3: op3Model(),
        "op3-race": op3Model(1.83),
    })) {
        for (const body of model) {
            for (const g of body.geometries) {
                if (g.kind !== "hull") continue;
                const points = g.points.map(([x, y, z]) => ({ x, y, z }));
                const h = createHull(points, 64, app.world);
                if (!h) throw new Error(`Could not cook ${g.name}`);
                entries.push([`${prefix}/${g.name}`, pack(h)]);
            }
        }
    }
    await Bun.write(
        new URL("../src/menagerie-hulls.json", import.meta.url),
        `{\n${entries.map(([k, v]) => `${JSON.stringify(k)}:${JSON.stringify(v)}`).join(",\n")}\n}\n`,
    );
} finally {
    await app.dispose();
}
