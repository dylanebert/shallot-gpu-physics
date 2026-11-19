import { expect, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { humanoidRows } from "../src/humanoid";
import { BODY_FLOATS } from "../src/scene";
import { HUMANOID_BACKENDS } from "./humanoid-backend";
import { BOX3D_SHA, humanoidScene, openStepOracle, portResult, portState } from "./step-oracle";

/** Far enough that an ulp of a coordinate, 7.6e-6 m, dwarfs the port's rounding of a contact's
 * frame shift, and within the 100 m ground box. */
const OFFSET = 64;
const STEPS = 60;

// A contact's anchor B is its anchor A shifted by the bodies' origins and centers, which Box3D takes
// as the origins' exact difference first. WGSL lets a driver reassociate the sum, and the A10G's put an
// ulp of the coordinate into anchor B (5e-7 at 8 m in the humanoid's full hold); the port's origin,
// derived where Box3D reads its stored one, can round to a neighbouring coordinate. Between two bodies
// far from the origin, the shift, port against upstream's step from the port's state, keeps the
// precision of its own magnitude.
for (const backend of HUMANOID_BACKENDS) {
    const run = backend.skip ? test.skip : test;
    run(
        `${backend.name}: humanoid ${OFFSET} m from the world origin: every self contact's anchor B less anchor A equals upstream's within 1e-6 m`,
        async () => {
            const rows = humanoidRows();
            // Centers and origins moved alike; the stored origin is the authored position, as in Box3D.
            for (let b = 1; b < rows.bodyCount; b++)
                for (const lane of [0, 60])
                    rows.bodies[b * BODY_FLOATS + lane] = Math.fround(
                        rows.bodies[b * BODY_FLOATS + lane] + OFFSET,
                    );
            const scene = humanoidScene();
            scene.bodies = scene.bodies.map((b, i) =>
                i === 0
                    ? b
                    : { ...b, position: [b.position[0] + OFFSET, b.position[1], b.position[2]] },
            );
            const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
            const batch = await backend.open(1, undefined, rows);
            let previous = oracle.initial;
            let worst = 0,
                points = 0;
            try {
                for (let step = 1; step <= STEPS; step++) {
                    const state = portState(rows, await batch.rows(), 0, 0, previous);
                    const upstream = await oracle.step(state);
                    batch.step();
                    const port = portResult(rows, await batch.rows(), 0).result;
                    for (const c of upstream.contacts) {
                        // Against the ground, upstream's own sum rounds at the coordinate's magnitude.
                        if (scene.shapes[c.shapeA].body === 0) continue;
                        const pm = port.contacts.find((d) => d.id === c.id)?.manifold;
                        c.manifold?.points.forEach((p, k) => {
                            const q = pm!.points[k];
                            const error = Math.hypot(
                                ...[0, 1, 2].map(
                                    (i) =>
                                        q.anchorB[i] - q.anchorA[i] - (p.anchorB[i] - p.anchorA[i]),
                                ),
                            );
                            worst = Math.max(worst, error);
                            points++;
                        });
                    }
                    previous = upstream;
                }
                console.log(
                    JSON.stringify({
                        adapter: batch.adapter,
                        offset: OFFSET,
                        steps: STEPS,
                        points,
                        worst,
                    }),
                );
                expect(points).toBeGreaterThan(0);
                expect(worst).toBeLessThanOrEqual(1e-6);
            } finally {
                batch.dispose();
                oracle.close();
            }
        },
        Math.max(TIMEOUT.gpu, 120_000),
    );
}
