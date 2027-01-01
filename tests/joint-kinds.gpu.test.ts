import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { cartpoleRows } from "../src/cartpole-rows";
import { CudaCartpoleBatch, CudaGo1Batch, CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { JOINT_FLOATS } from "../src/rows";
import {
    BOX3D_SHA,
    cartpoleScene,
    compareResults,
    type Errors,
    openStepOracle,
    portResult,
    portState,
} from "./step-oracle";

setDefaultTimeout(10 * TIMEOUT.gpu);

// The step compiles out the joint types a batch was created without, so a row write
// may not introduce one.
test.skipIf(!cudaAvailable())(
    "a joint row write keeps the types the batch was created with",
    () => {
        const batch = new CudaGo1Batch(2);
        try {
            const type = (value: number) => new Float32Array(Uint32Array.of(value).buffer);
            batch.writeJoints(2, type(1));
            for (const value of [0, 2, 3, 4])
                expect(() => batch.writeJoints(2, type(value))).toThrow(
                    "outside the batch's types",
                );
        } finally {
            batch.dispose();
        }
    },
);

// Cartpole plus a filter joint holds {prismatic, revolute, filter}, a set no shipped scene
// holds, so every stage runs the all-types variant, which skips the filter joint: it
// applies nothing, and its row, whose prepared frames hold a sentinel, stays unchanged.
test.skipIf(!cudaAvailable())(
    "a joint-type set outside the shipped scenes' steps as the scene without its filter joint",
    () => {
        const scene = cartpoleRows();
        const joints = new Float32Array((scene.jointCount + 1) * JOINT_FLOATS);
        joints.set(scene.joints);
        joints.set(
            scene.joints.subarray(JOINT_FLOATS, 2 * JOINT_FLOATS),
            scene.jointCount * JOINT_FLOATS,
        );
        const filter = scene.jointCount * JOINT_FLOATS;
        new Uint32Array(joints.buffer)[filter + 2] = 3;
        // qa, qb, ra, rb and dc, then axisX, axisY, axisZ, swingAxis and twistAxis.
        for (const [start, end] of [
            [20, 40],
            [48, 56],
            [76, 88],
        ])
            joints.fill(12345.5, filter + start, filter + end);
        const filtered = { ...scene, jointCount: scene.jointCount + 1, joints };
        const plain = new CudaRagdollBatch(4, scene);
        const other = new CudaRagdollBatch(4, filtered);
        try {
            for (let i = 0; i < 120; i++) {
                plain.step();
                other.step();
            }
            const a = new Float32Array(plain.rows().bodies.buffer);
            const b = new Float32Array(other.rows().bodies.buffer);
            let error = 0;
            for (let i = 0; i < a.length; i++) error = Math.max(error, Math.abs(a[i] - b[i]));
            expect(error).toBeLessThan(1e-5);
            const rows = other.rows().joints;
            const initial = new Uint32Array(joints.buffer);
            const stride = filtered.jointCount * JOINT_FLOATS;
            for (let w = 0; w < 4; w++)
                for (let k = 0; k < JOINT_FLOATS; k++) {
                    // Joint body IDs are batch-global.
                    const offset = k < 2 ? w * scene.bodyCount : 0;
                    expect(rows[w * stride + filter + k]).toBe(initial[filter + k] + offset);
                }
        } finally {
            plain.dispose();
            other.dispose();
        }
    },
);

// Box3D leaves a slider's limit alone beyond a quarter of its range, however fast the slider is.
test.skipIf(!cudaAvailable())(
    "a slider thrown at its limit from afar moves as Box3D's",
    async () => {
        const scene = cartpoleScene();
        const rows = cartpoleRows();
        const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
        const batch = new CudaCartpoleBatch(2);
        try {
            batch.reset(Uint32Array.of(1, 1), Float32Array.of(0.3, 0, 390, 0, -0.3, 0, -390, 0));
            const before = batch.rows();
            batch.step();
            const after = batch.rows();
            for (const world of [0, 1]) {
                const native = await oracle.step(portState(rows, before, world, 0, oracle.initial));
                const { meta, result } = portResult(rows, after, world);
                const errors: Errors = {};
                compareResults(meta, result, { ...native, contacts: [] }, errors);
                for (const [name, error] of Object.entries(errors))
                    expect(error, name).toBeLessThanOrEqual(1);
            }
        } finally {
            batch.dispose();
            oracle.close();
        }
    },
);
