import { test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import {
    materializePristine,
    OFFICIAL_SOURCE_URL,
    verifyPristine,
    verifyReachable,
} from "box3d-oracle/bin/oracle";
import { install } from "../scripts/toolchain";
import { CONTACT_FLOATS, HULL_WORDS, SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS } from "../src/scene";
import { BOX3D_SHA } from "./step-oracle";

function run(args: string[]) {
    const result = Bun.spawnSync(args);
    if (result.exitCode !== 0)
        throw new Error(
            `${args.join(" ")}\n${result.stdout.toString()}${result.stderr.toString()}`,
        );
    return result.stdout.toString();
}

function productionContacts(fixture: string) {
    const [geometry, ...cases] = fixture
        .trim()
        .split("\n")
        .map((line) => line.trim().split(/\s+/).map(Number));
    const hulls = Uint32Array.from(geometry);
    if (hulls.length !== HULL_WORDS) throw new Error("Bad scalar hull fixture");
    const close = (a: number, b: number, where: string) => {
        if (!(Math.abs(a - b) <= 2e-5)) throw new Error(`${where}: CUDA ${a}, scalar ${b}`);
    };
    for (const [kind, x, y, z, qx, qy, qz, qw, count, nx, ny, nz, ...points] of cases) {
        const shapes = new Float32Array(2 * SHAPE_FLOATS);
        const shapeIds = new Uint32Array(shapes.buffer);
        shapeIds.set([0, SHAPE_KIND.box]);
        shapes.set([0.65, 0.31, 0.52], 8);
        shapeIds.set([1, kind ? SHAPE_KIND.hull : SHAPE_KIND.box, 0], SHAPE_FLOATS);
        if (kind)
            shapes[SHAPE_FLOATS + 7] = 0.6; // conservative sphere about the cylinder origin
        else shapes.set([0.41, 0.52, 0.28], SHAPE_FLOATS + 8);
        shapes[SHAPE_FLOATS + 11] = 0.05;
        const bodies = new Float32Array(2 * BODY_FLOATS);
        bodies[7] = bodies[23] = 1;
        bodies.set([x, y, z, 0, qx, qy, qz, qw], BODY_FLOATS);
        bodies.set([x, y, z], BODY_FLOATS + 60);
        bodies[BODY_FLOATS + 23] = bodies[BODY_FLOATS + 24] = 1;
        const contacts = new Uint32Array(CONTACT_FLOATS);
        contacts.set([0, 1, 0xffffffff, 0, 0, 1]);
        const batch = new CudaRagdollBatch(1, {
            gravity: [0, -10, 0],
            bodyCount: 2,
            jointCount: 0,
            colors: [0],
            bodies,
            joints: new Float32Array(),
            contacts,
            shapes,
            hulls,
            contactColors: [0],
            dynamicContacts: true,
        });
        try {
            batch.step({ substep: 0, stage: "velocities" });
            const row = batch.rows().contacts;
            const floats = new Float32Array(row.buffer, row.byteOffset, row.length);
            if (row[3] !== count)
                throw new Error(`hull kind ${kind}: CUDA ${row[3]} points, scalar ${count}`);
            for (const [axis, normal] of [nx, ny, nz].entries())
                close(floats[12 + axis], normal, `normal ${axis}`);
            for (let i = 0; i < count; i++) {
                const o = 52 + 16 * i,
                    p = 5 * i;
                for (let k = 0; k < 3; k++)
                    close(floats[o + k], points[p + k], `point ${i}, axis ${k}`);
                close(floats[o + 14], points[p + 3], `separation ${i}`);
                if (floats[o + 13] !== points[p + 4])
                    throw new Error(`point ${i}: feature ID differs`);
            }
        } finally {
            batch.dispose();
        }
    }
}

(cudaAvailable() ? test : test.skip)(
    "cuda: hull SAT cold and warm manifolds match pinned scalar Box3D in both FMAD modes",
    async () => {
        const work = mkdtempSync(join(tmpdir(), "hull-hull-"));
        try {
            const repository = join(work, "official.git");
            verifyReachable(OFFICIAL_SOURCE_URL, BOX3D_SHA, repository);
            const source = materializePristine(repository, BOX3D_SHA);
            verifyPristine(source, BOX3D_SHA);
            const build = join(work, "build");
            run([
                "cmake",
                "-S",
                source,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBOX3D_DISABLE_SIMD=ON",
                "-DBOX3D_SAMPLES=OFF",
                "-DBOX3D_BENCHMARKS=OFF",
                "-DBOX3D_DOCS=OFF",
                "-DBOX3D_UNIT_TESTS=OFF",
            ]);
            run(["cmake", "--build", build, "--target", "box3d", "--parallel", "4"]);
            const prefix = await install();
            const headers = join(
                dirname(require.resolve("node-api-headers/package.json")),
                "include",
            );
            for (const fmad of [true, false]) {
                const binary = join(work, `hull-hull-${fmad}`);
                run([
                    join(prefix, "bin/nvcc"),
                    "-O3",
                    "-std=c++17",
                    "-arch=compute_86",
                    `--fmad=${fmad}`,
                    "-Xcompiler=-ffp-contract=off,-ffunction-sections,-fdata-sections",
                    "-Xlinker=--gc-sections",
                    `-I${headers}`,
                    `-I${join(source, "include")}`,
                    `-I${join(source, "src")}`,
                    `-L${join(prefix, "lib")}`,
                    `-Xlinker=-rpath,${join(prefix, "lib")}`,
                    join(import.meta.dir, "hull-hull.cuda.cu"),
                    join(build, "src/libbox3d.a"),
                    "-o",
                    binary,
                ]);
                console.log(`FMAD ${fmad}: ${run([binary]).trimEnd()}`);
                if (fmad) productionContacts(run([binary, "integration"]));
            }
        } finally {
            rmSync(work, { recursive: true, force: true });
        }
    },
    180_000,
);
