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
import { cudaAvailable } from "../src/cuda";
import { BOX3D_SHA } from "./step-oracle";

function run(args: string[]) {
    const result = Bun.spawnSync(args);
    if (result.exitCode !== 0)
        throw new Error(
            `${args.join(" ")}\n${result.stdout.toString()}${result.stderr.toString()}`,
        );
    return result.stdout.toString();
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
            }
        } finally {
            rmSync(work, { recursive: true, force: true });
        }
    },
    180_000,
);
