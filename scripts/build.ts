import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { install } from "./toolchain";

const root = join(import.meta.dir, "..");
const prefix = await install();
const headers = join(dirname(require.resolve("node-api-headers/package.json")), "include");
mkdirSync(join(root, "build"), { recursive: true });
for (const fmad of [true, false]) {
    const command = [
        join(prefix, "bin/nvcc"),
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler=-fPIC",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_89,code=[sm_89,compute_89]",
        `-fmad=${fmad}`,
        "-prec-div=true",
        "-prec-sqrt=true",
        "-ftz=false",
        `-I${headers}`,
        `-L${join(prefix, "lib")}`,
        `-Xlinker=-rpath,${join(prefix, "lib")}`,
        "-o",
        join(root, fmad ? "build/step.node" : "build/step-nofmad.node"),
        join(root, "native/step.cu"),
    ];
    const child = Bun.spawn(command, { stdout: "inherit", stderr: "inherit" });
    if ((await child.exited) !== 0) process.exit(1);
}
