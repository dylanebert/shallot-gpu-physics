import { expect, test } from "bun:test";
import { join } from "node:path";
import { exports } from "../package.json";

test("rows and CUDA batches are imported without the engine", async () => {
    for (const entry of ["./rows", "./cuda", "."] as const) {
        const { outputs } = await Bun.build({
            entrypoints: [join(import.meta.dir, "..", exports[entry])],
            target: "bun",
            external: ["@dylanebert/shallot", "@dylanebert/shallot/*"],
        });
        expect((await outputs[0].text()).includes("@dylanebert/shallot"), entry).toBe(
            entry === ".",
        );
    }
});
