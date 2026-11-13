import { expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readNullScores } from "./step-oracle-world";

test("concurrent null-score publishers never share a temporary file", async () => {
    const cache = mkdtempSync(join(tmpdir(), "null-publication-"));
    try {
        const script = `
            import { writeNullScores, readNullScores } from ${JSON.stringify(join(import.meta.dir, "step-oracle-world.ts"))};
            const scores = Array.from({length: 947}, () => [0, 1]);
            for (let i = 0; i < 200; i++) {
                writeNullScores(${JSON.stringify(cache)}, "same", scores);
                if (readNullScores(${JSON.stringify(cache)}, "same").length !== 947) throw new Error("partial scores");
            }
        `;
        const children = Array.from({ length: 2 }, () =>
            Bun.spawn(["bun", "--eval", script], { stdout: "pipe", stderr: "pipe" }),
        );
        const results = await Promise.all(
            children.map(async (child) => ({
                err: await new Response(child.stderr).text(),
                exit: await child.exited,
            })),
        );
        for (const result of results) expect(result.exit, result.err).toBe(0);
        expect(readNullScores(cache, "same")).toHaveLength(947);
    } finally {
        rmSync(cache, { recursive: true, force: true });
    }
}, 10_000);
