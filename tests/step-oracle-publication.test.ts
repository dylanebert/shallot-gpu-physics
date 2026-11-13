import { expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readNullScores, writeNullScores } from "./step-oracle-world";

test("a null-cache hit retains the fresh ensemble's diagnostic locations", () => {
    const cache = mkdtempSync(join(tmpdir(), "null-diagnostics-"));
    try {
        const scores: [number, number][] = [
            [0, 0.5],
            [1, 2],
        ];
        const at = ["joint impulse at joints.0, direct", "body rotation at bodies.1, direct"];
        writeNullScores(cache, "same", scores, at);
        expect(readNullScores(cache, "same")).toEqual({ scores, at });
    } finally {
        rmSync(cache, { recursive: true, force: true });
    }
});

test("concurrent null-score publishers never share a temporary file", async () => {
    const cache = mkdtempSync(join(tmpdir(), "null-publication-"));
    try {
        const script = `
            import { writeNullScores, readNullScores } from ${JSON.stringify(join(import.meta.dir, "step-oracle-world.ts"))};
            const scores = Array.from({length: 947}, () => [0, 1]);
            for (let i = 0; i < 200; i++) {
                writeNullScores(${JSON.stringify(cache)}, "same", scores, Array(947).fill("body center, direct"));
                if (readNullScores(${JSON.stringify(cache)}, "same").scores.length !== 947) throw new Error("partial scores");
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
        expect(readNullScores(cache, "same")!.scores).toHaveLength(947);
    } finally {
        rmSync(cache, { recursive: true, force: true });
    }
}, 10_000);
