import { execFileSync } from "node:child_process";
import os from "node:os";
import { basename } from "node:path";

/** ps %CPU is the OS process CPU estimate, not an instantaneous utilization counter. */
export function hostLoad() {
    const processes = execFileSync("ps", ["-axo", "pid=,%cpu=,comm="])
        .toString()
        .trim()
        .split("\n")
        .map((line) => {
            const match = line.trim().match(/^(\d+)\s+([\d.]+)\s+(.+)$/)!;
            return { pid: Number(match[1]), cpu: Number(match[2]), command: match[3]! };
        })
        .filter((p) => p.pid !== process.pid && basename(p.command) !== "ps")
        .toSorted((a, b) => b.cpu - a.cpu)
        .slice(0, 5);
    return {
        time: new Date().toISOString(),
        load1: os.loadavg()[0],
        processes,
        competingCpu: processes.reduce((sum, p) => sum + p.cpu, 0),
    };
}
