import { execFileSync } from "node:child_process";
import os from "node:os";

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
        .filter((p) => p.pid !== process.pid && !p.command.endsWith("/ps"))
        .toSorted((a, b) => b.cpu - a.cpu)
        .slice(0, 5);
    return {
        time: new Date().toISOString(),
        load1: os.loadavg()[0],
        processes,
        competingCpu: processes.reduce((sum, p) => sum + p.cpu, 0),
    };
}

export async function quietSample<T>(label: string, run: () => Promise<T>): Promise<T> {
    let waiting = false;
    for (;;) {
        const start = hostLoad();
        if (start.competingCpu > 100) {
            if (!waiting)
                console.log(
                    `Waiting for competing top-five ps %CPU <= 100 before ${label}: ${JSON.stringify(start)}`,
                );
            waiting = true;
            await Bun.sleep(1000);
            continue;
        }
        waiting = false;
        const value = await run();
        const end = hostLoad();
        // Load average also includes our own workers; use competitors, not that average, to reject.
        const discarded = end.competingCpu > start.competingCpu || end.competingCpu > 100;
        console.log(`load ${JSON.stringify({ label, start, end, discarded })}`);
        if (!discarded) return value;
        console.log(
            `Discarding ${label}: competing top-five ps %CPU rose; rerunning from original starts.`,
        );
    }
}
