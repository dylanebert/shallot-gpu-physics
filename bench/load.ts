import { execFileSync } from "node:child_process";
import os from "node:os";

export interface LoadProcess {
    pid: number;
    ppid: number;
    cpu: number;
    args: string;
}

/** Exclude the explicitly identified benchmark wrapper and its complete process tree. */
export function competingProcesses(processes: LoadProcess[], rootPid: number): LoadProcess[] {
    const own = new Set([rootPid]);
    let previous = 0;
    while (previous !== own.size) {
        previous = own.size;
        for (const p of processes) if (own.has(p.ppid)) own.add(p.pid);
    }
    return processes
        .filter((p) => !own.has(p.pid))
        .toSorted((a, b) => b.cpu - a.cpu)
        .slice(0, 5);
}

/** ps %CPU is the OS process CPU estimate, not an instantaneous utilization counter. */
export function hostLoad() {
    // Qualification jobs set this to their wrapper PID; standalone runs own their descendants.
    const rootPid = Number(process.env.BENCH_ROOT_PID ?? process.pid);
    if (!Number.isSafeInteger(rootPid) || rootPid < 1) throw new Error("Invalid BENCH_ROOT_PID");
    const all = execFileSync("ps", ["-axo", "pid=,ppid=,%cpu=,args="])
        .toString()
        .trim()
        .split("\n")
        .map((line) => {
            const match = line.trim().match(/^(\d+)\s+(\d+)\s+([\d.]+)\s+(.+)$/)!;
            return {
                pid: Number(match[1]),
                ppid: Number(match[2]),
                cpu: Number(match[3]),
                args: match[4]!,
            };
        });
    const processes = competingProcesses(all, rootPid);
    return {
        time: new Date().toISOString(),
        load1: os.loadavg()[0],
        benchmarkRootPid: rootPid,
        processes,
        competingCpu: processes.reduce((sum, p) => sum + p.cpu, 0),
    };
}
