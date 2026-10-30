import { expect, test } from "bun:test";
import { competingProcesses, type LoadProcess } from "../bench/load";

test("load gate excludes the benchmark wrapper and descendants, not a foreign process tree", () => {
    const processes: LoadProcess[] = [
        { pid: 30, ppid: 20, cpu: 94.1, args: "python testspeed-child" },
        { pid: 40, ppid: 1, cpu: 15, args: "python foreign-work" },
        { pid: 10, ppid: 1, cpu: 20, args: "bash bench/qualify.sh warp" },
        { pid: 20, ppid: 10, cpu: 2, args: "python bench/warp.py" },
        { pid: 41, ppid: 40, cpu: 5, args: "python foreign-child" },
    ];
    const oldCpu = processes.filter((p) => p.pid !== 20).reduce((sum, p) => sum + p.cpu, 0);
    const competing = competingProcesses(processes, 10);
    expect(oldCpu).toBeGreaterThan(100);
    expect(competing.reduce((sum, p) => sum + p.cpu, 0)).toBe(20);
    expect(competing.map((p) => p.pid)).toEqual([40, 41]);
    expect(competing[0]!.args).toBe("python foreign-work");
});
