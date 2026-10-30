import { expect, test } from "bun:test";
import { competingProcesses, intervalProcesses, type LoadProcess } from "../bench/load";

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

test("interval CPU retains exited work and counts processes born in the interval", () => {
    const row = (pid: number, seconds: number, ppid = 1) => ({
        pid,
        ppid,
        key: `${pid}/start`,
        cpu: 100,
        cpuSeconds: seconds,
        args: `process ${pid}`,
    });
    const samples = [
        [row(10, 5), row(20, 0.1)],
        [row(10, 6), row(11, 2, 10), row(20, 0.3), row(30, 0.1)],
        [row(10, 7), row(30, 0.2)],
    ];
    const result = intervalProcesses(samples, 1, 10);
    expect(result.map((p) => p.pid).toSorted()).toEqual([20, 30]);
    expect(result.reduce((s, p) => s + p.cpu, 0)).toBeCloseTo(40, 8);
    const sustained = intervalProcesses([[row(40, 0)], [row(40, 1.1)]], 1, 10);
    expect(sustained[0]!.cpu).toBeCloseTo(110, 8);
    expect(sustained[0]!.lifetimeCpu).toBe(100);
});
