// bun run qualify-oracle [--short]: the oracle's stochastic tiers, each scene's hold and every probe
// judged by the ensemble consistency test (tests/step-oracle.gpu.test.ts), over full schedules or, with
// --short, short ones. Its JSON goes to stdout; its exit is the tests'.
const options = process.argv.slice(2);
const tier = options.includes("--short") ? "short" : "full";
const run = Bun.spawn(
    [
        "bun",
        "test",
        "tests/step-oracle.gpu.test.ts",
        ...options.filter((option) => option !== "--short"),
    ],
    {
        env: { ...process.env, QUALIFY_ORACLE: tier },
        stdio: ["inherit", "inherit", "inherit"],
    },
);
process.exit(await run.exited);

export {};
