# Contributing

```sh
bun install --frozen-lockfile
bun check
bun run lint
bun run test
```

- Import Shallot only through its public exports; keep buffers and dispatches within WebGPU's default limits.
- `peerDependencies` is the compatibility range; the dev dependency pins the published Shallot used for checks.
- GPU tests run on headless Dawn, refuse missing/null adapters, and check every pose in every world against standard physics at every step. Keep the 1e-3 m / 1e-3 rad tolerances.
- Show a changed assertion red with its behavior broken and record the result in the commit.
- Box3D-derived code retains its attribution and `LICENSE-BOX3D`.
- `bun run bench` measures throughput; it is not a test. A measurement's method and result belong in the commit that records it.

## The step oracle

- Three tiers. `bun run test` draws no randomly rounded run (native chains, sentinels, smoke) and runs on any host within 2 minutes. `bun run qualify-oracle --short`, the loop's check, holds each scene over a short schedule with every probe within 2 minutes. `bun run qualify-oracle` holds the full schedules within 55 minutes, once per candidate that changes the port, the oracle or the statistics, its printed JSON recorded in that commit.
- The stochastic tiers run off the Mac: the port on `dylan-gpu`'s A10G, the runs on `dylan-sandbox`'s cores through `STEP_ORACLE_JUDGE`, a shell command that runs `tests/step-oracle-judge.ts` there over ssh. Each host gets the worktrees by rsync (without `node_modules`), `bun install` and a native Verificarlo (`VERIFICARLO_PREFIX`).
- A host that runs a lane holds it to the Mac's native chains first: `bun tests/chains.ts verify <digests> native` and `... nearest`, bit for bit.
- Profile before optimizing, and change one thing per measurement: a hold's JSON carries wall time by part (`timing`) and the oracle's split (`oracleProfile`; `B3_ORACLE_PROFILE=1` adds the lanes' own), and each change's before and after go in its commit.
- A verdict depends only on its declared inputs: every run is seeded from its key, so a cached result is the one computed fresh, and a hold judged cold, warm or partly warm is bit-equal.
- The 4/948 exchangeable-null bound covers rejection by the two continuous statistics only. No whole-verdict false-red bound including structural checks is established. Keep discrete checks exact: a mismatch fails the scene.
