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
