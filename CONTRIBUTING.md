# Contributing

```sh
bun install --frozen-lockfile
bun check
bun run lint
bun run test
bun run test:full
```

- `./rows` exports scene rows, models and layouts without importing the engine. Only standard-physics modules import Shallot, through its public exports. Games use Shallot standard physics.
- `peerDependencies` is the compatibility range; the dev dependency pins the published Shallot used for checks.
- CUDA parity tests compare poses in every world against standard physics on their declared schedules. Keep the 1e-3 m / 1e-3 rad tolerances where the tests use them.
- Show a changed assertion red with its behavior broken and record the result in the commit.
- Box3D-derived code retains its attribution and `LICENSE-BOX3D`.
- `bun run bench` measures Go1 CUDA step throughput; it is not a test. A measurement's method and result belong in the commit that records it.

## The CUDA step

- `native/` holds only per-world, per-step compute: the soft-step stages, the drive and subset reset kernels, and the device snapshot and world comparison the tests use. Scenes, models, parameters, row layouts and everything that reads results stay in TypeScript. Plain data crosses: typed-array rows in named TypeScript layouts going in, device buffers between kernels, rows coming out. No scene literal lives in `native/`, and no CUDA source is generated from TypeScript.
- `bun run build` compiles `native/` against the CUDA redistributables pinned in `cuda.json` into `build/step.node`. CUDA tests skip by name outside Linux x64 or when `/dev` has neither a numbered NVIDIA device node nor `nvidiactl`. When either node is present on Linux x64, a missing build or unusable device fails the tests.
- Linked kernels use `CudaGo1Batch.devicePointers()` in the batch's CUDA context on the legacy default stream. Keep the batch alive and do not use the addresses after disposal. Bodies and joints use the world-major `BODY_FLOATS` and `JOINT_FLOATS` rows (joint body IDs are batch-global; joint types are fixed when the batch is created, since the step compiles out the types it lacks); targets are twelve float32 joint angles per world. Reset takes one uint32 mask word per world and four float32 vec4s per non-ground body in world order (origin, orientation quaternion, linear velocity, angular velocity). Write both reset buffers on device before calling `resetFromDevice()`.
- `CudaCartpoleBatch.devicePointers()` uses the same context, stream and body/joint layouts. `forces` is one float32 x-force per world on the cart, held until rewritten. Reset uses one uint32 mask word and one float32 vec4 per world (cart x, pole angle about +z, cart x velocity, pole angular velocity about +z). Write both reset buffers before `resetFromDevice()`; it restores selected template rows and does not clear the mask or change forces.
- `CudaHumanoidBatch.devicePointers()` uses the same context, stream and body/joint layouts. `actions` holds `ACTION_COUNT` float32 values per world, world-major in actuator order, clamped to ±1 by the step and held until rewritten. Write one uint32 mask word per world before `resetFromDevice()`; it restores selected worlds to their template rows and changes neither the mask nor the actions. There is no reset state buffer.
- Go1, cartpole and humanoid device tests use the CUDA entries in `tests/go1-backend.ts`, `tests/cartpole-backend.ts` and `tests/humanoid-backend.ts`.

## The step oracle

- `bun run test` is the loop tier. `bun run test:full` also runs the `*.full.test.ts` files on the A10G before each candidate lands. Neither tier draws randomly rounded runs. On the A10G the loop ran in 92.49 s with the oracle's build cache (`BOX3D_ORACLE_CACHE`) cold and 81.97 s warm, within the 2-minute budget.
- `bun run qualify-oracle --short`, the stochastic loop check, holds cartpole, ragdoll, humanoid and Go1 over short schedules with every probe within 2 minutes, except the ragdoll's ground-friction probe, which first fails at step 39 and runs only with `bun run qualify-oracle`. `bun run qualify-oracle` holds their full schedules within 55 minutes, once per candidate that changes the port, the oracle or the statistics. Record its printed JSON in that commit. Go1's native stage test reports velocity and joint impulse errors above the 1e-3 scaled bound and fails above 1e-2 as a gross-error guard, not a spread claim. Delta errors keep their hard 1e-3 bound. Box3D's velocity integration amplified input float spread about 29× at the calf's 430 rad/s long-axis spin. The Go1 `qualify-oracle` hold judges continuous quantities over whole steps under the box3d-oracle README's contract; it does not score intermediate stage snapshots. The native test still requires exact discrete and shared-row agreement, schedule reach, and the final pose bounds.
- The stochastic tiers run off the Mac: the port on `dylan-gpu`'s A10G, the runs on `dylan-judge`, a host the judge has to itself, through `STEP_ORACLE_JUDGE`, a shell command that runs `tests/step-oracle-judge.ts` there over SSH. The short tier's 2 minutes hold only there: with the judge on a shared host it took 168 s. Rsync the worktrees without `node_modules` or `build`, run `bun install --frozen-lockfile` on each host, and use the native Verificarlo installation (`VERIFICARLO_PREFIX`).
- On Linux, every tier builds the oracle with `CC=clang`: GCC 13 rejects its adapter under `-Werror`.
- A host that runs a lane holds it to the Mac's native chains first: `bun tests/chains.ts verify <digests> native` and `... nearest`, bit for bit.
- Profile before optimizing, and change one thing per measurement: a hold's JSON carries wall time by part (`timing`) and the oracle's split (`oracleProfile`; `B3_ORACLE_PROFILE=1` adds the lanes' own), and each change's before and after go in its commit.
- A verdict depends only on its declared inputs: every run is seeded from its key, so a cached result is the one computed fresh, and a hold judged cold, warm or partly warm is bit-equal.
- The 4/948 exchangeable-null bound covers rejection by the two continuous statistics only. No whole-verdict false-red bound including structural checks is established. Keep discrete checks exact in stochastic qualification. In native stage tests, report rather than fail a mismatch on a sampled contact or revolute limit's speculative switch (`c > 0`) if the oracle flags that occurrence as `illConditioned` or `near`, or if at least one of 128 one-ULP oracle replays from the step input takes the port's side at that occurrence. Keep the existing continuous guards; a replay used as a continuous reference must take the port's side at every sampled occurrence up to that stop.
- On Ant's stage schedule, counts of limit-branch mismatches (`illConditioned` / `near` / neither) were 23/13/4 and 5/5/1 at 1×, and 27/2/0 and 6/1/0 at 0.585×, in 1 and 4096 worlds respectively. The worst unflagged occurrence was step 309, joint 4 lower, at 1× in one world (oracle margin −9.2e-5, 79× its local bound). At the worst stop of each 1× case, 30/128 one-ULP replays took CUDA's side, as did 76/299 and 71/299 randomly rounded oracle runs, respectively.
