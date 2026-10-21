# shallot-gpu-physics

Box3D's solver on the GPU for [Shallot](https://github.com/dylanebert/shallot), batched across many worlds for training. Private and experimental; nothing here is published yet.

## Cartpole stage

`CartpoleBatch(device, worldCount)` lays each world's ground, cart and pole rows side by side in shared storage buffers. `step()` submits one 60 Hz world-step (four substeps); `encode(encoder)` encodes the same work without submitting. `poses()` reads every pose in world-major ground/cart/pole order. `reset()` restores the initial scene and clears joint impulses; `dispose()` releases the buffers. Use one readback at a time.

`spawnCartpole(world)` builds the reference scene through public Shallot components. The cart is a 1 kg box on a ground-to-cart x-prismatic joint; the 0.1 kg box pole is hinged to the cart about z, starting 0.1 rad from upright. The hinge is two meters above the origin. Ground is a shapeless static body, and connected bodies do not collide. Sleeping is disabled.

The solver ports Box3D's default, unmotorized, unlimited prismatic and revolute constraints in 3D: preparation, accumulated-impulse warm starting, biased solve and unbiased relaxation. Colors are computed once on the CPU. Each color dispatch spans all worlds; dynamic body writes are disjoint. Preparation happens once per outer step; each of four substeps integrates velocities, warm starts, solves, integrates positions and relaxes, in Shallot's `stages.rs` order. Joints have no restitution pass and keep their impulses directly in persistent rows, so the contact restitution/store stages have no work here.

This is not yet a general-purpose GPU physics backend: there are no contacts, collision pairs, springs, motors, limits, sleeping or continuous collision. Integration currently covers this undamped principal-axis cartpole (zero gyroscopic torque), not arbitrary spinning bodies. No throughput claim is made here.

## Checks and provenance

See [CONTRIBUTING.md](CONTRIBUTING.md). The GPU tests compare all three bodies at every one of 120 steps, for 1 and 1024 copies, to the same standard-physics Shallot World. Position error is Euclidean distance; rotation error is the sign-independent quaternion angle, in radians. The reference uses published Shallot `0.10.1-next.5`; no private kernel entry points are imported.

The WGSL math follows Box3D `47d7f7cc7e091142c08d11dc7d2e493c5d34f536` (`joint.c`, `prismatic_joint.c`, `revolute_joint.c`, `solver.c`), read alongside Shallot `0892be8c`'s Rust joint, integration and stage code. Box3D is copyright 2026 Erin Catto, MIT licensed; see [LICENSE.box3d](LICENSE.box3d).
