# shallot-gpu-physics

Box3D's soft-step solver on WebGPU for [Shallot](https://github.com/dylanebert/shallot), batched across many worlds for training. Private and experimental; nothing here is published yet. No throughput claim is made here.

## Fixed scenes

`CartpoleBatch(device, worldCount)` and `RagdollBatch(device, worldCount)` lay each world's rows side by side in shared storage buffers. `step()` submits one 60 Hz world-step (four substeps); `encode(encoder)` encodes the same work without submitting. `poses()` reads every body-origin pose in world-major scene order. `values()` reads the raw body rows, including velocities. `reset()` restores the initial scene and clears joint and contact impulses; `dispose()` releases the buffers. Use one readback at a time.

`spawnCartpole(world)` builds the public-API reference scene. Body order is shapeless static ground, a 1 kg box cart on a ground-to-cart x-prismatic joint, and a 0.1 kg box pole hinged to the cart about z. The hinge is two meters above the origin; the pole starts 0.1 rad from upright. Connected bodies do not collide.

`spawnRagdoll(world)` transcribes Box3D's `human.c` at (0, 2, 0), with joint friction torque 5, spring hertz 1 and damping ratio 0.7. Body order is ground followed by the fourteen bones in `human.json`, starting with the pelvis. The ground matches `RagdollOnBox`'s box: half extents (20, 1, 20), centered at (0, -1, 0). Capsule materials include rolling resistance 0.2. Parent-child joints, negative collision groups and the thigh filter joint suppress collisions as in `human.c`. Both reference scenes disable sleeping. The optional second argument `true` enables reference contact events for the test, not for timing.

## Solver boundary

CPU scene rows supply joint/contact endpoints and colors. Each colored dispatch spans every world; dynamic body writes within a color are disjoint. Every allowed shape pair has a persistent GPU contact row; brute-force narrow phase runs once per outer step, without CPU readback. Dormant pair rows retain their fixed colors rather than matching Box3D's evolving active-contact graph.

The joint solve covers the cartpole's default prismatic/revolute constraints and the ragdoll's spherical/revolute springs, zero-speed friction motors, twist/revolute limits and cone limits. Filter joints occupy graph colors but apply no constraint. Integration uses full local inverse inertia, rotated world-space inertia, center-of-mass offsets and Box3D's one-Newton-step gyroscopic update.

Stages follow Shallot's `stages.rs`: prepare; then four substeps of velocity integration, warm start, biased solve, position integration and relaxation; then restitution, impulse storage and body finalization. Convex contact rows carry up to two points, feature-matched normal impulses, friction-center tangent impulses, twist friction and rolling resistance. Friction runs in relaxation, with rolling before twist as in Box3D's convex-wide solve. Restitution has a GPU stage, although both supplied scenes use zero restitution.

This is not a general-purpose physics backend. Geometry is limited to these fixed scenes: capsule/capsule manifolds and capsule/ground-box top-face manifolds, with side-plane clipping. There is no general hull GJK/SAT path or ground-edge contact path; the ragdoll stays over the ground's interior. There is no sleeping, CCD, contact recycling, incremental broad phase, event publication, arbitrary scene authoring or applied-force API. The reference retains standard physics' default CCD and contact recycling.

## Checks and provenance

See [CONTRIBUTING.md](CONTRIBUTING.md). Headless Dawn tests compare every cartpole body's pose at all 120 steps, at 1 and 1024 worlds, within 1e-3 m / 1e-3 rad. The ragdoll has torso self-contacts on tick 1, so its test strengthens pre-contact parity to cover every pose until the first ground-contact event. At three seconds it checks finite body state, positive dynamic body-origin heights and pelvis height within 5 cm of standard physics, in every world. Position error is Euclidean distance; rotation error is the sign-independent quaternion angle. Tests use published Shallot `0.10.1-next.5`, with public exports only.

WGSL and scene data derive from Box3D `47d7f7cc7e091142c08d11dc7d2e493c5d34f536`, read alongside Shallot's Rust joint, integration, manifold and contact-stage implementations. Box3D is copyright 2026 Erin Catto, MIT licensed; see [LICENSE.box3d](LICENSE.box3d).
