# shallot-gpu-physics

Box3D's soft-step solver on WebGPU for [Shallot](https://github.com/dylanebert/shallot), batched across many worlds for training. Private and experimental; its scenes are fixed (a cartpole, a ragdoll and a humanoid), not a general physics backend.

The WGSL and scene data derive from Box3D `47d7f7cc7e091142c08d11dc7d2e493c5d34f536`, with the contact lifecycle, sphere manifolds and `b3Atan2` of `3362633`, the Box3D Shallot 0.10.3 runs; Box3D is copyright 2026 Erin Catto, MIT licensed ([LICENSE-BOX3D](LICENSE-BOX3D)). The humanoid translates MuJoCo Playground's `humanoid.xml` (`d59156e0`, Apache-2.0). See [CONTRIBUTING.md](CONTRIBUTING.md).
