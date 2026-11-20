# shallot-gpu-physics

CUDA batches for training with [Shallot](https://github.com/dylanebert/shallot), using Box3D's soft-step solver and TypeScript scene rows for cartpole, ragdoll, humanoid and Go1. Games use Shallot standard physics with the TypeScript scene builders. This is a fixed-scene library, not a general physics backend.

The solver and scene data derive from Box3D `47d7f7cc7e091142c08d11dc7d2e493c5d34f536`, with the contact lifecycle, sphere manifolds and `b3Atan2` of `3362633`, the Box3D Shallot 0.10.3 runs; Box3D is copyright 2026 Erin Catto, MIT licensed ([LICENSE-BOX3D](LICENSE-BOX3D)). The humanoid translates MuJoCo Playground's `humanoid.xml` (`d59156e0`, Apache-2.0). See [CONTRIBUTING.md](CONTRIBUTING.md).
