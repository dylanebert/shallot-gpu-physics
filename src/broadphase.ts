// Derived from Box3D broad_phase.c, constraint_graph.c, id_pool.c, shape.c, solver.c and
// physics_world.c. Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
// Row layout for one world's contact lifecycle state.
export const BROAD_HEADER = 28;
export const broadStride = (shapes: number, contacts: number) =>
    BROAD_HEADER + 8 * shapes + 2 * contacts;
export const NO_ID = 0xffffffff;
