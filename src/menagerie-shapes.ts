import { Hulls, Shape, ShapeKind, type World } from "@dylanebert/shallot";
import type { MenagerieGeometry } from "./menagerie-geometry";

export function addMenagerieShapes(
    world: World,
    body: number,
    geometries: readonly MenagerieGeometry[],
    friction: number,
): void {
    for (const g of geometries) {
        const shape =
            g.kind === "hull"
                ? {
                      kind: ShapeKind.Hull,
                      geometry: world.resource(Hulls).add({
                          name: g.name,
                          points: Float32Array.from(g.points.flat()),
                          maxVertexCount: 64,
                      }),
                  }
                : g.kind === "box"
                  ? {
                        kind: ShapeKind.Hull,
                        geometry: world.resource(Hulls).add({
                            name: g.name,
                            halfExtents: g.halfExtents,
                            transform: { position: g.center, rotation: g.rotation },
                        }),
                    }
                  : g.kind === "capsule"
                    ? {
                          kind: ShapeKind.Capsule,
                          capsuleCenter1: g.a,
                          capsuleCenter2: g.b,
                          radius: g.radius,
                      }
                    : { kind: ShapeKind.Sphere, sphereCenter: g.center, radius: g.radius };
        world.add(world.create(), Shape, {
            ...shape,
            body,
            density: 0,
            updateBodyMass: 0,
            friction,
            filterCategoryLow: 2,
            filterCategoryHigh: 0,
            filterMaskLow: 3,
            filterMaskHigh: 0,
        });
    }
}
