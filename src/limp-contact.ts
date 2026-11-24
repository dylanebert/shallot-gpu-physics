import { Hulls, Shape, ShapeKind, type World } from "@dylanebert/shallot";

type V3 = [number, number, number];

/** Add massless ground contacts without changing any of the training shapes or their pairs. */
export function addLimpContact(
    world: World,
    body: number,
    friction: number,
    proxy: { halfExtents: V3; center: V3; name: string } | { end: V3; radius: number },
): void {
    const shape =
        "end" in proxy
            ? Math.hypot(...proxy.end) > 1e-6
                ? {
                      kind: ShapeKind.Capsule,
                      capsuleCenter1: [0, 0, 0] as V3,
                      capsuleCenter2: proxy.end,
                      radius: proxy.radius,
                  }
                : { kind: ShapeKind.Sphere, radius: proxy.radius }
            : {
                  kind: ShapeKind.Hull,
                  geometry: world.resource(Hulls).add({
                      name: proxy.name,
                      halfExtents: proxy.halfExtents,
                      transform: { position: proxy.center, rotation: [0, 0, 0, 1] },
                  }),
              };
    world.add(world.create(), Shape, {
        ...shape,
        body,
        friction,
        density: 0,
        updateBodyMass: 0,
        filterCategoryLow: 2,
        filterCategoryHigh: 0,
        filterMaskLow: 1,
        filterMaskHigh: 0,
    });
}
