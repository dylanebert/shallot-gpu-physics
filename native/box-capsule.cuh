// Specialized from Box3D convex_manifold.c, hull.c and math_functions.c at 3362633.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
__device__ float boxPlaneDistance(hullSat::Plane plane, V p) {
    return gjkDot(plane.normal, p) - plane.offset;
}
__device__ V boxNormalize(V v) {
    const float lengthSq = gjkDot(v, v);
    return lengthSq > 1000 * FLT_MIN ? roundedScale(1.0f / sqrtf(lengthSq), v) : V{};
}
__device__ V boxLerp(V a, V b, float t) {
    return roundedAdd(roundedScale(1 - t, a), roundedScale(t, b));
}
__device__ V boxTransform(Matrix rotation, V translation, V p) {
    return roundedAdd(roundedAdd(roundedAdd(roundedScale(p.x, rotation.x),
                                            roundedScale(p.y, rotation.y)),
                                 roundedScale(p.z, rotation.z)), translation);
}
__device__ Manifold hullCapsuleFace(hullSat::Hull hull, unsigned face, V p, V q, float r, float limit) {
    // Face and half-edge order affect both clipping order and feature ids.
    const auto plane = hull.planes[face];
    Q vertices[] = {pack(p), pack(q, 65537)};
    const unsigned first = hull.faceEdges[face];
    unsigned edge = first;
    do {
        const V a = hull.vertices[hull.edges[edge].origin];
        edge = hull.edges[edge].next;
        const V b = hull.vertices[hull.edges[edge].origin];
        const V side = gjkCross(boxNormalize(b - a), plane.normal);
        const hullSat::Plane clip{side, gjkDot(side, a)};
        const Q v1 = vertices[0], v2 = vertices[1];
        const float d1 = boxPlaneDistance(clip, xyz(v1)), d2 = boxPlaneDistance(clip, xyz(v2));
        unsigned count = 0;
        if (d1 <= 0)
            vertices[count++] = v1;
        if (d2 <= 0)
            vertices[count++] = v2;
        if (d1 * d2 < 0)
            vertices[count++] = pack(boxLerp(xyz(v1), xyz(v2), d1 / (d1 - d2)), d1 > 0 ? v1.w : v2.w);
        if (count != 2)
            return {};
    } while (edge != first);

    const float d1 = boxPlaneDistance(plane, xyz(vertices[0]));
    const float d2 = boxPlaneDistance(plane, xyz(vertices[1]));
    if (d1 > limit && d2 > limit)
        return {};
    return {plane.normal, 2,
            {{xyz(vertices[0]) - roundedScale(0.5f * (d1 + r), plane.normal), d1 - r, vertices[0].w},
             {xyz(vertices[1]) - roundedScale(0.5f * (d2 + r), plane.normal), d2 - r, vertices[1].w}}};
}
__device__ Manifold boxCapsuleEdge(V ph, V qh, V pc, V qc, V normal, float r, unsigned edge) {
    // b3LineDistance: solve the two line parameters before rejecting points beyond the segments.
    const V dh = qh - ph, dc = qc - pc, w = ph - pc;
    const float a11 = gjkDot(dh, dh), a21 = gjkDot(dc, dh), a12 = -a21, a22 = -gjkDot(dc, dc);
    const float b1 = -gjkDot(dh, w), b2 = -gjkDot(dc, w);
    const float det = __fadd_rn(__fmul_rn(a11, a22), -__fmul_rn(a12, a21));
    const bool parallel = det * det < 1000 * FLT_MIN;
    const float s1 = parallel ? gjkDot(pc - ph, dh) / a11
                              : __fadd_rn(__fmul_rn(a22, b1), -__fmul_rn(a12, b2)) / det;
    const float s2 = parallel ? 0 : __fadd_rn(__fmul_rn(a11, b2), -__fmul_rn(a21, b1)) / det;
    if (!(0 <= s1 && s1 <= 1 && 0 <= s2 && s2 <= 1))
        return {};
    const V a = roundedAdd(ph, roundedScale(s1, dh)), b = roundedAdd(pc, roundedScale(s2, dc));
    const V point = roundedScale(0.5f, roundedAdd(a - roundedScale(r, normal), b));
    return {normal, 1, {{point, gjkDot(normal, b - a) - r, float(256 + edge)}}};
}
template<bool Mesh>
__device__ Manifold convexCapsule(hullSat::Hull hull, V ext, V localP, V localQ,
                                  V translation, Q rotation, float r, P &cache) {
    constexpr float linearSlop = 0.005f;
    const Matrix matrix = boxSupportRotation(rotation);
    const auto witness = boxDistance<true, Mesh>(ext, boxTransform(matrix, translation, localP),
                                                boxTransform(matrix, translation, localQ),
                                                localQ - localP, matrix, cache,
                                                hull.vertices, hull.vertexCount);
    cache = witness.cache;
    if (witness.distance > r + speculative) {
        cache = {};
        return {};
    }
    const auto planes = hull.planes;
    const auto edges = hull.edges;
    const V p = (Mesh ? collisionRotate(rotation, localP) : rotate(rotation, localP)) + translation;
    const V q = (Mesh ? collisionRotate(rotation, localQ) : rotate(rotation, localQ)) + translation;
    unsigned face = 0;
    float faceSeparation = -FLT_MAX;
    if (witness.distance > 100 * FLT_EPSILON) {
        for (int i = 0; i < hull.faceCount; ++i) {
            const float alignment = gjkDot(planes[i].normal, witness.normal);
            if (alignment > faceSeparation) {
                faceSeparation = alignment;
                face = i;
            }
        }
        if (fabsf(faceSeparation) > 0.998f) {
            const auto m = hullCapsuleFace(hull, face, p, q, r, r + speculative);
            if (m.count)
                return m;
        }
        const V point = roundedScale(0.5f, roundedAdd(witness.a - roundedScale(r, witness.normal), witness.b));
        return {witness.normal, 1, {{point, witness.distance - r, 0}}};
    }

    // Deep overlap: face axes and the edge axes whose Gauss-map arcs intersect.
    const V e = q - p;
    for (int i = 0; i < hull.faceCount; ++i) {
        const V support = gjkDot(-planes[i].normal, e) > 0 ? q : p;
        const float separation = boxPlaneDistance(planes[i], support);
        if (separation > faceSeparation) {
            faceSeparation = separation;
            face = i;
        }
    }
    if (faceSeparation > r)
        return {};
    float edgeSeparation = -FLT_MAX;
    int bestEdge = hull.edgeCount;
    V edgeNormal{};
    constexpr float parallelTol = 0.005f;
    for (int i = 0; i < hull.edgeCount; i += 2) {
        const V u = planes[edges[i].face].normal, v = planes[edges[i + 1].face].normal;
        const float c = gjkDot(u, e), d = gjkDot(v, e);
        if (c * d >= 0 || fmaxf(c * c, d * d) < (parallelTol * parallelTol) * gjkDot(e, e))
            continue;
        const V normal = boxNormalize(boxLerp(u, v, c / (c - d)));
        const float separation = gjkDot(normal, q - hull.vertices[edges[i + 1].origin]);
        if (separation > edgeSeparation) {
            edgeSeparation = separation;
            bestEdge = i;
            edgeNormal = normal;
        }
    }
    if (edgeSeparation > r)
        return {};
    const auto faceContact = hullCapsuleFace(hull, face, p, q, r, speculative);
    if (faceContact.count)
        faceSeparation = fminf(faceContact.points[0].separation, faceContact.points[1].separation);
    if (bestEdge < hull.edgeCount && (!faceContact.count || edgeSeparation - r > faceSeparation + linearSlop)) {
        const auto m = boxCapsuleEdge(hull.vertices[edges[bestEdge].origin],
                                      hull.vertices[edges[bestEdge + 1].origin], p, q, edgeNormal, r, bestEdge);
        if (m.count)
            return m;
    }
    return faceContact;
}
__device__ Manifold boxCapsule(V ext, V p, V q, V translation, Q rotation, float r, P &cache) {
    constexpr float minExtent = 0.001f;
    ext = {fmaxf(ext.x, minExtent), fmaxf(ext.y, minExtent), fmaxf(ext.z, minExtent)};
    const hullSat::Box box(ext);
    return convexCapsule<false>(box.view(), ext, p, q, translation, rotation, r, cache);
}
