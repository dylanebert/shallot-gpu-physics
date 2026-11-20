// Specialized from Box3D convex_manifold.c, hull.c and math_functions.c at 3362633.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
struct BoxPlane {
    V normal;
    float offset;
};
struct BoxHalfEdge {
    unsigned next, origin, face;
};

__device__ float boxPlaneDistance(BoxPlane plane, V p) {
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
// GJK support uses Box3D's matrix transform. Keep its simplex decisions and metric
// rounded independently of the solver's FMAD mode.
__device__ Matrix boxSupportRotation(Q q) {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z,
                xw = q.x * q.w;
    const float yz = q.y * q.z, yw = q.y * q.w, zw = q.z * q.w;
    return {{1 - 2 * __fadd_rn(yy, zz), 2 * __fadd_rn(xy, zw), 2 * __fadd_rn(xz, -yw)},
            {2 * __fadd_rn(xy, -zw), 1 - 2 * __fadd_rn(xx, zz), 2 * __fadd_rn(yz, xw)},
            {2 * __fadd_rn(xz, yw), 2 * __fadd_rn(yz, -xw), 1 - 2 * __fadd_rn(xx, yy)}};
}
__device__ Manifold boxCapsuleFace(V ext, const BoxHalfEdge *edges, unsigned face,
                                  BoxPlane plane, V p, V q, float r, float limit) {
    // Face and half-edge order affect both clipping order and feature ids.
    constexpr unsigned first[] = {0, 8, 16, 20, 19, 21};
    Q vertices[] = {pack(p), pack(q, 65537)};
    unsigned edge = first[face];
    do {
        const V a = boxPoint(ext, edges[edge].origin);
        edge = edges[edge].next;
        const V b = boxPoint(ext, edges[edge].origin);
        const V side = gjkCross(boxNormalize(b - a), plane.normal);
        const BoxPlane clip{side, gjkDot(side, a)};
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
    } while (edge != first[face]);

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
__device__ Manifold boxCapsule(V ext, V localP, V localQ, V translation, Q rotation, float r, P &cache) {
    constexpr float linearSlop = 0.005f;
    ext = {fmaxf(ext.x, 0.2f * linearSlop), fmaxf(ext.y, 0.2f * linearSlop),
           fmaxf(ext.z, 0.2f * linearSlop)};
    const Matrix matrix = boxSupportRotation(rotation);
    const auto witness = boxDistance<true>(ext, boxTransform(matrix, translation, localP),
                                          boxTransform(matrix, translation, localQ),
                                          localQ - localP, matrix, cache);
    cache = witness.cache;
    if (witness.distance > r + speculative) {
        cache = {};
        return {};
    }
    const BoxPlane planes[] = {{{-1, 0, 0}, ext.x}, {{1, 0, 0}, ext.x}, {{0, -1, 0}, ext.y},
                               {{0, 1, 0}, ext.y}, {{0, 0, -1}, ext.z}, {{0, 0, 1}, ext.z}};
    constexpr BoxHalfEdge edges[] = {
        {2, 2, 0}, {17, 1, 5}, {4, 1, 0}, {20, 5, 3}, {6, 5, 0}, {23, 6, 4},
        {0, 6, 0}, {18, 2, 2}, {10, 0, 1}, {21, 3, 5}, {12, 3, 1}, {16, 7, 2},
        {14, 7, 1}, {19, 4, 4}, {8, 4, 1}, {22, 0, 3}, {7, 3, 2}, {9, 2, 5},
        {11, 6, 2}, {5, 7, 4}, {15, 1, 3}, {1, 0, 5}, {3, 4, 3}, {13, 5, 4},
    };
    const V p = rotate(rotation, localP) + translation;
    const V q = rotate(rotation, localQ) + translation;
    unsigned face = 0;
    float faceSeparation = -FLT_MAX;
    if (witness.distance > 100 * FLT_EPSILON) {
        for (unsigned i = 0; i < 6; ++i) {
            const float alignment = gjkDot(planes[i].normal, witness.normal);
            if (alignment > faceSeparation) {
                faceSeparation = alignment;
                face = i;
            }
        }
        if (fabsf(faceSeparation) > 0.998f) {
            const auto m = boxCapsuleFace(ext, edges, face, planes[face], p, q, r, r + speculative);
            if (m.count)
                return m;
        }
        const V point = roundedScale(0.5f, roundedAdd(witness.a - roundedScale(r, witness.normal), witness.b));
        return {witness.normal, 1, {{point, witness.distance - r, 0}}};
    }

    // Deep overlap: face axes and the edge axes whose Gauss-map arcs intersect.
    const V e = q - p;
    for (unsigned i = 0; i < 6; ++i) {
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
    unsigned bestEdge = 24;
    V edgeNormal{};
    constexpr float parallelTol = 0.005f;
    for (unsigned i = 0; i < 24; i += 2) {
        const V u = planes[edges[i].face].normal, v = planes[edges[i + 1].face].normal;
        const float c = gjkDot(u, e), d = gjkDot(v, e);
        if (c * d >= 0 || fmaxf(c * c, d * d) < (parallelTol * parallelTol) * gjkDot(e, e))
            continue;
        const V normal = boxNormalize(boxLerp(u, v, c / (c - d)));
        const float separation = gjkDot(normal, q - boxPoint(ext, edges[i + 1].origin));
        if (separation > edgeSeparation) {
            edgeSeparation = separation;
            bestEdge = i;
            edgeNormal = normal;
        }
    }
    if (edgeSeparation > r)
        return {};
    const auto faceContact = boxCapsuleFace(ext, edges, face, planes[face], p, q, r, speculative);
    if (faceContact.count)
        faceSeparation = fminf(faceContact.points[0].separation, faceContact.points[1].separation);
    if (bestEdge < 24 && (!faceContact.count || edgeSeparation - r > faceSeparation + linearSlop)) {
        const auto m = boxCapsuleEdge(boxPoint(ext, edges[bestEdge].origin),
                                      boxPoint(ext, edges[bestEdge + 1].origin), p, q, edgeNormal, r, bestEdge);
        if (m.count)
            return m;
    }
    return faceContact;
}
