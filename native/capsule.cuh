// Derived from Box3D manifold.c and distance.c.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
struct Segment {
    Q vertices[2];
    unsigned count;
};
__device__ Segment clipSegment(Segment segment, V normal, float offset) {
    Segment result{};
    if (segment.count < 2)
        return result;
    const Q p = segment.vertices[0], q = segment.vertices[1];
    const float d1 = dot(normal, xyz(p)) - offset, d2 = dot(normal, xyz(q)) - offset;
    if (d1 <= 0)
        result.vertices[result.count++] = p;
    if (d2 <= 0)
        result.vertices[result.count++] = q;
    if (d1 * d2 < 0) {
        const float t = d1 / (d1 - d2);
        result.vertices[result.count++] = pack((1 - t) * xyz(p) + t * xyz(q), d1 > 0 ? p.w : q.w);
    }
    return result;
}
// The WGSL port's top-face clip, in the box frame.
__device__ Manifold boxCapsule(V ext, V p, V q, float r) {
    Segment segment{{pack(p), pack(q, 65537)}, 2};
    segment = clipSegment(segment, {1, 0, 0}, ext.x);
    segment = clipSegment(segment, {-1, 0, 0}, ext.x);
    segment = clipSegment(segment, {0, 0, 1}, ext.z);
    segment = clipSegment(segment, {0, 0, -1}, ext.z);
    if (segment.count != 2 || fminf(segment.vertices[0].y, segment.vertices[1].y) - ext.y > r + speculative)
        return {};
    Manifold m{{0, 1, 0}, 2};
    for (unsigned k = 0; k < 2; ++k) {
        const Q v = segment.vertices[k];
        const float s = v.y - ext.y;
        m.points[k] = {xyz(v) - (0.5f * (r + s)) * m.normal, s - r, v.w};
    }
    return m;
}
__device__ V pointSegment(V a, V b, V p) {
    const V d = b - a;
    const float alpha = dot(d, p - a);
    if (alpha <= 0)
        return a;
    const float denominator = dot(d, d);
    return alpha > denominator ? b : a + (alpha / denominator) * d;
}
__device__ Manifold segmentSphere(V a1, V a2, float ra, V b, float rb, bool sphereA) {
    const V closest = sphereA ? a1 : pointSegment(a1, a2, b);
    const V offset = b - closest;
    const float distanceSq = dot(offset, offset), radius = ra + rb, maxDistance = radius + speculative;
    if (distanceSq > maxDistance * maxDistance)
        return {};
    const float distance = sqrtf(distanceSq);
    const V n = distance * distance > 1000 * FLT_MIN ? (1 / distance) * offset : V{0, 1, 0};
    // b3CollideSpheres and b3CollideCapsuleAndSphere order the midpoint sums differently.
    const V midpoint = sphereA ? (closest + ra * n) + b - rb * n : (b - rb * n) + closest + ra * n;
    return {n, 1, {{0.5f * midpoint, distance - radius, 0}}};
}
struct WitnessPair {
    V a, b;
};
__device__ WitnessPair segmentDistance(V p1, V q1, V p2, V q2) {
    const V d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    const float a = dot(d1, d1), b = dot(d1, d2), c = dot(d1, r), e = dot(d2, d2), f = dot(d2, r);
    constexpr float tiny = 100 * FLT_EPSILON;
    if (a < tiny && e < tiny)
        return {p1, p2};
    if (a < tiny)
        return {p1, p2 + clamp(f / e, 0, 1) * d2};
    if (e < tiny)
        return {p1 + clamp(-c / a, 0, 1) * d1, p2};
    const float denom = a * e - b * b;
    float s1 = denom > 1000 * FLT_MIN ? clamp((b * f - c * e) / denom, 0, 1) : 0;
    float s2 = (b * s1 + f) / e;
    if (s2 < 0) {
        s1 = clamp(-c / a, 0, 1);
        s2 = 0;
    } else if (s2 > 1) {
        s1 = clamp((b - c) / a, 0, 1);
        s2 = 1;
    }
    return {p1 + s1 * d1, p2 + s2 * d2};
}
__device__ Q lengthAndNormalize(V a) {
    const float square = dot(a, a);
    if (square <= 1000 * FLT_MIN)
        return {};
    const float length = sqrtf(square);
    return pack((1 / length) * a, length);
}
__device__ Manifold capsules(V a1, V a2, float ra, V b1, V b2, float rb) {
    const float radius = ra + rb, maxDistance = radius + speculative;
    constexpr float minDistance = 0.01f * 0.005f;
    const auto result = segmentDistance(a1, a2, b1, b2);
    const V offset = result.b - result.a;
    const float square = dot(offset, offset);
    if (square > maxDistance * maxDistance || square < minDistance * minDistance)
        return {};
    const Q edgeA = lengthAndNormalize(a2 - a1), edgeB = lengthAndNormalize(b2 - b1);
    if (edgeA.w < 0.005f || edgeB.w < 0.005f)
        return {};
    const V edge = xyz(edgeA), axis = cross(edge, xyz(edgeB));
    if (dot(axis, axis) < 0.05f * 0.05f) {
        Segment segment{{pack(b1), pack(b2, 65537)}, 2};
        segment = clipSegment(segment, -edge, -dot(edge, a1));
        segment = clipSegment(segment, edge, dot(edge, a2));
        if (segment.count == 2) {
            const V p = xyz(segment.vertices[0]), q = xyz(segment.vertices[1]);
            const V cp = pointSegment(a1, a2, p), cq = pointSegment(a1, a2, q);
            const float d1 = length(p - cp), d2 = length(q - cq);
            if (d1 <= radius && d2 <= radius) {
                if (d1 < minDistance || d2 < minDistance)
                    return {};
                const V n1 = (1 / d1) * (p - cp), n2 = (1 / d2) * (q - cq);
                const V n = unit(n1 + n2);
                return {n, 2, {{0.5f * ((p + ra * n1) + cp - rb * n), d1 - radius, segment.vertices[0].w},
                               {0.5f * ((q + ra * n2) + cq - rb * n), d2 - radius, segment.vertices[1].w}}};
            }
        }
    }
    const Q normal = lengthAndNormalize(offset);
    const V n = xyz(normal);
    return {n, 1, {{0.5f * ((result.a + ra * n) + result.b - rb * n), normal.w - radius, 0}}};
}
