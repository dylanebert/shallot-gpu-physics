// Specialized from Box3D distance.c and convex_manifold.c at 3362633.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
// Round operations separately so contraction cannot change simplex decisions.
__device__ V roundedAdd(V a, V b) {
    return {__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z)};
}
__device__ V roundedScale(float s, V a) {
    return {__fmul_rn(s, a.x), __fmul_rn(s, a.y), __fmul_rn(s, a.z)};
}
__device__ float gjkDot(V a, V b) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)), __fmul_rn(a.z, b.z));
}
__device__ V gjkCross(V a, V b) {
    return {__fadd_rn(__fmul_rn(a.y, b.z), -__fmul_rn(a.z, b.y)),
            __fadd_rn(__fmul_rn(a.z, b.x), -__fmul_rn(a.x, b.z)),
            __fadd_rn(__fmul_rn(a.x, b.y), -__fmul_rn(a.y, b.x))};
}
__device__ V collisionRotate(Q q, V p) {
    const V v = xyz(q);
    return roundedAdd(p, roundedScale(2, gjkCross(v, roundedAdd(gjkCross(v, p), roundedScale(q.w, p)))));
}
// Match b3InvMulWorldTransforms before GJK's float32 progress and support tests.
__device__ Q collisionInvMulQuat(Q a, Q b) {
    const V t = roundedAdd(gjkCross(xyz(b), xyz(a)), roundedScale(a.w, xyz(b)));
    return pack(roundedAdd(t, roundedScale(-b.w, xyz(a))),
                __fadd_rn(__fmul_rn(a.w, b.w), gjkDot(xyz(a), xyz(b))));
}
__device__ V collisionInvRotate(Q q, V p) {
    const V v = xyz(q);
    return roundedAdd(p, roundedScale(2, gjkCross(v, roundedAdd(gjkCross(v, p), roundedScale(-q.w, p)))));
}
// GJK and SAT use Box3D's matrix transform, independently of solver FMAD.
__device__ Matrix boxSupportRotation(Q q) {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z,
                xw = q.x * q.w;
    const float yz = q.y * q.z, yw = q.y * q.w, zw = q.z * q.w;
    return {{1 - 2 * __fadd_rn(yy, zz), 2 * __fadd_rn(xy, zw), 2 * __fadd_rn(xz, -yw)},
            {2 * __fadd_rn(xy, -zw), 1 - 2 * __fadd_rn(xx, zz), 2 * __fadd_rn(yz, xw)},
            {2 * __fadd_rn(xz, yw), 2 * __fadd_rn(yz, -xw), 1 - 2 * __fadd_rn(xx, yy)}};
}
struct BoxSimplex {
    unsigned ids[4];
    V w[4];
    Q weights;
    unsigned count;
};
struct BoxWitness {
    V a, b, normal;
    float distance;
    P cache;
};
__device__ V boxPoint(V e, unsigned i) {
    return {((i + 1) & 2) ? -e.x : e.x, (i & 2) ? -e.y : e.y, (i & 4) ? -e.z : e.z};
}
__device__ V gjkEdge(V a, V b) {
    const V ab = b - a;
    return {gjkDot(b, ab), -gjkDot(a, ab), gjkDot(ab, ab)};
}
__device__ float gjkTriple(V a, V b, V c) {
    return gjkDot(a, gjkCross(b, c));
}
__device__ Q gjkTri(V a, V b, V c) {
    const V n = gjkCross(b - a, c - a);
    return {gjkDot(gjkCross(b, c), n), gjkDot(gjkCross(c, a), n), gjkDot(gjkCross(a, b), n),
            gjkDot(n, n)};
}
__device__ float gjkMetric(const BoxSimplex &s) {
    const V a = s.w[0], b = s.w[1], c = s.w[2], d = s.w[3];
    if (s.count == 2)
        return sqrtf(gjkDot(a - b, a - b));
    if (s.count == 3) {
        const V n = gjkCross(b - a, c - a);
        return sqrtf(gjkDot(n, n)) / 2;
    }
    if (s.count == 4)
        return gjkTriple(b - a, c - a, d - a) / 6;
    return 0;
}
__device__ void gjkReduce(BoxSimplex &s, uint3 ids, Q weights, unsigned n) {
    const auto prior = s;
    const unsigned ix[] = {ids.x, ids.y, ids.z};
    s.count = n;
    s.weights = weights;
    for (unsigned i = 0; i < n; ++i) {
        s.ids[i] = prior.ids[ix[i]];
        s.w[i] = prior.w[ix[i]];
    }
}
__device__ bool gjkVertex(BoxSimplex &s, unsigned i) {
    gjkReduce(s, {i, 0, 0}, {1, 0, 0, 0}, 1);
    return true;
}
__device__ bool gjkReduceEdge(BoxSimplex &s, unsigned a, unsigned b, V e) {
    if (e.z <= 0)
        return false;
    gjkReduce(s, {a, b, 0}, {e.x / e.z, e.y / e.z, 0, 0}, 2);
    return true;
}
__device__ bool positiveEdge(V v) {
    return v.x > 0 && v.y > 0;
}
__device__ bool gjkSolve(BoxSimplex &s) {
    const V a = s.w[0], b = s.w[1], c = s.w[2], d = s.w[3];
    if (s.count == 1) {
        s.weights = {1, 0, 0, 0};
        return true;
    }
    const V ab = gjkEdge(a, b);
    if (s.count == 2) {
        if (ab.y <= 0)
            return gjkVertex(s, 0);
        if (ab.x <= 0)
            return gjkVertex(s, 1);
        if (ab.z <= 0)
            return false;
        const float inv = 1.0f / ab.z;
        s.weights = {inv * ab.x, inv * ab.y, 0, 0};
        return true;
    }
    const V bc = gjkEdge(b, c);
    if (s.count == 3) {
        const V ca = gjkEdge(c, a);
        if (ab.y <= 0 && ca.x <= 0)
            return gjkVertex(s, 0);
        if (bc.y <= 0 && ab.x <= 0)
            return gjkVertex(s, 1);
        if (ca.y <= 0 && bc.x <= 0)
            return gjkVertex(s, 2);
        const Q abc = gjkTri(a, b, c);
        if (abc.z <= 0 && positiveEdge(ab))
            return gjkReduceEdge(s, 0, 1, ab);
        if (abc.x <= 0 && positiveEdge(bc))
            return gjkReduceEdge(s, 1, 2, bc);
        if (abc.y <= 0 && positiveEdge(ca))
            return gjkReduceEdge(s, 2, 0, ca);
        if (abc.w <= 0)
            return false;
        s.weights = pack(xyz(abc) / abc.w);
        return true;
    }
    const V ac = gjkEdge(a, c), ad = gjkEdge(a, d), cd = gjkEdge(c, d), db = gjkEdge(d, b);
    if (ab.y <= 0 && ac.y <= 0 && ad.y <= 0)
        return gjkVertex(s, 0);
    if (ab.x <= 0 && db.x <= 0 && bc.y <= 0)
        return gjkVertex(s, 1);
    if (ac.x <= 0 && bc.x <= 0 && cd.y <= 0)
        return gjkVertex(s, 2);
    if (ad.x <= 0 && cd.x <= 0 && db.y <= 0)
        return gjkVertex(s, 3);
    const Q acb = gjkTri(a, c, b), abd = gjkTri(a, b, d), adc = gjkTri(a, d, c),
            bcd = gjkTri(b, c, d);
    if (abd.z <= 0 && acb.y <= 0 && positiveEdge(ab))
        return gjkReduceEdge(s, 0, 1, ab);
    if (acb.z <= 0 && adc.y <= 0 && positiveEdge(ac))
        return gjkReduceEdge(s, 0, 2, ac);
    if (adc.z <= 0 && abd.y <= 0 && positiveEdge(ad))
        return gjkReduceEdge(s, 0, 3, ad);
    if (acb.x <= 0 && bcd.z <= 0 && positiveEdge(bc))
        return gjkReduceEdge(s, 1, 2, bc);
    if (adc.x <= 0 && bcd.x <= 0 && positiveEdge(cd))
        return gjkReduceEdge(s, 2, 3, cd);
    if (abd.x <= 0 && bcd.y <= 0 && positiveEdge(db))
        return gjkReduceEdge(s, 3, 1, db);
    const float volume = gjkTriple(b - a, c - a, d - a), sign = volume < 0 ? -1 : 1;
    const float weights[] = {sign * gjkTriple(b, c, d), sign * gjkTriple(a, d, c),
                             sign * gjkTriple(a, b, d), sign * gjkTriple(a, c, b)};
    const Q faces[] = {acb, abd, adc, bcd};
    const uint3 ids[] = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
    for (unsigned i = 0; i < 4; ++i) {
        const Q f = faces[i];
        if (weights[3 - i] < 0 && f.x > 0 && f.y > 0 && f.z > 0) {
            if (f.w <= 0)
                return false;
            gjkReduce(s, ids[i], pack(xyz(f) / f.w), 3);
            return true;
        }
    }
    const float v = fabsf(volume);
    if (v <= 0)
        return false;
    s.weights = {weights[0] / v, weights[1] / v, weights[2] / v, weights[3] / v};
    return true;
}
__device__ V gjkBlend(const BoxSimplex &s, const V *v) {
    if (s.count == 1)
        return v[0];
    const auto w = s.weights;
    const V ab = roundedAdd(roundedScale(w.x, v[0]), roundedScale(w.y, v[1]));
    if (s.count == 2)
        return ab;
    const V c = roundedScale(w.z, v[2]);
    if (s.count == 3)
        return roundedAdd(ab, c);
    return roundedAdd(ab, roundedAdd(c, roundedScale(w.w, v[3])));
}
template<bool Segment, bool Hull = false>
__device__ BoxWitness boxDistance(V half, V p, V q, V localEdge, Matrix rotation, P cache,
                                   const V *vertices = nullptr, unsigned vertexCount = 8) {
    // The hull row caps vertices at 64. A full capsule simplex needs 31 bits,
    // stored as raw bits rather than a numeric float as in the old box row.
    constexpr unsigned vertexBits = Hull ? 6 : 3;
    constexpr unsigned bits = vertexBits + (Segment ? 1 : 0);
    constexpr unsigned vertexMask = (1u << vertexBits) - 1;
    const auto point = [&](unsigned i) { return Hull ? vertices[i] : boxPoint(half, i); };
    const V endpoints[] = {p, q};
    BoxSimplex s{};
    const unsigned packed = Hull ? __float_as_uint(cache.x) : static_cast<unsigned>(cache.x);
    s.count = packed & 7;
    for (unsigned i = 0; i < s.count; ++i) {
        s.ids[i] = (packed >> (3 + bits * i)) & ((1u << bits) - 1);
        s.w[i] = endpoints[s.ids[i] >> vertexBits] - point(s.ids[i] & vertexMask);
    }
    const float metric = gjkMetric(s);
    if (metric < FLT_EPSILON || metric < 0.5f * cache.y || 2 * cache.y < metric)
        s.count = 0;
    if (s.count == 0) {
        s.count = 1;
        s.ids[0] = 0;
        s.w[0] = p - point(0);
    }
    auto backup = s;
    float previous = FLT_MAX;
    bool overlap = false;
    V normal{};
    for (unsigned it = 0; it < 32; ++it) {
        if (!gjkSolve(s)) {
            s = backup;
            break;
        }
        if (s.count == 4) {
            overlap = true;
            break;
        }
        const V closest = gjkBlend(s, s.w);
        const float dist = gjkDot(closest, closest);
        if (dist >= previous) {
            s = backup;
            break;
        }
        previous = dist;
        V dir = -s.w[0];
        if (s.count == 2) {
            const V ab = s.w[1] - s.w[0];
            dir = gjkCross(gjkCross(ab, -s.w[0]), ab);
        }
        if (s.count == 3) {
            const V n = gjkCross(s.w[1] - s.w[0], s.w[2] - s.w[0]);
            dir = gjkDot(n, s.w[0]) < 0 ? n : -n;
        }
        if (gjkDot(dir, dir) < 1000 * FLT_MIN) {
            overlap = true;
            break;
        }
        const V origin = point(0);
        unsigned id = 0;
        float best = 0;
        for (unsigned j = 1; j < vertexCount; ++j) {
            const float value = gjkDot(-dir, point(j) - origin);
            if (value > best) {
                best = value;
                id = j;
            }
        }
        if constexpr (Segment) {
            normal = -dir;
            const V localDirection = {gjkDot(rotation.x, dir), gjkDot(rotation.y, dir),
                                      gjkDot(rotation.z, dir)};
            if (gjkDot(localEdge, localDirection) > 0)
                id |= 1u << vertexBits;
        }
        backup = s;
        bool duplicate = false;
        for (unsigned j = 0; j < s.count; ++j)
            duplicate = duplicate || s.ids[j] == id;
        if (duplicate)
            break;
        s.ids[s.count] = id;
        s.w[s.count] = endpoints[id >> vertexBits] - point(id & vertexMask);
        ++s.count;
    }
    V wa[4]{}, wb[4]{};
    unsigned next = s.count;
    if constexpr (Segment) {
        // b3WriteCache leaves inactive index lanes alone.
        const unsigned mask = (1u << (3 + bits * s.count)) - 1;
        next |= packed & ~mask;
    }
    for (unsigned i = 0; i < s.count; ++i) {
        wa[i] = point(s.ids[i] & vertexMask);
        wb[i] = endpoints[s.ids[i] >> vertexBits];
        next |= s.ids[i] << (3 + bits * i);
    }
    const V a = gjkBlend(s, wa), b = s.count == 4 ? a : gjkBlend(s, wb), d = b - a;
    if constexpr (Segment) {
        const float length = sqrtf(gjkDot(normal, normal));
        normal = gjkDot(normal, normal) > 1000 * FLT_MIN ? roundedScale(1.0f / length, normal) : V{};
        overlap = overlap || fabsf(gjkDot(normal, normal) - 1) >= 100 * FLT_EPSILON;
    }
    return {a, b, normal, overlap ? 0.0f : sqrtf(gjkDot(d, d)),
            overlap ? cache : P{Hull ? __uint_as_float(next) : float(next), gjkMetric(s)}};
}
__device__ BoxWitness boxPointDistance(V half, V c, P cache) {
    return boxDistance<false>(half, c, c, {}, {}, cache);
}
