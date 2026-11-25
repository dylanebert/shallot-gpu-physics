// Derived from Box3D convex_manifold.c and convex_manifold_wide.inl at 3362633.
// See LICENSE-BOX3D.
#pragma once

namespace hullSat {
enum AxisType : unsigned char { Invalid = 0, FaceA = 2, FaceB = 3, EdgePair = 4 };
struct Cache {
    float separation;
    AxisType type;
    unsigned char indexA, indexB, hit;
};
struct Axis {
    V normal;
    float separation;
    int indexA, indexB;
    AxisType type;
};
struct Plane {
    V normal;
    float offset;
};
struct HalfEdge {
    unsigned char origin, face, next;
};
struct Hull {
    const V *vertices;
    const Plane *planes;
    const HalfEdge *edges;
    int vertexCount, faceCount, edgeCount;
    const unsigned char *vertexEdges, *faceEdges;
    V center;
    float innerRadius;
};

__device__ int support(Hull hull, V direction) {
    int index = 0;
    float best = gjkDot(hull.vertices[0], direction);
    for (int i = 1; i < hull.vertexCount; ++i) {
        const float projection = gjkDot(hull.vertices[i], direction);
        if (projection > best) {
            index = i;
            best = projection;
        }
    }
    return index;
}

// Re-evaluate the cached axis in shape A coordinates. The caller must rebuild
// contact before accepting a non-separating result as a cache hit.
__device__ Axis cachedAxis(Hull a, Hull b, V p, Q q, Cache cache) {
    switch (cache.type) {
    case FaceA: {
        const Plane plane = a.planes[cache.indexA];
        const int vertex = support(b, -rotate(conjugate(q), plane.normal));
        const V point = rotate(q, b.vertices[vertex]) + p;
        return {plane.normal, dot(plane.normal, point) - plane.offset, cache.indexA, vertex, FaceA};
    }
    case FaceB: {
        const Plane plane = b.planes[cache.indexB];
        const V normal = rotate(q, plane.normal);
        const int vertex = support(a, -normal);
        const V point = rotate(conjugate(q), a.vertices[vertex] - p);
        return {-normal, dot(plane.normal, point) - plane.offset, vertex, cache.indexB, FaceB};
    }
    case EdgePair: {
        const HalfEdge edgeA = a.edges[cache.indexA], twinA = a.edges[cache.indexA + 1];
        const HalfEdge edgeB = b.edges[cache.indexB], twinB = b.edges[cache.indexB + 1];
        const V qA = a.vertices[twinA.origin];
        const V qB = rotate(q, b.vertices[twinB.origin]) + p;
        const V eA = qA - a.vertices[edgeA.origin];
        const V eB = qB - (rotate(q, b.vertices[edgeB.origin]) + p);
        const V uB = rotate(q, b.planes[edgeB.face].normal);
        const V vB = rotate(q, b.planes[twinB.face].normal);
        const float cba = dot(uB, eA), dba = dot(vB, eA);
        const float adc = -dot(a.planes[edgeA.face].normal, eB);
        const float bdc = -dot(a.planes[twinA.face].normal, eB);
        constexpr float parallelTolerance = 0.005f;
        if (cba * dba < 0 && adc * bdc < 0 && cba * bdc > 0 &&
            fmaxf(cba * cba, dba * dba) >= parallelTolerance * parallelTolerance * dot(eA, eA)) {
            const float t = cba / (cba - dba);
            const V axis = unit((1 - t) * uB + t * vB);
            return {-axis, dot(axis, qA - qB), cache.indexA, cache.indexB, EdgePair};
        }
        break;
    }
    case Invalid:
        break;
    }
    return {{}, -INFINITY, -1, -1, Invalid};
}
struct Query {
    Axis faceA, faceB, edge;
    AxisType separated;
};
struct HullBounds { V center, extent; };
__device__ HullBounds hullBounds(Hull h) {
    V lo = h.vertices[0], hi = lo;
    for (int i = 1; i < h.vertexCount; ++i) {
        lo = min(lo, h.vertices[i]);
        hi = max(hi, h.vertices[i]);
    }
    return {0.5f * (lo + hi), 0.5f * (hi - lo)};
}
// Box3D's wide SAT support embeds a seven-bit vertex index in the biased dot.
// Near ties must keep that ranking: the chosen vertex seeds the incident face.
__device__ int satSupport(Hull h, HullBounds bounds, V d) {
    constexpr unsigned mask = 127;
    const V absD{fabsf(d.x), fabsf(d.y), fabsf(d.z)};
    const float bias = __fadd_rn(gjkDot(d, bounds.center), __fmul_rn(1.0625f, gjkDot(absD, bounds.extent)));
    unsigned best = __float_as_uint(INFINITY);
    for (int i = 0; i < h.vertexCount; ++i) {
        const unsigned value = __float_as_uint(bias - gjkDot(d, h.vertices[i]));
        const unsigned keyed = (value & ~mask) | unsigned(i);
        if (keyed < best)
            best = keyed;
    }
    return best & mask;
}

__device__ bool edgeCandidate(Hull h, int i, V center, float bound) {
    const Plane a = h.planes[h.edges[i].face], b = h.planes[h.edges[i + 1].face];
    const float x = gjkDot(a.normal, center) - a.offset, y = gjkDot(b.normal, center) - b.offset;
    const float hi = fmaxf(x, y), lo = fminf(x, y), c = gjkDot(a.normal, b.normal);
    const float u = lo - c * hi, s = 1 - c * c;
    return hi >= bound || (u >= 0 && (u * u >= (bound - hi) * (bound + hi) * s || s < 1e-4f));
}

__device__ Query coldAxes(Hull a, Hull b, V p, Q q, float limit, bool earlyReturn) {
    Query out{{{}, -INFINITY, -1, -1, FaceA}, {{}, -INFINITY, -1, -1, FaceB},
              {{}, -INFINITY, -1, -1, EdgePair}, Invalid};
    const Matrix r = boxSupportRotation(q);
    const auto boundsA = hullBounds(a), boundsB = hullBounds(b);
    const V centerB = mul(r, b.center) + p, centerA = mul(transpose(r), a.center - p);
    const V delta = centerB - a.center, reverseDelta = mul(transpose(r), -delta);
    constexpr float slop = 0.005f, parallelTolerance = 0.005f;
    const float radius = a.innerRadius + b.innerRadius;
    const float radiusBound = radius - (slop + 0.001f * (sqrtf(gjkDot(delta, delta)) + radius));
    auto faceA = [&](int i) -> Axis {
        const Plane plane = a.planes[i];
        const V direction{-gjkDot(r.x, plane.normal), -gjkDot(r.y, plane.normal), -gjkDot(r.z, plane.normal)};
        const int j = satSupport(b, boundsB, direction);
        const float separation = (gjkDot(plane.normal, p) - plane.offset) - gjkDot(direction, b.vertices[j]);
        return {plane.normal, separation, i, j, FaceA};
    };
    auto faceB = [&](int j) -> Axis {
        const Plane plane = b.planes[j];
        const V direction = -mul(r, plane.normal);
        const int i = satSupport(a, boundsA, direction);
        const float separation = (gjkDot(direction, p) - plane.offset) - gjkDot(direction, a.vertices[i]);
        return {direction, separation, i, j, FaceB};
    };
    auto seed = [](Hull h, V d) {
        int best = 0;
        for (int i = 1; i < h.faceCount; ++i)
            if (gjkDot(h.planes[i].normal, d) > gjkDot(h.planes[best].normal, d))
                best = i;
        return best;
    };
    const float floorA = earlyReturn ? fminf(faceA(seed(a, delta)).separation, limit) : -INFINITY;
    for (int i = 0; i < a.faceCount; ++i) {
        if (gjkDot(a.planes[i].normal, delta) - radiusBound < fmaxf(floorA, out.faceA.separation))
            continue;
        const Axis axis = faceA(i);
        if (axis.separation > out.faceA.separation) {
            out.faceA = axis;
            if (earlyReturn && axis.separation > limit) {
                out.separated = FaceA;
                return out;
            }
        }
    }
    const float floorB = earlyReturn ? fminf(fmaxf(faceB(seed(b, reverseDelta)).separation, out.faceA.separation), limit)
                                     : -INFINITY;
    for (int j = 0; j < b.faceCount; ++j) {
        if (gjkDot(b.planes[j].normal, reverseDelta) - radiusBound < fmaxf(floorB, out.faceB.separation))
            continue;
        const Axis axis = faceB(j);
        if (axis.separation > out.faceB.separation) {
            out.faceB = axis;
            if (earlyReturn && axis.separation > limit) {
                out.separated = FaceB;
                return out;
            }
        }
    }
    const float slack = radius - radiusBound;
    const float maxFace = fmaxf(out.faceA.separation, out.faceB.separation);
    const float boundA = maxFace + b.innerRadius - slack, boundB = maxFace + a.innerRadius - slack;
    for (int j = 0; j < b.edgeCount; j += 2) {
        if (earlyReturn && !edgeCandidate(b, j, centerA, boundB))
            continue;
        const HalfEdge edge = b.edges[j], twin = b.edges[j + 1];
        const V c = -mul(r, b.planes[edge.face].normal), d = -mul(r, b.planes[twin.face].normal);
        const V bv0 = -mul(r, b.vertices[edge.origin]) - p;
        const V bv1 = -mul(r, b.vertices[twin.origin]) - p;
        const V dc = bv1 - bv0;
        for (int i = 0; i < a.edgeCount; i += 2) {
            if (earlyReturn && !edgeCandidate(a, i, centerB, boundA))
                continue;
            const HalfEdge e = a.edges[i], t = a.edges[i + 1];
            const V av0 = a.vertices[e.origin], dir = a.vertices[t.origin] - av0;
            const float cba = gjkDot(c, dir), dba = gjkDot(d, dir);
            if (cba * dba >= -slop * slop)
                continue;
            const float adc = gjkDot(a.planes[e.face].normal, dc), bdc = gjkDot(a.planes[t.face].normal, dc);
            if (adc * bdc >= -slop * slop || cba * bdc >= -slop * slop)
                continue;
            if (fmaxf(cba * cba, dba * dba) <= parallelTolerance * parallelTolerance * gjkDot(dir, dir))
                continue;
            const V n = c + (-cba / (dba - cba)) * (d - c);
            const V normal = (1.0f / sqrtf(gjkDot(n, n))) * n;
            const float separation = -gjkDot(av0 + bv0, normal);
            if (separation > out.edge.separation) {
                out.edge = {normal, separation, i, j, EdgePair};
                if (earlyReturn && separation > limit) {
                    out.separated = EdgePair;
                    return out;
                }
            }
        }
    }
    return out;
}

__device__ bool cachedSeparation(Axis axis, float limit, Cache &cache) {
    cache.hit = axis.type == EdgePair ? axis.separation > limit : axis.type != Invalid && axis.separation >= limit;
    return cache.hit;
}
// Features contain an incoming and an outgoing edge, each with its owner.
// Pack them as an integer representable exactly in the existing float row.
__device__ unsigned feature(unsigned a, unsigned ownerA, unsigned b, unsigned ownerB) {
    return a | (ownerA << 8) | (b << 9) | (ownerB << 17);
}
struct ClipPoint {
    V position;
    float separation;
    unsigned pair;
};
constexpr int maxClipPoints = 64;

__device__ int incidentFace(Hull hull, V normal, int vertex) {
    const int start = hull.vertexEdges[vertex];
    int edge = start, best = start;
    float projection = FLT_MAX;
    do {
        const int twin = edge ^ 1;
        const V direction = unit(hull.vertices[hull.edges[twin].origin] - hull.vertices[vertex]);
        const float candidate = fabsf(gjkDot(direction, normal));
        if (candidate < projection) {
            projection = candidate;
            best = edge;
        }
        edge = hull.edges[twin].next;
    } while (edge != start);
    const int a = hull.edges[best].face, b = hull.edges[best ^ 1].face;
    return gjkDot(hull.planes[a].normal, normal) < gjkDot(hull.planes[b].normal, normal) ? a : b;
}

__device__ int clipPolygon(ClipPoint *out, const ClipPoint *in, int count, Plane side, int edge, Plane ref) {
    ClipPoint a = in[count - 1];
    float da = gjkDot(side.normal, a.position) - side.offset;
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const ClipPoint b = in[i];
        const float db = gjkDot(side.normal, b.position) - side.offset;
        const bool insideA = da <= 0, insideB = db <= 0;
        if (insideA != insideB && n < maxClipPoints) {
            const V p = a.position + (da / (da - db)) * (b.position - a.position);
            const unsigned pair = insideA ? (b.pair & 511u) | (unsigned(edge) << 9)
                                          : (a.pair & ~511u) | unsigned(edge);
            out[n++] = {p, gjkDot(ref.normal, p) - ref.offset, pair};
        }
        if (insideB && n < maxClipPoints)
            out[n++] = b;
        a = b;
        da = db;
    }
    return n;
}

__device__ void reduce(Manifold &m, ClipPoint *points, int count, float limit) {
    if (count <= 4) {
        for (int i = 0; i < count; ++i)
            m.points[i] = {points[i].position, points[i].separation, float(points[i].pair)};
        m.count = count;
        return;
    }
    const V n = m.normal;
    constexpr float a = 0.67f, b = -0.42f, bias = 0.95f;
    const V tangent = unit(fabsf(n.x) > 0.5f ? V{a * n.y + b * n.z, -a * n.x, -b * n.x}
                         : fabsf(n.y) > 0.5f ? V{a * n.y, -a * n.x + b * n.z, -b * n.y}
                                             : V{a * n.z, b * n.z, -a * n.x - b * n.y});
    const float tol = limit * limit;
    float winding = 1;
    for (unsigned stage = 0; stage < 4; ++stage) {
        float bestScore = stage == 0 ? -FLT_MAX : stage == 1 ? 0 : tol;
        int best = -1;
        for (int i = 0; i < count; ++i) {
            const auto point = points[i];
            float score, area = 0;
            if (stage == 0) {
                if (point.separation > limit)
                    continue;
                score = -point.separation + gjkDot(tangent, point.position);
            } else if (stage == 1) {
                const V d = point.position - m.points[0].position;
                const V v = d - gjkDot(d, n) * n;
                const float depth = fmaxf(0, -point.separation);
                score = gjkDot(v, v) + 4 * depth * depth;
            } else if (stage == 2) {
                const V p = m.points[0].position;
                area = gjkDot(n, gjkCross(m.points[1].position - p, point.position - p));
                score = fabsf(area);
            } else {
                score = -FLT_MAX;
                for (unsigned k = 0; k < 3; ++k) {
                    const V p = m.points[k].position, q = m.points[(k + 1) % 3].position;
                    score = fmaxf(score, winding * gjkDot(n, gjkCross(point.position - p, q - p)));
                }
            }
            if (bias * score > bestScore || (stage == 2 && bias * score == bestScore)) {
                best = i;
                bestScore = score;
                if (stage == 2)
                    winding = area < 0 ? -1 : 1;
            }
        }
        if (best < 0 || (stage == 1 && bestScore < tol))
            return;
        const auto point = points[best];
        m.points[m.count++] = {point.position, point.separation, float(point.pair)};
        points[best] = points[--count];
    }
}
__device__ Manifold faceContact(Hull a, Hull b, V p, Q q, Axis axis, float limit, Cache &cache) {
    const bool flip = axis.type == FaceB;
    const Hull ref = flip ? b : a, inc = flip ? a : b;
    const int refFace = flip ? axis.indexB : axis.indexA, vertex = flip ? axis.indexA : axis.indexB;
    const Plane plane = ref.planes[refFace];
    const Q relative = flip ? conjugate(q) : q;
    const V translation = flip ? rotate(relative, -p) : p;
    const Matrix matrix = boxSupportRotation(relative);
    const int incFace = incidentFace(inc, rotate(conjugate(relative), plane.normal), vertex);
    ClipPoint buffers[2][maxClipPoints];
    int count = 0, start = inc.faceEdges[incFace], edge = start;
    do {
        const int next = inc.edges[edge].next;
        // b3BuildPolygon rounds the matrix products and adds translation afterward.
        const V point = inc.vertices[inc.edges[next].origin];
        const V xy = roundedAdd(roundedScale(point.x, matrix.x), roundedScale(point.y, matrix.y));
        const V v = roundedAdd(roundedAdd(xy, roundedScale(point.z, matrix.z)), translation);
        buffers[0][count++] = {v, gjkDot(plane.normal, v) - plane.offset, feature(edge, 1, next, 1)};
        edge = next;
    } while (edge != start && count < maxClipPoints);

    start = edge = ref.faceEdges[refFace];
    int input = 0;
    do {
        const int next = ref.edges[edge].next;
        const V v = ref.vertices[ref.edges[edge].origin];
        const V w = ref.vertices[ref.edges[next].origin];
        const V side = gjkCross(unit(w - v), plane.normal);
        count = clipPolygon(buffers[input ^ 1], buffers[input], count, {side, gjkDot(side, v)}, edge, plane);
        if (count < 3) {
            cache = {};
            return {};
        }
        input ^= 1;
        edge = next;
    } while (edge != start);

    float minimum = FLT_MAX;
    for (int i = 0; i < count; ++i) {
        auto &v = buffers[input][i];
        minimum = fminf(minimum, v.separation);
        v.position = v.position - (0.5f * v.separation) * plane.normal;
    }
    if (minimum >= limit) {
        cache = {};
        return {};
    }
    Manifold m{};
    m.normal = plane.normal;
    reduce(m, buffers[input], count, limit);
    if (flip) {
        const Matrix forward = boxSupportRotation(q);
        m.normal = -mul(forward, m.normal);
        for (unsigned i = 0; i < m.count; ++i) {
            auto &point = m.points[i];
            point.position = mul(forward, point.position) + p;
            const unsigned pair = unsigned(point.feature);
            point.feature = float(((pair >> 9) | ((pair & 511u) << 9)) ^ ((1u << 8) | (1u << 17)));
        }
    }
    cache = {minimum, axis.type, static_cast<unsigned char>(axis.indexA), static_cast<unsigned char>(axis.indexB), 0};
    return m;
}

__device__ Manifold edgeContact(Hull a, Hull b, V p, Q q, Axis axis, Cache &cache) {
    const V a0 = a.vertices[a.edges[axis.indexA].origin], a1 = a.vertices[a.edges[axis.indexA ^ 1].origin];
    const V b0 = rotate(q, b.vertices[b.edges[axis.indexB].origin]) + p;
    const V b1 = rotate(q, b.vertices[b.edges[axis.indexB ^ 1].origin]) + p;
    const V d1 = a1 - a0, d2 = b1 - b0, w = a0 - b0;
    const float aa = gjkDot(d1, d1), bb = gjkDot(d2, d2), ab = -gjkDot(d1, d2);
    const float x = -gjkDot(d1, w), y = gjkDot(d2, w), det = aa * bb - ab * ab;
    const bool parallel = det * det < 1000 * FLT_MIN;
    const float u = parallel ? -gjkDot(d1, w) / aa : (bb * x - ab * y) / det;
    const float v = parallel ? 0 : (aa * y - ab * x) / det;
    if (!(0 <= u && u <= 1 && 0 <= v && v <= 1)) {
        cache = {};
        return {};
    }
    const V pa = a0 + u * d1, pb = b0 + v * d2;
    const float separation = gjkDot(axis.normal, pb - pa);
    cache = {separation, EdgePair, static_cast<unsigned char>(axis.indexA), static_cast<unsigned char>(axis.indexB), 0};
    return {axis.normal, 1, {{0.5f * (pa + pb), separation, float(feature(axis.indexA, 0, axis.indexB, 1))}}};
}

__device__ Manifold collide(Hull a, Hull b, V p, Q q, float limit, Cache &cache) {
    const Axis prior = cachedAxis(a, b, p, q, cache);
    if (cachedSeparation(prior, limit, cache))
        return {};
    constexpr float slop = 0.005f;
    if (prior.type != Invalid) {
        Cache local{};
        const auto warm = prior.type == EdgePair ? edgeContact(a, b, p, q, prior, local)
                                                 : faceContact(a, b, p, q, prior, limit, local);
        if (local.type != Invalid && fabsf(cache.separation - local.separation) < slop) {
            cache.hit = 1;
            return warm;
        }
    }
    cache = {};
    const Query axes = coldAxes(a, b, p, q, limit, true);
    if (axes.separated != Invalid) {
        const Axis axis = axes.separated == FaceA ? axes.faceA : axes.separated == FaceB ? axes.faceB : axes.edge;
        cache = {axis.separation, axis.type, static_cast<unsigned char>(axis.indexA), static_cast<unsigned char>(axis.indexB), 0};
        return {};
    }
    const Axis face = axes.faceA.separation > axes.faceB.separation ? axes.faceA : axes.faceB;
    auto m = faceContact(a, b, p, q, face, limit, cache);
    const Axis edge = axes.edge;
    if (edge.indexA >= 0 && ((!m.count && edge.separation > face.separation) || edge.separation > cache.separation + slop)) {
        Cache edgeCache{};
        const auto candidate = edgeContact(a, b, p, q, edge, edgeCache);
        if (candidate.count) {
            cache = edgeCache;
            return candidate;
        }
    }
    return m;
}
struct HullRow {
    V center;
    float innerRadius;
    unsigned vertexCount, faceCount, edgeCount;
    V vertices[64];
    Plane planes[64];
    HalfEdge edges[256];
    unsigned char vertexEdges[64], faceEdges[64];
    __device__ Hull view() const {
        return {vertices, planes, edges, int(vertexCount), int(faceCount), int(edgeCount),
                vertexEdges, faceEdges, center, innerRadius};
    }
};
static_assert(sizeof(HullRow) == 2716);

struct Box {
    V vertices[8];
    Plane planes[6];
    __device__ Box(V ext) : planes{{{-1,0,0}, ext.x}, {{1,0,0}, ext.x}, {{0,-1,0}, ext.y},
                                    {{0,1,0}, ext.y}, {{0,0,-1}, ext.z}, {{0,0,1}, ext.z}} {
        for (unsigned i = 0; i < 8; ++i)
            vertices[i] = boxPoint(ext, i);
    }
    const HalfEdge edges[24] = {
        {2,0,2}, {1,5,17}, {1,0,4}, {5,3,20}, {5,0,6}, {6,4,23},
        {6,0,0}, {2,2,18}, {0,1,10}, {3,5,21}, {3,1,12}, {7,2,16},
        {7,1,14}, {4,4,19}, {4,1,8}, {0,3,22}, {3,2,7}, {2,5,9},
        {6,2,11}, {7,4,5}, {1,3,15}, {0,5,1}, {4,3,3}, {5,4,13},
    };
    const unsigned char vertexEdges[8] = {8, 1, 0, 9, 13, 3, 5, 11};
    const unsigned char faceEdges[6] = {0, 8, 16, 20, 19, 21};
    __device__ Hull view() const {
        return {vertices, planes, edges, 8, 6, 24, vertexEdges, faceEdges, {},
                fminf(planes[1].offset, fminf(planes[3].offset, planes[5].offset))};
    }
};

__device__ Manifold collideBoxes(V extA, V extB, V p, Q q, float limit, Cache &cache) {
    const Box a(extA), b(extB);
    return collide(a.view(), b.view(), p, q, limit, cache);
}
} // namespace hullSat
