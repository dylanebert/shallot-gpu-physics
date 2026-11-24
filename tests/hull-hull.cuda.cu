#include "../native/step.cu"
#include "../native/hull-hull.cuh"
#include "box3d/collision.h"
extern "C" {
#include "manifold.h"
}

namespace {
using namespace hullSat;
struct TestHull {
    V vertices[64];
    Plane planes[64];
    HalfEdge edges[256];
    unsigned char vertexEdges[64], faceEdges[64];
    int vertexCount, faceCount, edgeCount;
    V center;
    float innerRadius;
};
struct Case {
    V p, coldP;
    Q q;
    Cache cache;
};
struct Result {
    Query query;
    bool hit;
    Manifold cold, warm;
    Cache coldCache, warmCache;
};
__global__ void axes(const TestHull *boxes, const Case *cases, Result *results, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto &x = boxes[(i % 3 == 2) ? 2 : 0], &y = boxes[1 + (i % 3 != 0)];
    const Hull a{x.vertices, x.planes, x.edges, x.vertexCount, x.faceCount, x.edgeCount, x.vertexEdges, x.faceEdges, x.center, x.innerRadius};
    const Hull b{y.vertices, y.planes, y.edges, y.vertexCount, y.faceCount, y.edgeCount, y.vertexEdges, y.faceEdges, y.center, y.innerRadius};
    auto c = cases[i];
    auto &result = results[i];
    result.query = coldAxes(a, b, c.p, c.q, 0.02f, false);
    result.hit = cachedSeparation(cachedAxis(a, b, c.p, c.q, c.cache), 0.02f, c.cache);
    result.coldCache = {};
    result.cold = collide(a, b, c.coldP, c.q, 0.02f, result.coldCache);
    result.warmCache = result.coldCache;
    result.warm = collide(a, b, c.p, c.q, 0.02f, result.warmCache);
}
V vector(b3Vec3 v) { return {v.x, v.y, v.z}; }
struct RoundCase { V p, q, translation; Q rotation; float radius; P cache; bool capsule; };
struct RoundResult { Manifold m; P cache; };
__global__ void rounded(const TestHull *h, const RoundCase *cases, RoundResult *results, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Hull hull{h->vertices, h->planes, h->edges, h->vertexCount, h->faceCount, h->edgeCount,
                    h->vertexEdges, h->faceEdges, h->center, h->innerRadius};
    const auto c = cases[i];
    P cache = c.cache;
    const auto m = c.capsule
        ? convexCapsule<true>(hull, {}, c.p, c.q, c.translation, c.rotation, c.radius, cache)
        : boxSphere<true>({}, collisionRotate(c.rotation, c.p) + c.translation, c.radius, cache, hull);
    results[i] = {m, cache};
}
TestHull box(const b3HullData *hull) {
    TestHull out{};
    out.vertexCount = hull->vertexCount;
    out.faceCount = hull->faceCount;
    out.edgeCount = hull->edgeCount;
    out.center = vector(hull->center);
    out.innerRadius = hull->innerRadius;
    for (int i = 0; i < out.vertexCount; ++i) {
        out.vertices[i] = vector(b3GetHullPoints(hull)[i]);
        out.vertexEdges[i] = b3GetHullVertices(hull)[i].edge;
    }
    for (int i = 0; i < out.faceCount; ++i) {
        out.faceEdges[i] = b3GetHullFaces(hull)[i].edge;
        const auto p = b3GetHullPlanes(hull)[i];
        out.planes[i] = {vector(p.normal), p.offset};
    }
    for (int i = 0; i < out.edgeCount; ++i) {
        const auto e = b3GetHullEdges(hull)[i];
        out.edges[i] = {e.origin, e.face, e.next};
    }
    return out;
}
P packSimplex(const b3SimplexCache &c, bool capsule) {
    unsigned words = c.count;
    const unsigned bits = capsule ? 7 : 6;
    for (unsigned i = 0; i < c.count; ++i)
        words |= (unsigned(c.indexA[i]) | (unsigned(c.indexB[i]) << 6)) << (3 + bits * i);
    P r{0, c.metric};
    std::memcpy(&r.x, &words, sizeof(words));
    return r;
}

bool checkRound(const TestHull *deviceHull, b3HullData *hull) {
    constexpr int count = 2048;
    RoundCase *cases;
    RoundResult *results;
    check(cudaMallocManaged(&cases, count * sizeof(RoundCase)));
    check(cudaMallocManaged(&results, count * sizeof(RoundResult)));
    b3LocalManifold expected[count]{};
    b3LocalManifoldPoint points[count][2]{};
    unsigned coverage[2][3]{};
    P caches[count]{};
    unsigned seed = 873492;
    auto sample = [&] {
        seed = 1664525u * seed + 1013904223u;
        return float(seed >> 8) * (1.4f / 16777216.0f) - 0.7f;
    };
    for (int i = 0; i < count; i += 2) {
        const bool capsule = i & 2;
        const b3Quat q = b3NormalizeQuat({{sample(), sample(), sample()}, sample()});
        b3Transform xf{{sample(), sample(), sample()}, q};
        const float r = 0.19f;
        const b3Capsule cap{{sample(), sample(), sample()}, {sample(), sample(), sample()}, r};
        const b3Sphere sphere{cap.center1, r};
        b3SimplexCache cache{};
        for (int warm = 0; warm < 2; ++warm) {
            const int k = i + warm;
            cases[k] = {vector(cap.center1), vector(cap.center2), vector(xf.p),
                        {q.v.x, q.v.y, q.v.z, q.s}, r, packSimplex(cache, capsule), capsule};
            auto &m = expected[k];
            m.points = points[k];
            if (capsule) b3CollideHullAndCapsule(&m, 2, hull, &cap, xf, &cache);
            else b3CollideHullAndSphere(&m, 1, hull, &sphere, xf, &cache);
            ++coverage[capsule][m.pointCount];
            caches[k] = packSimplex(cache, capsule);
            xf.p.x += 0.003f;
        }
    }
    rounded<<<count / 64, 64>>>(deviceHull, cases, results, count);
    check(cudaDeviceSynchronize());
    auto close = [](float a, float b) { return std::fabs(a - b) <= 2e-5f; };
    auto closeV = [&](V a, b3Vec3 b) { return close(a.x,b.x) && close(a.y,b.y) && close(a.z,b.z); };
    for (int i = 0; i < count; ++i) {
        const auto &m = results[i].m;
        const auto &ref = expected[i];
        unsigned got, want;
        std::memcpy(&got, &results[i].cache.x, sizeof(got));
        std::memcpy(&want, &caches[i].x, sizeof(want));
        const unsigned active = (1u << (3 + (cases[i].capsule ? 7 : 6) * (want & 7))) - 1;
        if (m.count != unsigned(ref.pointCount) || (m.count && !closeV(m.normal, ref.normal)) ||
            (got & active) != want || !close(results[i].cache.y, caches[i].y)) {
            fprintf(stderr, "round %d capsule %d: count %u/%d, cache %x/%x, normal (%g %g %g)/(%g %g %g)\n",
                    i, cases[i].capsule, m.count, ref.pointCount, got, want, m.normal.x, m.normal.y,
                    m.normal.z, ref.normal.x, ref.normal.y, ref.normal.z);
            return false;
        }
        for (unsigned j = 0; j < m.count; ++j) {
            const auto &p = m.points[j];
            const auto &r = ref.points[j];
            if (!closeV(p.position, r.point) || !close(p.separation, r.separation) ||
                p.feature != b3MakeFeatureId(r.pair)) {
                fprintf(stderr, "round %d capsule %d point %u: feature %.0f/%u, separation %g/%g\n",
                        i, cases[i].capsule, j, p.feature, b3MakeFeatureId(r.pair), p.separation, r.separation);
                return false;
            }
        }
    }
    check(cudaFree(results));
    check(cudaFree(cases));
    printf("cylinder/sphere: %u empty and %u single; cylinder/capsule: %u empty, %u single and %u clipped\n",
           coverage[0][0], coverage[0][1], coverage[1][0], coverage[1][1], coverage[1][2]);
    return coverage[0][0] && coverage[0][1] && coverage[1][0] && coverage[1][1] && coverage[1][2];
}
}

int integrationFixture() {
    const auto a = b3MakeBoxHull(0.65f, 0.31f, 0.52f), b = b3MakeBoxHull(0.41f, 0.52f, 0.28f);
    auto *cylinder = b3CreateCylinder(0.82f, 0.42f, -0.41f, 12);
    const auto src = box(cylinder);
    HullRow row{};
    row.center = src.center;
    row.innerRadius = src.innerRadius;
    row.vertexCount = src.vertexCount;
    row.faceCount = src.faceCount;
    row.edgeCount = src.edgeCount;
    std::memcpy(row.vertices, src.vertices, sizeof(row.vertices));
    std::memcpy(row.planes, src.planes, sizeof(row.planes));
    std::memcpy(row.edges, src.edges, sizeof(row.edges));
    std::memcpy(row.vertexEdges, src.vertexEdges, sizeof(row.vertexEdges));
    std::memcpy(row.faceEdges, src.faceEdges, sizeof(row.faceEdges));
    unsigned words[sizeof(row) / 4];
    std::memcpy(words, &row, sizeof(row));
    for (const unsigned word : words)
        printf("%u ", word);
    puts("");
    for (int kind = 0; kind < 3; ++kind) {
        const auto *floor = kind == 2 ? cylinder : &a.base;
        const auto *shape = kind ? cylinder : &b.base;
        for (int tipped = 0; tipped < 2; ++tipped) {
            const auto q = b3MakeQuatFromAxisAngle({1, 0, 0}, tipped ? 0.43f : 0.0f);
            const b3Vec3 p{0, (kind == 2 ? 0.78f : kind ? 0.68f : 0.79f) + (tipped ? 0.03f : 0.0f), 0};
            b3LocalManifoldPoint points[4]{};
            b3LocalManifold m{};
            m.points = points;
            b3SATCache cache{};
            b3CollideHulls(&m, 4, floor, shape, {p, q}, &cache);
            if (!m.pointCount)
                return 1;
            printf("%d %.9g %.9g %.9g %.9g %.9g %.9g %.9g %d %.9g %.9g %.9g", kind,
                   p.x, p.y, p.z, q.v.x, q.v.y, q.v.z, q.s, m.pointCount, m.normal.x, m.normal.y, m.normal.z);
            for (int i = 0; i < m.pointCount; ++i) {
                const auto pt = m.points[i];
                const unsigned id = pt.pair.index1 | (unsigned(pt.pair.owner1) << 8) |
                                    (unsigned(pt.pair.index2) << 9) | (unsigned(pt.pair.owner2) << 17);
                printf(" %.9g %.9g %.9g %.9g %u", pt.point.x, pt.point.y, pt.point.z, pt.separation, id);
            }
            puts("");
        }
    }
    b3DestroyHull(cylinder);
    return 0;
}

int main(int argc, char **) {
    if (argc > 1)
        return integrationFixture();
    constexpr int count = 2048;
    const auto a = b3MakeBoxHull(0.65f, 0.31f, 0.52f), b = b3MakeBoxHull(0.41f, 0.52f, 0.28f);
    TestHull *boxes;
    Case *cases;
    Result *results;
    check(cudaMallocManaged(&boxes, 3 * sizeof(TestHull)));
    check(cudaMallocManaged(&cases, count * sizeof(Case)));
    check(cudaMallocManaged(&results, count * sizeof(Result)));
    boxes[0] = box(&a.base);
    boxes[1] = box(&b.base);
    auto *cylinder = b3CreateCylinder(0.82f, 0.42f, 0.05f, 12);
    boxes[2] = box(cylinder);
    b3AxisQuery expected[count];
    b3LocalManifoldPoint expectedPoints[count][2][4]{};
    b3LocalManifold expectedManifolds[count][2]{};
    bool hits[count][2];
    unsigned coverage[3][2][3]{};
    auto cover = [](unsigned (&seen)[3], const b3LocalManifold &m, const b3SATCache &cache) {
        if (!m.pointCount)
            ++seen[0];
        else if ((cache.type == b3_faceAxisA || cache.type == b3_faceAxisB) && fabsf(cache.separation) < 0.02f)
            ++seen[1];
        else if (cache.type == b3_edgePairAxis && cache.separation < -0.02f)
            ++seen[2];
    };
    unsigned seed = 113;
    auto sample = [&] {
        seed = 1664525u * seed + 1013904223u;
        return float(seed >> 8) * (2.0f / 16777216.0f) - 1;
    };
    for (int i = 0; i < count; ++i) {
        const auto q = b3NormalizeQuat({{sample(), sample(), sample()}, sample()});
        b3Transform xf{{sample(), sample(), sample()}, q};
        const auto *first = i % 3 == 2 ? cylinder : &a.base;
        const auto *other = i % 3 ? cylinder : &b.base;
        auto &cold = expectedManifolds[i][0];
        cold.points = expectedPoints[i][0];
        b3SATCache cache{};
        b3CollideHulls(&cold, 4, first, other, xf, &cache);
        cover(coverage[i % 3][0], cold, cache);
        hits[i][0] = cache.hit;
        const V coldP = vector(xf.p);
        xf.p.x += 0.002f;
        cases[i] = {vector(xf.p), coldP, {q.v.x, q.v.y, q.v.z, q.s},
                    {cache.separation, static_cast<AxisType>(cache.type), cache.indexA, cache.indexB, 0}};
        auto &warm = expectedManifolds[i][1];
        warm.points = expectedPoints[i][1];
        b3CollideHulls(&warm, 4, first, other, xf, &cache);
        cover(coverage[i % 3][1], warm, cache);
        hits[i][1] = cache.hit;
        expected[i] = b3ComputeSeparatingAxis(first, other, xf, false);
    }
    axes<<<count / 64, 64>>>(boxes, cases, results, count);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) {
        for (int warm = 0; warm < 2; ++warm) {
            const auto &m = warm ? results[i].warm : results[i].cold;
            const auto &ref = expectedManifolds[i][warm];
            const auto cache = warm ? results[i].warmCache : results[i].coldCache;
            if (bool(cache.hit) != hits[i][warm]) {
                fprintf(stderr, "case %d warm %d: contact cache hit differs (%u/%d)\n", i, warm, cache.hit, hits[i][warm]);
                return 1;
            }
            auto close = [](V a, b3Vec3 b) {
                return fabsf(a.x - b.x) <= 2e-5f && fabsf(a.y - b.y) <= 2e-5f && fabsf(a.z - b.z) <= 2e-5f;
            };
            if (m.count != unsigned(ref.pointCount) || (m.count && !close(m.normal, ref.normal))) {
                fprintf(stderr, "case %d warm %d: manifold count/normal differs (%u/%d)\n", i, warm, m.count, ref.pointCount);
                const auto cache = warm ? results[i].warmCache : results[i].coldCache;
                const auto query = results[i].query;
                fprintf(stderr, "  cache %u %u/%u %.9g; axes %.9g %.9g %.9g; warm reference cache %u %u/%u %.9g\n",
                        cache.type, cache.indexA, cache.indexB, cache.separation, query.faceA.separation,
                        query.faceB.separation, query.edge.separation, cases[i].cache.type,
                        cases[i].cache.indexA, cases[i].cache.indexB, cases[i].cache.separation);
                return 1;
            }
            for (unsigned j = 0; j < m.count; ++j) {
                const auto p = m.points[j];
                const auto r = ref.points[j];
                const unsigned id = r.pair.index1 | (unsigned(r.pair.owner1) << 8) |
                                    (unsigned(r.pair.index2) << 9) | (unsigned(r.pair.owner2) << 17);
                if (p.feature != float(id) || !close(p.position, r.point) || !(fabsf(p.separation - r.separation) <= 2e-5f)) {
                    fprintf(stderr, "case %d warm %d point %u: manifold point differs (feature %.0f/%u)\n", i, warm, j, p.feature, id);
                    const auto cache = warm ? results[i].warmCache : results[i].coldCache;
                    fprintf(stderr, "  feature axis %u %u/%u; count %u; separation %.9g/%.9g\n",
                            cache.type, cache.indexA, cache.indexB, m.count, p.separation, r.separation);
                    for (unsigned k = 0; k < m.count; ++k) {
                        const auto x = m.points[k].position;
                        const auto y = ref.points[k].point;
                        fprintf(stderr, "  %u: (%g %g %g) / (%g %g %g)\n", k, x.x, x.y, x.z, y.x, y.y, y.z);
                    }
                    return 1;
                }
            }
        }
        if (i & 1)
            continue;
        const Axis got[]{results[i].query.faceA, results[i].query.faceB, results[i].query.edge};
        const b3SeparatingAxis want[]{expected[i].faceA, expected[i].faceB, expected[i].edge};
        for (int k = 0; k < 3; ++k) {
            const auto g = got[k];
            const auto w = want[k];
            if (g.indexA != w.indexA || g.indexB != w.indexB ||
                (g.separation != w.separation && !(fabsf(g.separation - w.separation) <= 2e-5f)) ||
                fabsf(g.normal.x - w.normal.x) > 2e-5f || fabsf(g.normal.y - w.normal.y) > 2e-5f ||
                fabsf(g.normal.z - w.normal.z) > 2e-5f) {
                fprintf(stderr, "case %d axis %d: device %d/%d %.9g, scalar %d/%d %.9g\n", i, k,
                        g.indexA, g.indexB, g.separation, w.indexA, w.indexB, w.separation);
                return 1;
            }
        }
        if (results[i].hit != (hits[i][1] && expectedManifolds[i][1].pointCount == 0)) {
            fprintf(stderr, "case %d: cached separation differs\n", i);
            return 1;
        }
    }
    if (!checkRound(boxes + 2, cylinder)) return 1;
    b3DestroyHull(cylinder);
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned warm = 0; warm < 2; ++warm) {
            const auto &seen = coverage[i][warm];
            if (!seen[0] || !seen[1] || !seen[2]) {
                fprintf(stderr, "hull %u warm %u: missing separated, shallow-face or deep-edge cases (%u/%u/%u)\n",
                        i, warm, seen[0], seen[1], seen[2]);
                return 1;
            }
            printf("hull %u warm %u: %u separated, %u shallow face, %u deep edge\n", i, warm, seen[0], seen[1], seen[2]);
        }
    }
    puts("2048 rotated box–box, box–cylinder and cylinder–cylinder pairs: scalar cold and warm manifolds agree");
    return 0;
}
