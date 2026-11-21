#include "../native/step.cu"
#include "../native/hull-hull.cuh"
#include "box3d/collision.h"
extern "C" {
#include "manifold.h"
}

namespace {
using namespace hullSat;
struct Box {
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
__global__ void axes(const Box *boxes, const Case *cases, Result *results, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto &x = boxes[0], &y = boxes[1 + (i & 1)];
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
Box box(const b3HullData *hull) {
    Box out{};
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
}

int main() {
    constexpr int count = 2048;
    const auto a = b3MakeBoxHull(0.65f, 0.31f, 0.52f), b = b3MakeBoxHull(0.41f, 0.52f, 0.28f);
    Box *boxes;
    Case *cases;
    Result *results;
    check(cudaMallocManaged(&boxes, 3 * sizeof(Box)));
    check(cudaMallocManaged(&cases, count * sizeof(Case)));
    check(cudaMallocManaged(&results, count * sizeof(Result)));
    boxes[0] = box(&a.base);
    boxes[1] = box(&b.base);
    auto *cylinder = b3CreateCylinder(0.82f, 0.42f, 0.05f, 12);
    boxes[2] = box(cylinder);
    b3AxisQuery expected[count];
    b3LocalManifoldPoint expectedPoints[count][2][4]{};
    b3LocalManifold expectedManifolds[count][2]{};
    bool hits[count];
    unsigned coverage[2][3]{};
    unsigned seed = 113;
    auto sample = [&] {
        seed = 1664525u * seed + 1013904223u;
        return float(seed >> 8) * (2.0f / 16777216.0f) - 1;
    };
    for (int i = 0; i < count; ++i) {
        const auto q = b3NormalizeQuat({{sample(), sample(), sample()}, sample()});
        b3Transform xf{{sample(), sample(), sample()}, q};
        const auto *other = (i & 1) ? cylinder : &b.base;
        auto &cold = expectedManifolds[i][0];
        cold.points = expectedPoints[i][0];
        b3SATCache cache{};
        b3CollideHulls(&cold, 4, &a.base, other, xf, &cache);
        auto &seen = coverage[i & 1];
        if (!cold.pointCount)
            ++seen[0];
        else if ((cache.type == b3_faceAxisA || cache.type == b3_faceAxisB) && fabsf(cache.separation) < 0.02f)
            ++seen[1];
        else if (cache.type == b3_edgePairAxis && cache.separation < -0.02f)
            ++seen[2];
        const V coldP = vector(xf.p);
        xf.p.x += 0.002f;
        cases[i] = {vector(xf.p), coldP, {q.v.x, q.v.y, q.v.z, q.s},
                    {cache.separation, static_cast<AxisType>(cache.type), cache.indexA, cache.indexB, 0}};
        auto &warm = expectedManifolds[i][1];
        warm.points = expectedPoints[i][1];
        b3CollideHulls(&warm, 4, &a.base, other, xf, &cache);
        hits[i] = cache.hit && warm.pointCount == 0;
        expected[i] = b3ComputeSeparatingAxis(&a.base, other, xf, false);
    }
    axes<<<count / 64, 64>>>(boxes, cases, results, count);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) {
        for (int warm = 0; warm < 2; ++warm) {
            const auto &m = warm ? results[i].warm : results[i].cold;
            const auto &ref = expectedManifolds[i][warm];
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
        if (results[i].hit != hits[i]) {
            fprintf(stderr, "case %d: cached separation differs\n", i);
            return 1;
        }
    }
    b3DestroyHull(cylinder);
    for (unsigned i = 0; i < 2; ++i) {
        const auto &seen = coverage[i];
        if (!seen[0] || !seen[1] || !seen[2]) {
            fprintf(stderr, "hull %u: missing separated, shallow-face or deep-edge cases (%u/%u/%u)\n",
                    i, seen[0], seen[1], seen[2]);
            return 1;
        }
        printf("hull %u: %u separated, %u shallow face, %u deep edge\n", i, seen[0], seen[1], seen[2]);
    }
    puts("2048 rotated box–box and box–cylinder pairs: scalar cold and warm manifolds agree");
    return 0;
}
