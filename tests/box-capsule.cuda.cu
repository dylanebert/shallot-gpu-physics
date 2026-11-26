#include "../native/step.cu"

#include "box3d/collision.h"
extern "C" {
#include "manifold.h"
}

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
struct Case {
    V ext, p, q, translation;
    Q rotation;
    float radius;
    P cache;
};
struct Result {
    Manifold manifold;
    P cache;
};
__global__ void collide(const Case *cases, Result *results, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto c = cases[i];
    P cache = c.cache;
    results[i] = {boxCapsule(c.ext, c.p, c.q, c.translation, c.rotation, c.radius, cache), cache};
}
b3Vec3 vec(V v) {
    return {v.x, v.y, v.z};
}
P packCache(const b3SimplexCache &cache) {
    unsigned value = cache.count;
    for (unsigned i = 0; i < 4; i++)
        value |= (cache.indexA[i] | (cache.indexB[i] << 3)) << (3 + 4 * i);
    return {float(value), cache.metric};
}
bool close(float a, float b) {
    return std::fabs(a - b) <= 2e-5f;
}
bool close(V a, b3Vec3 b) {
    return close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z);
}
void testManifold() {
    std::vector<Case> cases;
    struct Expected {
        b3Vec3 normal;
        std::array<b3LocalManifoldPoint, 2> points;
        int count;
        P cache;
        unsigned branch;
    };
    std::vector<Expected> expected;
    unsigned seed = 873492;
    const auto random = [&] {
        seed = 1664525u * seed + 1013904223u;
        return (seed >> 8) * 0x1p-24f;
    };
    const auto sample = [&] { return 3 * random() - 1.5f; };
    const auto add = [&](Case c, b3SimplexCache &cache) {
        const auto box = b3MakeBoxHull(c.ext.x, c.ext.y, c.ext.z);
        const b3Capsule capsule{vec(c.p), vec(c.q), c.radius};
        const b3Transform transform{vec(c.translation), {{c.rotation.x, c.rotation.y, c.rotation.z}, c.rotation.w}};
        const b3DistanceInput input{{b3GetHullPoints(&box.base), 8, 0}, {&capsule.center1, 2, 0}, transform, false};
        auto queryCache = cache;
        const float distance = b3ShapeDistance(&input, &queryCache, nullptr, 0).distance;
        c.cache = packCache(cache);
        std::array<b3LocalManifoldPoint, 2> points{};
        b3LocalManifold reference{};
        reference.points = points.data();
        b3CollideHullAndCapsule(&reference, 2, &box.base, &capsule, transform, &cache);
        const unsigned branch = reference.pointCount == 0 ? (distance > c.radius + speculative ? 0 : 5)
                              : distance > 100 * FLT_EPSILON ? (reference.pointCount == 2 ? 1 : 2)
                              : reference.pointCount == 2 ? 3 : 4;
        cases.push_back(c);
        expected.push_back({reference.normal, points, reference.pointCount, packCache(cache), branch});
    };
    for (unsigned i = 0; i < 1024; ++i) {
        const b3Quat rotation = b3NormalizeQuat({{sample(), sample(), sample()}, sample()});
        Case c{{0.8f, 1.1f, 0.6f}, {sample(), sample(), sample()}, {sample(), sample(), sample()},
               {sample(), sample(), sample()}, {rotation.v.x, rotation.v.y, rotation.v.z, rotation.s},
               0.05f + 0.3f * random(), {}};
        b3SimplexCache cache{};
        add(c, cache);
        // A second query moves the capsule while retaining the real first simplex.
        c.translation.z += 0.003f;
        add(c, cache);
    }
    // Run a shallow, clipped contact on every face as well as the rotated sweep.
    constexpr V normals[] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (V n : normals) {
        const V p = n.x != 0 ? V{0, -1.5f, 0} : V{-1.5f, 0, 0};
        const V q = n.x != 0 ? V{0, 1.5f, 0} : V{1.5f, 0, 0};
        b3SimplexCache cache{};
        add({{1, 1, 1}, p, q, {1.125f * n.x, 1.125f * n.y, 1.125f * n.z}, {0, 0, 0, 1}, 0.25f, {}}, cache);
        if (expected.back().branch != 1)
            throw std::runtime_error("axis-aligned fixture did not reach the shallow face branch");
    }
    Case *deviceCases;
    Result *deviceResults;
    check(cudaMalloc(&deviceCases, cases.size() * sizeof(Case)));
    check(cudaMalloc(&deviceResults, cases.size() * sizeof(Result)));
    check(cudaMemcpy(deviceCases, cases.data(), cases.size() * sizeof(Case), cudaMemcpyHostToDevice));
    collide<<<(cases.size() + 63) / 64, 64>>>(deviceCases, deviceResults, cases.size());
    check(cudaGetLastError());
    std::vector<Result> results(cases.size());
    check(cudaMemcpy(results.data(), deviceResults, results.size() * sizeof(Result), cudaMemcpyDeviceToHost));
    check(cudaFree(deviceResults));
    check(cudaFree(deviceCases));

    std::array<unsigned, 6> counts{};
    for (unsigned i = 0; i < cases.size(); ++i) {
        const auto &e = expected[i];
        const auto &r = results[i];
        ++counts[e.branch];
        if (r.manifold.count != e.count || std::memcmp(&r.cache, &e.cache, sizeof(P)) != 0 ||
            (r.manifold.count && !close(r.manifold.normal, e.normal))) {
            std::fprintf(stderr, "case %u (branch %u): count %u/%d, cache (%g, %a)/(%g, %a)\n", i, e.branch,
                         r.manifold.count, e.count, r.cache.x, r.cache.y, e.cache.x, e.cache.y);
            throw std::runtime_error("manifold count, normal or cache differs");
        }
        for (unsigned j = 0; j < r.manifold.count; ++j) {
            const auto &p = r.manifold.points[j];
            const auto &q = e.points[j];
            if (!close(p.position, q.point) || !close(p.separation, q.separation) || p.feature != b3MakeFeatureId(q.pair)) {
                std::fprintf(stderr, "case %u (branch %u), point %u: feature %g/%u, separation %g/%g\n", i, e.branch,
                             j, p.feature, b3MakeFeatureId(q.pair), p.separation, q.separation);
                throw std::runtime_error("manifold point differs");
            }
        }
    }
    constexpr const char *branches[] = {"separated", "shallow face", "shallow single", "deep face", "deep edge", "other empty"};
    for (unsigned i = 0; i < counts.size(); ++i) {
        std::printf("%s: %u\n", branches[i], counts[i]);
        if (i < 5 && !counts[i])
            throw std::runtime_error("missing manifold branch");
    }
}

void testWarmStart() {
    Scene s{};
    s.worlds = 1;
    s.nb = 2;
    s.ns = 2;
    s.nc = 1;
    s.broadStride = broadHeader + 16;
    check(cudaMallocManaged(&s.bodies, 2 * sizeof(Body)));
    check(cudaMallocManaged(&s.contacts, sizeof(Contact)));
    check(cudaMallocManaged(&s.broad, s.broadStride * sizeof(unsigned)));
    Shape *shapes;
    check(cudaMallocManaged(&shapes, 2 * sizeof(Shape)));
    s.shapes = shapes;
    for (unsigned i = 0; i < 2; ++i) {
        s.bodies[i] = {};
        s.bodies[i].q.w = s.bodies[i].dq.w = 1;
        shapes[i] = {{i, 1, 0, 0}, {0, 0, 0, 0.5f}, {}};
        const Q corners[] = {{-2, -2, -2, 0}, {2, 2, 2, 0}};
        std::memcpy(s.broad + broadHeader + 8 * i, corners, sizeof(corners));
    }
    s.bodies[1].mass.x = 1;
    auto &c = s.contacts[0];
    c = {};
    c.ids.y = 1;
    c.shapes = {0, 1, 1, 0};
    const auto prepare = [&](float x) {
        s.bodies[1].origin.x = x;
        prepareContacts<<<1, 1>>>(s, false);
        check(cudaDeviceSynchronize());
    };
    const auto store = [&] {
        storeContacts<<<1, 1>>>(s);
        check(cudaDeviceSynchronize());
    };
    prepare(0.99f);
    if (c.ids.w != 1)
        throw std::runtime_error("initial contact missing");
    // Install nonzero solved impulses, then let the production store and prepare stages carry them.
    c.shapes.z = 3;
    c.friction = {0.2f, 0.3f, 0, 0.4f};
    c.rolling = {0.1f, 0, 0, 0};
    store();
    if (c.storedF.w != 0.4f || c.storedR.x != 0.1f)
        throw std::runtime_error("touching impulses not stored");
    prepare(1.04f);
    if (c.ids.w != 0 || (c.shapes.z & 4) || !(c.shapes.z & 16))
        throw std::runtime_error("pair did not separate inside its overlapping fat bounds");
    c.shapes.z = 1;
    store();
    std::printf("separated: stored twist %g, rolling %g\n", c.storedF.w, c.storedR.x);
    if (c.storedF.x || c.storedF.y || c.storedF.z || c.storedF.w || c.storedR.x || c.storedR.y || c.storedR.z)
        throw std::runtime_error("empty manifold restored stale impulses");
    prepare(0.99f);
    if (c.ids.w != 1 || !(c.shapes.z & 8) || c.friction.x || c.friction.y || c.friction.w || c.rolling.x)
        throw std::runtime_error("new manifold did not start cold");
    check(cudaFree(shapes));
    check(cudaFree(s.broad));
    check(cudaFree(s.contacts));
    check(cudaFree(s.bodies));
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "lifetime")
            testWarmStart();
        else
            testManifold();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
