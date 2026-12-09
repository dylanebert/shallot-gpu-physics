// Derived from Box3D manifold.c and contact_solver.c and Shallot contact_wide.rs.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
struct Point {
    Q ra, rb, impulse, stored;
};
struct Shape {
    uint4 info;
    Q a, b;
};
constexpr unsigned maxManifoldPoints = 4;
struct Contact {
    uint4 ids, shapes;
    Q material, normal, t1, t2, ca, cb, tm, friction, rolling, storedF, storedR;
    Point points[maxManifoldPoints];
};
static_assert(sizeof(Shape) == 12 * sizeof(float));
constexpr unsigned contactFloats = sizeof(Contact) / sizeof(float);
static_assert(contactFloats == 116);
namespace hullSat { struct HullRow; }
struct Scene {
    unsigned worlds, nb, nj, nc, ns, broadStride, colorBound, colorCount;
    Body *bodies;
    Joint *joints;
    Contact *contacts;
    const Shape *shapes;
    unsigned *broad;
    unsigned *contactIndex;
    const unsigned *colors;
    const unsigned *order;
    const unsigned *offsets;
    const hullSat::HullRow *hulls;
    unsigned *overflowIndex;
};
constexpr unsigned none = 0xffffffffu, broadHeader = 28;
constexpr float speculative = 0.02f;
__device__ V min(V a, V b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
}
__device__ V max(V a, V b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
}
__device__ bool anyGreater(V a, V b) {
    return a.x > b.x || a.y > b.y || a.z > b.z;
}
__device__ V splat(float x) {
    return {x, x, x};
}
__device__ unsigned *index(const Scene &s, unsigned world, unsigned color) {
    return s.contactIndex + (world * 23 + color) * (s.colorBound + 1);
}
__device__ V readCorner(const unsigned *p) {
    return {__uint_as_float(p[0]), __uint_as_float(p[1]), __uint_as_float(p[2])};
}
__device__ void writeCorner(unsigned *p, V v) {
    p[0] = __float_as_uint(v.x);
    p[1] = __float_as_uint(v.y);
    p[2] = __float_as_uint(v.z);
}
__device__ bool fatOverlap(const unsigned *base, unsigned a, unsigned b) {
    const auto l = base + broadHeader + 8 * a, r = base + broadHeader + 8 * b;
    return !anyGreater(readCorner(r), readCorner(l + 4)) &&
           !anyGreater(readCorner(l), readCorner(r + 4));
}
__device__ void clearState(Contact &c) {
    c.ids.z = none;
    c.ids.w = 0;
    c.storedF = {};
    c.storedR = {};
    c.material.w = 0;
    c.normal.w = 0;
}
__global__ void updatePairs(Scene s) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= s.worlds)
        return;
    auto base = s.broad + world * s.broadStride;
    auto stack = base + broadHeader + 8 * s.ns, rows = stack + s.nc;
    for (unsigned r = 0; r < s.nc; ++r) {
        auto &c = s.contacts[world * s.nc + r];
        if ((c.shapes.z & 1) || !fatOverlap(base, c.shapes.x, c.shapes.y))
            continue;
        const unsigned id = base[1] > 0 ? stack[--base[1]] : base[0]++;
        rows[id] = r;
        clearState(c);
        c.shapes.z = 1;
        c.shapes.w = id;
    }
}
__device__ void releaseColor(unsigned *base, Contact &c, unsigned nb) {
    if (c.ids.z < 23)
        base[4 + c.ids.z] &= ~((1u << (c.ids.x % nb)) | (1u << (c.ids.y % nb)));
    c.ids.z = none;
}
__device__ void assignColor(unsigned *base, Contact &c, const Scene &s) {
    const unsigned ba = 1u << (c.ids.x % s.nb), bb = 1u << (c.ids.y % s.nb);
    const bool da = s.bodies[c.ids.x].mass.x > 0, db = s.bodies[c.ids.y].mass.x > 0;
    unsigned color = 23;
    if (da && db) {
        for (unsigned k = 0; k < 20; ++k)
            if (!(base[4 + k] & (ba | bb))) {
                base[4 + k] |= ba | bb;
                color = k;
                break;
            }
    } else {
        const unsigned bit = da ? ba : bb;
        for (unsigned k = 22; k >= 1; --k)
            if (!(base[4 + k] & bit)) {
                base[4 + k] |= bit;
                color = k;
                break;
            }
    }
    c.ids.z = color;
}
__global__ void updateGraph(Scene s) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= s.worlds)
        return;
    auto base = s.broad + world * s.broadStride;
    auto stack = base + broadHeader + 8 * s.ns, rows = stack + s.nc;
    // Box3D constraint_graph.c: append overflow contacts and swap-remove on exit.
    // Persist the local index in the contact snapshot; rebuild the dispatch list after restore.
    auto overflow = s.overflowIndex + world * s.nc;
    if (base[3])
        for (unsigned r = 0; r < s.nc; ++r) {
            const auto &c = s.contacts[world * s.nc + r];
            if (c.ids.z == 23)
                overflow[__float_as_uint(c.t1.w)] = world * s.nc + r;
        }
    auto removeColor = [&](Contact &c) {
        if (c.ids.z == 23) {
            const unsigned slot = __float_as_uint(c.t1.w);
            const unsigned last = overflow[--base[3]];
            overflow[slot] = last;
            s.contacts[last].t1.w = __uint_as_float(slot);
            c.t1.w = 0;
        }
        releaseColor(base, c, s.nb);
    };
    for (unsigned id = 0; id < base[0]; ++id) {
        const unsigned r = rows[id];
        if (r == none)
            continue;
        auto &c = s.contacts[world * s.nc + r];
        const unsigned flags = c.shapes.z;
        if (flags & 4) {
            if (flags & 2)
                removeColor(c);
            stack[base[1]++] = id;
            rows[id] = none;
            clearState(c);
            c.shapes.z = 0;
            c.shapes.w = none;
        } else if (flags & 8) {
            assignColor(base, c, s);
            if (c.ids.z == 23) {
                c.t1.w = __uint_as_float(base[3]);
                overflow[base[3]++] = world * s.nc + r;
            }
            c.shapes.z = 3;
        } else if (flags & 16) {
            removeColor(c);
            c.shapes.z = 1;
        }
    }
    for (unsigned c = 0; c < 23; ++c)
        *index(s, world, c) = 0;
    for (unsigned r = 0; r < s.nc; ++r) {
        const unsigned i = world * s.nc + r;
        const auto ids = s.contacts[i].ids;
        if (ids.z >= 23 || ids.w == 0)
            continue;
        auto list = index(s, world, ids.z);
        if (list[0] >= s.colorBound) {
            if (base[2] == 0) {
                base[2] = ids.z + 1;
            }
            continue;
        }
        list[++list[0]] = i;
    }
}
__global__ void finalizeShapes(Scene s, const unsigned *resetMask = nullptr) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.worlds * s.ns)
        return;
    const unsigned world = i / s.ns, k = i % s.ns;
    if (resetMask && !resetMask[world])
        return;
    const auto &shape = s.shapes[k];
    const auto &b = s.bodies[world * s.nb + shape.info.x];
    if (b.mass.x == 0)
        return;
    const V p = xyz(b.origin) + rotate(b.q, xyz(shape.a));
    const V q = xyz(b.origin) + rotate(b.q, xyz(shape.b));
    const V r = splat(shape.a.w), extra = splat(speculative);
    V lower = min(p, q) - r, upper = max(p, q) + r;
    if (shape.info.y >= 2) {
        const auto ext = xyz(shape.b);
        lower = upper = p + rotate(b.q, boxPoint(ext, 0));
        for (unsigned j = 1; j < 8; ++j) {
            const V v = p + rotate(b.q, boxPoint(ext, j));
            lower = min(lower, v);
            upper = max(upper, v);
        }
    }
    lower = lower - extra;
    upper = upper + extra;
    auto fat = s.broad + world * s.broadStride + broadHeader + 8 * k;
    if (anyGreater(readCorner(fat), lower) || anyGreater(upper, readCorner(fat + 4))) {
        const V margin = splat(shape.b.w);
        writeCorner(fat, lower - margin);
        writeCorner(fat + 4, upper + margin);
    }
}

struct Manifold {
    V normal;
    unsigned count;
    struct { V position; float separation, feature; } points[maxManifoldPoints];
};
#include "capsule.cuh"
#include "hull-hull.cuh"
template<bool Mesh = false>
__device__ Manifold boxSphere(V ext, V c, float radius, P &cache, hullSat::Hull hull = {}) {
    const auto witness = Mesh ? boxDistance<false, true>({}, c, c, {}, {}, cache, hull.vertices, hull.vertexCount)
                              : boxPointDistance(ext, c, cache);
    cache = witness.cache;
    const float distance = witness.distance;
    if (distance > radius + speculative) {
        cache = {};
        return {};
    }
    Manifold m{};
    m.count = 1;
    auto &point = m.points[0];
    if (distance > 100 * FLT_EPSILON) {
        m.normal = (1.0f / distance) * (witness.b - witness.a);
        point.separation = distance - radius;
    } else {
        const V faces[] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
        float best = -FLT_MAX;
        for (int i = 0; i < (Mesh ? hull.faceCount : 6); ++i) {
            const V face = Mesh ? hull.planes[i].normal : faces[i];
            const float s = Mesh ? gjkDot(face, c) - hull.planes[i].offset
                                 : dot(face, c) - dot({fabsf(face.x), fabsf(face.y), fabsf(face.z)}, ext);
            if (s > best) {
                best = s;
                m.normal = face;
            }
        }
        point.separation = best - radius;
    }
    const V ca = c - roundedScale(gjkDot(c - witness.a, m.normal), m.normal);
    const V cb = c - roundedScale(radius, m.normal);
    point.position = 0.5f * ca + 0.5f * cb;
    return m;
}
__device__ Q invMulQuat(Q a, Q b) {
    return pack(cross(xyz(b), xyz(a)) + a.w * xyz(b) - b.w * xyz(a),
                a.w * b.w + dot(xyz(a), xyz(b)));
}
__device__ V invRotate(Q q, V v) {
    return v + 2.0f * cross(xyz(q), cross(xyz(q), v) - q.w * v);
}
__device__ Matrix matrixFromQuat(Q q) {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z,
                xw = q.x * q.w;
    const float yz = q.y * q.z, yw = q.y * q.w, zw = q.z * q.w;
    return {{1 - 2 * (yy + zz), 2 * (xy + zw), 2 * (xz - yw)},
            {2 * (xy - zw), 1 - 2 * (xx + zz), 2 * (yz + xw)},
            {2 * (xz + yw), 2 * (yz - xw), 1 - 2 * (xx + yy)}};
}
#include "box-capsule.cuh"
__device__ V perpendicular(V n) {
    return fabsf(n.x) > 0.5f ? unit({n.y, -n.x, 0}) : unit({0, n.z, -n.y});
}
// Fields are read and written in place: a copy of the row, indexed by point, lives in local memory.
__global__ void prepareContacts(Scene s) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= s.worlds * s.nc)
        return;
    // Neighboring lanes visit the same pair in different worlds.
    const unsigned world = t % s.worlds;
    const unsigned i = world * s.nc + t / s.worlds;
    if (!(s.contacts[i].shapes.z & 1))
        return;
    Contact &c = s.contacts[i];
    const uint4 ids = c.ids, shapes = c.shapes;
    unsigned flags = shapes.z;
    if (!fatOverlap(s.broad + world * s.broadStride, shapes.x, shapes.y)) {
        c.shapes.z = flags | 4;
        c.ids.w = 0;
        return;
    }
    const auto &a = s.bodies[ids.x];
    const auto &b = s.bodies[ids.y];
    const auto &sa = s.shapes[shapes.x];
    const auto &sb = s.shapes[shapes.y];
    const V originAB = roundedAdd(xyz(a.origin), -xyz(b.origin));
    // The hull queries use Box3D's separately rounded relative frame.
    const bool hullPair = sa.info.y == 3 || sb.info.y == 3;
    const Q relativeQ = hullPair ? collisionInvMulQuat(a.q, b.q) : invMulQuat(a.q, b.q);
    const V relativeP = hullPair ? collisionInvRotate(a.q, -originAB) : invRotate(a.q, -originAB);
    const V center = rotate(relativeQ, xyz(sb.a)) + relativeP;
    P cache = {c.material.w, c.normal.w};
    const V end = rotate(relativeQ, xyz(sb.b)) + relativeP;
    Manifold m;
    if (sa.info.y == 3 && sb.info.y == 3) {
        const unsigned packed = static_cast<unsigned>(cache.x);
        hullSat::Cache sat{cache.y, static_cast<hullSat::AxisType>(packed & 7),
                           static_cast<unsigned char>(packed >> 3), static_cast<unsigned char>(packed >> 11), 0};
        m = hullSat::collide(s.hulls[sa.info.z].view(), s.hulls[sb.info.z].view(), relativeP, relativeQ, speculative, sat);
        cache = {float(unsigned(sat.type) | (unsigned(sat.indexA) << 3) | (unsigned(sat.indexB) << 11)), sat.separation};
    } else if (sa.info.y == 3) {
        const auto hull = s.hulls[sa.info.z].view();
        if (sb.info.y == 0)
            m = convexCapsule<true>(hull, {}, xyz(sb.a), xyz(sb.b), relativeP, relativeQ, sb.a.w, cache);
        else
            m = boxSphere<true>({}, collisionRotate(relativeQ, xyz(sb.a)) + relativeP, sb.a.w, cache, hull);
    } else if (sa.info.y == 2) {
        if (sb.info.y >= 2) {
            const unsigned packed = static_cast<unsigned>(cache.x);
            hullSat::Cache sat{cache.y, static_cast<hullSat::AxisType>(packed & 7),
                               static_cast<unsigned char>(packed >> 3), static_cast<unsigned char>(packed >> 11), 0};
            const V offset = xyz(sa.a);
            if (sb.info.y == 2) {
                m = hullSat::collideBoxes(xyz(sa.b), xyz(sb.b), center - offset, relativeQ, speculative, sat);
            } else {
                const hullSat::Box box(xyz(sa.b));
                m = hullSat::collide(box.view(), s.hulls[sb.info.z].view(), relativeP - offset, relativeQ, speculative, sat);
            }
            for (unsigned k = 0; k < m.count; ++k)
                m.points[k].position = m.points[k].position + offset;
            cache = {float(unsigned(sat.type) | (unsigned(sat.indexA) << 3) | (unsigned(sat.indexB) << 11)), sat.separation};
        } else if (sb.info.y == 0) {
            // The row tag identifies the capsule cache encoding even when its simplex is empty.
            constexpr unsigned segmentCache = 1u << 19;
            cache.x = float(static_cast<unsigned>(cache.x) & (segmentCache - 1));
            m = boxCapsule(xyz(sa.b), xyz(sb.a), xyz(sb.b), relativeP, relativeQ, sb.a.w, cache);
            cache.x += float(segmentCache);
        } else {
            m = boxSphere(xyz(sa.b), center, sb.a.w, cache);
        }
    } else if (sb.info.y == 1) {
        m = segmentSphere(xyz(sa.a), xyz(sa.b), sa.a.w, center, sb.a.w, sa.info.y == 1);
    } else {
        m = capsules(xyz(sa.a), xyz(sa.b), sa.a.w, center, end, sb.a.w);
    }
    const Matrix ma = matrixFromQuat(a.q);
    const V n = ma * m.normal, t1 = perpendicular(n), t2 = cross(t1, n);
    const bool wasTouching = (flags & 2) != 0;
    if (m.count && !wasTouching)
        flags |= 8;
    if (!m.count && wasTouching)
        flags |= 16;
    if (!m.count) {
        c.material.w = cache.x;
        c.normal = pack(n, cache.y);
        c.t1 = pack(t1, c.t1.w);
        c.t2 = pack(t2);
        c.ca = {};
        c.cb = {};
        c.shapes.z = flags;
        c.ids.w = 0;
        c.storedF = {};
        c.storedR = {};
        return;
    }
    const auto ia = inertia(a), ib = inertia(b);
    const float mm = a.mass.x + b.mass.x;
    // Unlike Box3D contact.c:867–878, A still contracts; matching it raised Go1's floor ratio from 0.904610 to 4.768243.
    const V centerA = rotate(a.q, xyz(a.center));
    // Box3D contact.c:868 shifts the manifold by the separately rounded rotation.
    const V centerB = collisionRotate(b.q, xyz(b.center));
    Point points[maxManifoldPoints];
    V sumA{}, sumB{};
    float weight = 0;
    for (unsigned k = 0; k < m.count; ++k) {
        const auto mp = m.points[k];
        const V anchor = ma * mp.position;
        const V ra = anchor - centerA, rb = (anchor + originAB) - centerB;
        const V an = cross(ra, n), bn = cross(rb, n);
        float old = 0;
        for (unsigned j = 0; j < ids.w; ++j)
            if (c.points[j].stored.y == mp.feature)
                old = c.points[j].stored.x;
        auto &p = points[k];
        // Box3D rounds the anchor projection before subtracting it at every cadence.
        const float baseSeparation = __fsub_rn(mp.separation, gjkDot(roundedAdd(rb, -ra), n));
        p.ra = pack(ra, baseSeparation);
        p.rb = pack(rb, reciprocal(mm + dot(an, ia * an) + dot(bn, ib * bn)));
        p.impulse = {old, 0, dot(n, xyz(b.v) + cross(xyz(b.w), rb) - xyz(a.v) - cross(xyz(a.w), ra)), 0};
        p.stored = {old, mp.feature, mp.separation, 0};
        const float w = clamp(2.0f - mp.separation * (1.0f / speculative), 1e-10f, 1);
        sumA += w * ra;
        sumB += w * rb;
        weight += w;
    }
    const V ca = (1.0f / weight) * sumA, cb = (1.0f / weight) * sumB;
    const V a1 = cross(ca, t1), a2 = cross(ca, t2), b1 = cross(cb, t1), b2 = cross(cb, t2);
    const Q storedF = c.storedF;
    c.material.w = cache.x;
    c.normal = pack(n, cache.y);
    c.t1 = pack(t1, c.t1.w);
    c.t2 = pack(t2);
    c.shapes.z = flags;
    c.ids.w = m.count;
    for (unsigned k = 0; k < m.count; ++k) {
        points[k].impulse.w = length(xyz(points[k].ra) - ca);
        c.points[k] = points[k];
    }
    c.ca = pack(ca);
    c.cb = pack(cb);
    c.tm = {mm + dot(a1, ia * a1) + dot(b1, ib * b1), dot(a1, ia * a2) + dot(b1, ib * b2),
            mm + dot(a2, ia * a2) + dot(b2, ib * b2), 0};
    c.friction = {dot(xyz(storedF), t1), dot(xyz(storedF), t2),
                  reciprocal(dot(n, (ia + ib) * n)), storedF.w};
    c.rolling = c.storedR;
}
__device__ void warmContact(Body *bodies, const Contact &c) {
    if (!c.ids.w)
        return;
    auto &a = bodies[c.ids.x];
    auto &b = bodies[c.ids.y];
    const auto ia = inertia(a), ib = inertia(b);
    V va = xyz(a.v), vb = xyz(b.v), wa = xyz(a.w), wb = xyz(b.w);
    for (unsigned k = 0; k < c.ids.w; ++k) {
        const auto &cp = c.points[k];
        const V p = cp.impulse.x * xyz(c.normal);
        va -= a.mass.x * p;
        vb += b.mass.x * p;
        wa -= ia * cross(xyz(cp.ra), p);
        wb += ib * cross(xyz(cp.rb), p);
    }
    const V p = c.friction.x * xyz(c.t1) + c.friction.y * xyz(c.t2);
    const V angular = c.friction.w * xyz(c.normal) + xyz(c.rolling);
    va -= a.mass.x * p;
    vb += b.mass.x * p;
    wa -= ia * (cross(xyz(c.ca), p) + angular);
    wb += ib * (cross(xyz(c.cb), p) + angular);
    saveVelocity(a, va, wa);
    saveVelocity(b, vb, wb);
}
__device__ void restituteContact(Body *bodies, Contact &c) {
    if (!c.ids.w || c.material.z == 0)
        return;
    auto &a = bodies[c.ids.x];
    auto &b = bodies[c.ids.y];
    const auto ia = inertia(a), ib = inertia(b);
    V va = xyz(a.v), vb = xyz(b.v), wa = xyz(a.w), wb = xyz(b.w);
    const V n = xyz(c.normal);
    for (unsigned k = 0; k < c.ids.w; ++k) {
        auto &cp = c.points[k];
        if (cp.impulse.z > -1 || cp.impulse.y == 0)
            continue;
        const V ra = xyz(cp.ra), rb = xyz(cp.rb);
        const float speed = dot(vb + cross(wb, rb) - va - cross(wa, ra), n);
        const float old = cp.impulse.x;
        cp.impulse.x = fmaxf(old - cp.rb.w * (speed + c.material.z * cp.impulse.z), 0);
        const float delta = cp.impulse.x - old;
        cp.impulse.y += delta;
        const V p = delta * n;
        va -= a.mass.x * p;
        vb += b.mass.x * p;
        wa -= ia * cross(ra, p);
        wb += ib * cross(rb, p);
    }
    saveVelocity(a, va, wa);
    saveVelocity(b, vb, wb);
}
__device__ void storeContact(Contact &c) {
    // An empty manifold has no constraint to store, even when its broad-phase pair lives on.
    if (!c.ids.w)
        return;
    c.storedF = pack(c.friction.x * xyz(c.t1) + c.friction.y * xyz(c.t2), c.friction.w);
    c.storedR = c.rolling;
    for (unsigned k = 0; k < c.ids.w; ++k)
        c.points[k].stored.x = c.points[k].impulse.x;
}

__global__ void storeOverflowContacts(Scene s) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world < s.worlds)
        for (unsigned j = 0; j < s.broad[world * s.broadStride + 3]; ++j)
            storeContact(s.contacts[s.overflowIndex[world * s.nc + j]]);
}
__global__ void storeContacts(Scene s) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.worlds * s.nc && s.contacts[i].ids.z != 23)
        storeContact(s.contacts[i]);
}

enum Mode { Warm, Solve, Relax, Restitution };
// Keep the fixed contact solve's original call and arithmetic shape: passing the
// interval through even an optimized template changes the neighboring joint solve's rounding.
#define FIXED_STEP true
#define STEP_PARAMS
#define STEP_ARGS
#define STEP_INTERVAL defaultH
#define STEP_INV_INTERVAL defaultInvH
#define JOINT_HERTZ defaultJointHertz
#define PUSH_SPEED defaultContactSpeed
#define STATIC_SOFTNESS defaultSoft(60, 5)
#define CONTACT_SOFTNESS defaultSoft(30, 10)
#include "colored-solve.cuh"
#undef FIXED_STEP
#undef STEP_PARAMS
#undef STEP_ARGS
#undef STEP_INTERVAL
#undef STEP_INV_INTERVAL
#undef JOINT_HERTZ
#undef STATIC_SOFTNESS
#undef CONTACT_SOFTNESS
#undef PUSH_SPEED

namespace timed {
#define FIXED_STEP false
#define STEP_PARAMS , StepTiming timing
#define STEP_ARGS , timing
#define STEP_INTERVAL timing.h
#define STEP_INV_INTERVAL timing.invH
#define JOINT_HERTZ timing.jointHertz
#define PUSH_SPEED timing.contactSpeed
#define STATIC_SOFTNESS soft<false>(timing.h, 2 * timing.contactHertz, 5)
#define CONTACT_SOFTNESS soft<false>(timing.h, timing.contactHertz, 10)
#include "colored-solve.cuh"
#undef FIXED_STEP
#undef STEP_PARAMS
#undef STEP_ARGS
#undef STEP_INTERVAL
#undef STEP_INV_INTERVAL
#undef JOINT_HERTZ
#undef STATIC_SOFTNESS
#undef CONTACT_SOFTNESS
#undef PUSH_SPEED
} // namespace timed
