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
    if (color == 23)
        base[2] = 1;
    c.ids.z = color;
}
__global__ void updateGraph(Scene s) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= s.worlds)
        return;
    auto base = s.broad + world * s.broadStride;
    auto stack = base + broadHeader + 8 * s.ns, rows = stack + s.nc;
    for (unsigned id = 0; id < base[0]; ++id) {
        const unsigned r = rows[id];
        if (r == none)
            continue;
        auto &c = s.contacts[world * s.nc + r];
        const unsigned flags = c.shapes.z;
        if (flags & 4) {
            if (flags & 2)
                releaseColor(base, c, s.nb);
            stack[base[1]++] = id;
            rows[id] = none;
            clearState(c);
            c.shapes.z = 0;
            c.shapes.w = none;
        } else if (flags & 8) {
            assignColor(base, c, s);
            c.shapes.z = 3;
        } else if (flags & 16) {
            releaseColor(base, c, s.nb);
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
            base[2] = 1;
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
    if (shape.info.y == 2) {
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
__device__ Manifold boxSphere(V ext, V c, float radius, P &cache) {
    const auto witness = boxPointDistance(ext, c, cache);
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
        for (V face : faces) {
            const float s = dot(face, c) - dot({fabsf(face.x), fabsf(face.y), fabsf(face.z)}, ext);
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
#include "hull-hull.cuh"
__device__ V perpendicular(V n) {
    return fabsf(n.x) > 0.5f ? unit({n.y, -n.x, 0}) : unit({0, n.z, -n.y});
}
// Fields are read and written in place: a copy of the row, indexed by point, lives in local memory.
__global__ void prepareContacts(Scene s) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.worlds * s.nc || !(s.contacts[i].shapes.z & 1))
        return;
    Contact &c = s.contacts[i];
    const uint4 ids = c.ids, shapes = c.shapes;
    unsigned flags = shapes.z;
    if (!fatOverlap(s.broad + (i / s.nc) * s.broadStride, shapes.x, shapes.y)) {
        c.shapes.z = flags | 4;
        c.ids.w = 0;
        return;
    }
    const auto &a = s.bodies[ids.x];
    const auto &b = s.bodies[ids.y];
    const auto &sa = s.shapes[shapes.x];
    const auto &sb = s.shapes[shapes.y];
    const V originAB = roundedAdd(xyz(a.origin), -xyz(b.origin));
    const Q relativeQ = invMulQuat(a.q, b.q);
    const V relativeP = invRotate(a.q, -originAB);
    const V center = rotate(relativeQ, xyz(sb.a)) + relativeP;
    P cache = {c.material.w, c.normal.w};
    const V end = rotate(relativeQ, xyz(sb.b)) + relativeP;
    Manifold m;
    if (sa.info.y == 2) {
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
        c.t1 = pack(t1);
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
    const V centerA = rotate(a.q, xyz(a.center)), centerB = rotate(b.q, xyz(b.center));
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
        p.ra = pack(ra, mp.separation - dot(rb - ra, n));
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
    c.t1 = pack(t1);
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
__device__ void solveContact(Body *bodies, Contact &c, bool useBias) {
    if (!c.ids.w)
        return;
    auto &a = bodies[c.ids.x];
    auto &b = bodies[c.ids.y];
    const auto ia = inertia(a), ib = inertia(b);
    V va = xyz(a.v), vb = xyz(b.v), wa = xyz(a.w), wb = xyz(b.w);
    const V n = xyz(c.normal);
    float total = 0, lever = 0;
    const V ss = a.mass.x == 0 || b.mass.x == 0 ? soft(60, 5) : soft(30, 10);
    for (unsigned k = 0; k < c.ids.w; ++k) {
        auto &cp = c.points[k];
        const V ra = xyz(cp.ra), rb = xyz(cp.rb);
        const float s =
            dot(xyz(b.dp) - xyz(a.dp) + rotate(b.dq, rb) - rotate(a.dq, ra), n) + cp.ra.w;
        float bias = 0, ms = 1, isc = 0;
        if (s > 0)
            bias = s / h;
        else if (useBias) {
            bias = fmaxf(ss.y * ss.x * s, -3);
            ms = ss.y;
            isc = ss.z;
        }
        const float speed = dot(vb + cross(wb, rb) - va - cross(wa, ra), n);
        const float old = cp.impulse.x,
                    impulse = fmaxf(old - cp.rb.w * (ms * speed + bias) - isc * old, 0);
        cp.impulse.x = impulse;
        if (!useBias)
            cp.impulse.y += impulse;
        total += impulse;
        lever += cp.impulse.w * impulse;
        const V p = (impulse - old) * n;
        va -= a.mass.x * p;
        vb += b.mass.x * p;
        wa -= ia * cross(ra, p);
        wb += ib * cross(rb, p);
    }
    if (!useBias) {
        const float friction = c.material.x, rolling = c.material.y;
        if (rolling > 0) {
            const V old = xyz(c.rolling);
            V impulse = old - inverse(ia + ib) * (wb - wa);
            const float cap = rolling * total;
            if (dot(impulse, impulse) > cap * cap + FLT_EPSILON)
                impulse = (cap / (length(impulse) + FLT_EPSILON)) * impulse;
            c.rolling = pack(impulse);
            const V delta = impulse - old;
            wa -= ia * delta;
            wb += ib * delta;
        }
        const float twistMax = friction * lever, oldTwist = c.friction.w;
        c.friction.w = clamp(oldTwist - c.friction.z * dot(n, wb - wa), -twistMax, twistMax);
        const V twist = (c.friction.w - oldTwist) * n;
        wa -= ia * twist;
        wb += ib * twist;
        const V ca = xyz(c.ca), cb = xyz(c.cb), t1 = xyz(c.t1), t2 = xyz(c.t2);
        const V vr = vb + cross(wb, cb) - va - cross(wa, ca);
        const P speed = {dot(vr, t1), dot(vr, t2)}, old = xy(c.friction);
        P impulse = old - solve2(c.tm.x, c.tm.y, c.tm.z, speed);
        const float cap = friction * total, norm2 = dot(impulse, impulse);
        if (norm2 > cap * cap)
            impulse = (cap / (sqrtf(norm2) + FLT_EPSILON)) * impulse;
        c.friction.x = impulse.x;
        c.friction.y = impulse.y;
        const P delta = impulse - old;
        const V p = delta.x * t1 + delta.y * t2;
        va -= a.mass.x * p;
        vb += b.mass.x * p;
        wa -= ia * cross(ca, p);
        wb += ib * cross(cb, p);
    }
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
__global__ void storeContacts(Scene s) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.worlds * s.nc)
        return;
    auto &c = s.contacts[i];
    // An empty manifold has no constraint to store, even when its broad-phase pair lives on.
    if (!c.ids.w)
        return;
    c.storedF = pack(c.friction.x * xyz(c.t1) + c.friction.y * xyz(c.t2), c.friction.w);
    c.storedR = c.rolling;
    for (unsigned k = 0; k < c.ids.w; ++k)
        c.points[k].stored.x = c.points[k].impulse.x;
}

enum Mode { Warm, Solve, Relax, Restitution };
template <Mode mode, unsigned kinds = 0> __global__ void colored(Scene s) {
    const unsigned world = blockIdx.x, lane = threadIdx.x;
    for (unsigned i = 0; i < s.colorCount; ++i) {
        const unsigned color = s.colors[i];
        const unsigned start = s.offsets[color], end = s.offsets[color + 1];
        if constexpr (mode != Restitution)
            for (unsigned j = start + lane; j < end; j += 64) {
                auto &joint = s.joints[world * s.nj + s.order[j]];
                if constexpr (mode == Warm)
                    warm<kinds>(s.bodies, joint);
                else
                    solve<kinds>(s.bodies, joint, mode == Solve);
            }
        // Preserve joint-before-contact dispatch order, then fence the next color.
        __syncthreads();
        const auto list = s.nc ? index(s, world, color) : nullptr;
        for (unsigned j = lane; list && j < list[0]; j += 64) {
            auto &c = s.contacts[list[j + 1]];
            if constexpr (mode == Restitution)
                restituteContact(s.bodies, c);
            else if constexpr (mode == Warm)
                warmContact(s.bodies, c);
            else
                solveContact(s.bodies, c, mode == Solve);
        }
        __syncthreads();
    }
}
