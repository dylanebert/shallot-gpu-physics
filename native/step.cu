// Derived from Box3D joint.c, prismatic_joint.c, revolute_joint.c, spherical_joint.c and solver.c.
// Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
#include <cuda_runtime.h>
#include <node_api.h>
#include <cfloat>
#include <cmath>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using V = float3;
using Q = float4;
__device__ V xyz(Q a) {
    return {a.x, a.y, a.z};
}
__device__ Q pack(V a, float w = 0) {
    return {a.x, a.y, a.z, w};
}
__device__ V operator+(V a, V b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ V operator*(float s, V a) {
    return {s * a.x, s * a.y, s * a.z};
}
__device__ float dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ Q conjugate(Q a) {
    return {-a.x, -a.y, -a.z, a.w};
}
__device__ Q quat(Q a, Q b) {
    return pack(cross(xyz(a), xyz(b)) + a.w * xyz(b) + b.w * xyz(a),
                a.w * b.w - dot(xyz(a), xyz(b)));
}
__device__ V rotate(Q q, V a) {
    return a + 2.0f * cross(xyz(q), cross(xyz(q), a) + q.w * a);
}
struct Matrix {
    V x, y, z;
};
__device__ V mul(Matrix a, V b) {
    return b.x * a.x + b.y * a.y + b.z * a.z;
}
__device__ Matrix mul(Matrix a, Matrix b) {
    return {mul(a, b.x), mul(a, b.y), mul(a, b.z)};
}
// Box3D math_functions.h: b3MulMV/b3MulMM and b3MakeMatrixFromQuat.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
// The inverse inertia and angular impulse reach the solver with each f32 product
// and sum rounded as in Box3D's non-contracting build.
__device__ float inertiaDot(V a, V b) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)), __fmul_rn(a.z, b.z));
}
// Box3D math_functions.h: b3MulQuat rounds each product before adding it.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
__device__ Q revoluteFrame(Q a, Q b) {
    const auto lane = [&](float l, float r, float x, float y, float av, float bv) {
        const float c = __fsub_rn(__fmul_rn(l, r), __fmul_rn(x, y));
        return __fadd_rn(__fadd_rn(c, __fmul_rn(a.w, bv)), __fmul_rn(b.w, av));
    };
    return {lane(a.y, b.z, a.z, b.y, a.x, b.x), lane(a.z, b.x, a.x, b.z, a.y, b.y),
            lane(a.x, b.y, a.y, b.x, a.z, b.z),
            __fsub_rn(__fmul_rn(a.w, b.w), inertiaDot(xyz(a), xyz(b)))};
}
// The joint anchors and axes use b3RotateVector's cross/scale/add sequence.
__device__ V revoluteRotate(Q q, V v) {
    const auto crossRounded = [](V a, V b) -> V {
        return {__fsub_rn(__fmul_rn(a.y, b.z), __fmul_rn(a.z, b.y)),
                __fsub_rn(__fmul_rn(a.z, b.x), __fmul_rn(a.x, b.z)),
                __fsub_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x))};
    };
    const V a = xyz(q), c = crossRounded(a, v);
    const V t = {__fadd_rn(c.x, __fmul_rn(q.w, v.x)), __fadd_rn(c.y, __fmul_rn(q.w, v.y)),
                 __fadd_rn(c.z, __fmul_rn(q.w, v.z))};
    const V r = crossRounded(a, t);
    return {__fadd_rn(v.x, 2 * r.x), __fadd_rn(v.y, 2 * r.y), __fadd_rn(v.z, 2 * r.z)};
}
__device__ V inertiaMul(Matrix a, V b) {
    return {inertiaDot({a.x.x, a.y.x, a.z.x}, b), inertiaDot({a.x.y, a.y.y, a.z.y}, b),
            inertiaDot({a.x.z, a.y.z, a.z.z}, b)};
}
__device__ Matrix inertiaMul(Matrix a, Matrix b) {
    return {inertiaMul(a, b.x), inertiaMul(a, b.y), inertiaMul(a, b.z)};
}
__device__ Matrix inertiaRotation(Q q) {
    const float xx = __fmul_rn(q.x, q.x), yy = __fmul_rn(q.y, q.y), zz = __fmul_rn(q.z, q.z);
    const float xy = __fmul_rn(q.x, q.y), xz = __fmul_rn(q.x, q.z), yz = __fmul_rn(q.y, q.z);
    const float xw = __fmul_rn(q.x, q.w), yw = __fmul_rn(q.y, q.w), zw = __fmul_rn(q.z, q.w);
    return {{__fsub_rn(1, 2 * __fadd_rn(yy, zz)), 2 * __fadd_rn(xy, zw), 2 * __fsub_rn(xz, yw)},
            {2 * __fsub_rn(xy, zw), __fsub_rn(1, 2 * __fadd_rn(xx, zz)), 2 * __fadd_rn(yz, xw)},
            {2 * __fadd_rn(xz, yw), 2 * __fsub_rn(yz, xw), __fsub_rn(1, 2 * __fadd_rn(xx, yy))}};
}
__device__ Matrix transpose(Matrix m) {
    return {{m.x.x, m.y.x, m.z.x}, {m.x.y, m.y.y, m.z.y}, {m.x.z, m.y.z, m.z.z}};
}
__device__ Matrix operator-(Matrix a, Matrix b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
__device__ Matrix operator+(Matrix a, Matrix b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ Matrix operator*(float s, Matrix a) {
    return {s * a.x, s * a.y, s * a.z};
}
__device__ Matrix inverse(Matrix a) {
    const V x = cross(a.y, a.z), y = cross(a.z, a.x), z = cross(a.x, a.y);
    const float d = dot(a.x, x);
    return fabsf(d) > 1000.0f * FLT_MIN ? transpose((1.0f / d) * Matrix{x, y, z}) : Matrix{};
}
__device__ Matrix skew(V a) {
    return {{0, a.z, -a.y}, {-a.z, 0, a.x}, {a.y, -a.x, 0}};
}
struct Body {
    // local{X,Y,Z}.xyz is the inverse tensor. Their padding holds the diagonal
    // of the authored local tensor, and the tail holds its xy, xz, yz entries.
    Q p, q, v, w, dp, dq, mass, ix, iy, iz, localX, localY, localZ, center, torque, origin,
        inertiaOffDiagonal;
};
struct Joint {
    uint4 ids;
    Q anchorA, anchorB, localQA, localQB, qa, qb, ra, rb, dc, linear, angular, axisX, axisY,
        options, limits, spring, motor, bounds, axisZ, swingAxis, twistAxis, goal;
};
static_assert(sizeof(Body) == 68 * sizeof(float));
static_assert(sizeof(Joint) == 92 * sizeof(float));
constexpr float defaultH = 1.0f / 240.0f, defaultJointHertz = 60, defaultContactHertz = 30;
constexpr float defaultContactSpeed = 3;
constexpr float frameDt = 1.0f / 60.0f, defaultInvH = 4 * (1.0f / frameDt);
constexpr float maxRotation = 0.25f * 3.14159265359f, defaultMaxAngularSpeed = maxRotation * 60.0f;
struct StepTiming { float h, invH, jointHertz, contactHertz, contactSpeed; };
__device__ Matrix inertia(const Body &b) {
    return {xyz(b.ix), xyz(b.iy), xyz(b.iz)};
}
__device__ V unit(V a) {
    const float square = dot(a, a);
    return square > 1000.0f * FLT_MIN ? (1.0f / sqrtf(square)) * a : V{};
}
__device__ float reciprocal(float x) {
    return x > 0 ? 1.0f / x : 0;
}
struct Drive {
    Q frameA, frameB;
    Q limits; // midpoint, lower, upper, force cap
    float kp;
};
__device__ float clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}
__global__ void applyTargets(Body *bodies, const Joint *joints, const Drive *drive,
                             const float *targets, unsigned worlds, unsigned nb, unsigned nj) {
    auto world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= worlds)
        return;
    for (unsigned i = 1; i < nb; ++i)
        bodies[world * nb + i].torque = {};
    for (unsigned i = 0; i < nj; ++i) {
        const auto k = world * nj + i;
        const auto ids = joints[k].ids;
        auto &a = bodies[ids.x];
        auto &b = bodies[ids.y];
        const auto d = drive[i];
        const Q qa = quat(a.q, d.frameA), qb = quat(b.q, d.frameB);
        const Q rel = quat(conjugate(qa), qb);
        const float angle = 2.0f * atan2f(rel.w >= 0 ? rel.z : -rel.z, fabsf(rel.w)) + d.limits.x;
        const float goal = clamp(targets[k], d.limits.y, d.limits.z);
        const V torque =
            clamp(d.kp * (goal - angle), -d.limits.w, d.limits.w) * rotate(qa, {0, 0, 1});
        a.torque = pack(xyz(a.torque) - torque);
        b.torque = pack(xyz(b.torque) + torque);
    }
}
__global__ void prepareBodies(Body *bodies, unsigned count) {
    auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto &b = bodies[i];
    const Matrix r = inertiaRotation(b.q);
    const Matrix local = {xyz(b.localX), xyz(b.localY), xyz(b.localZ)};
    // Integration, joint preparation and contact preparation all consume this tensor.
    const Matrix m = inertiaMul(inertiaMul(r, local), transpose(r));
    b.ix = pack(m.x);
    b.iy = pack(m.y);
    b.iz = pack(m.z);
    b.dp = {};
    b.dq = {0, 0, 0, 1};
}
// A batch's joint types, one bit per type, fixed when it is created: a type it does
// not hold compiles out, and a batch of one type takes its branch without a test.
template <unsigned kinds> __device__ bool is(const Joint &j, unsigned type) {
    return (kinds >> type & 1) && (kinds == 1u << type || j.ids.z == type);
}
template <unsigned kinds>
__global__ void prepareJoints(const Body *bodies, Joint *joints, unsigned count) {
    auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto &j = joints[i];
    if (is<kinds>(j, 3))
        return;
    const auto &a = bodies[j.ids.x];
    const auto &b = bodies[j.ids.y];
    const bool revolute = is<kinds>(j, 1);
    if (revolute) {
        j.qa = revoluteFrame(a.q, j.localQA);
        j.qb = revoluteFrame(b.q, j.localQB);
        j.ra = pack(revoluteRotate(a.q, xyz(j.anchorA) - xyz(a.center)));
        j.rb = pack(revoluteRotate(b.q, xyz(j.anchorB) - xyz(b.center)));
    } else {
        j.qa = quat(a.q, j.localQA);
        j.qb = quat(b.q, j.localQB);
        j.ra = pack(rotate(a.q, xyz(j.anchorA) - xyz(a.center)));
        j.rb = pack(rotate(b.q, xyz(j.anchorB) - xyz(b.center)));
    }
    j.dc = pack(xyz(b.p) - xyz(a.p));
    const V z = {0, 0, 1};
    Matrix sum = {xyz(a.ix) + xyz(b.ix), xyz(a.iy) + xyz(b.iy), xyz(a.iz) + xyz(b.iz)};
    if (revolute) {
        const Q rel = revoluteFrame(conjugate(j.qa), j.qb);
        j.axisX = pack(0.5f * revoluteRotate(j.qa, {rel.w, rel.z, -rel.y}));
        j.axisY = pack(0.5f * revoluteRotate(j.qa, {-rel.z, rel.w, rel.x}));
        const V az = revoluteRotate(j.qa, z);
        j.axisZ = pack(az, reciprocal(inertiaDot(az, inertiaMul(sum, az))));
        return;
    }
    const Q rel = quat(conjugate(j.qa), j.qb);
    const V x = {1, 0, 0}, y = {0, 1, 0};
    j.axisX = pack(0.5f * rotate(j.qa, rel.w * x + cross(xyz(rel), x)));
    j.axisY = pack(0.5f * rotate(j.qa, rel.w * y + cross(xyz(rel), y)));
    V az = rotate(j.qa, z), bz = rotate(j.qb, z);
    V swing = unit(cross(az, bz));
    V jac = az + sqrtf((rel.x * rel.x + rel.y * rel.y) / (rel.z * rel.z + rel.w * rel.w)) *
                     cross(swing, az);
    j.axisZ = pack(az, reciprocal(dot(az, mul(sum, az))));
    j.swingAxis = pack(swing, reciprocal(dot(swing, mul(sum, swing))));
    j.twistAxis = pack(jac, reciprocal(dot(jac, mul(sum, jac))));
}
// Only a batch with a force body reads forces.
template <bool forced, bool fixed>
__global__ void velocities(Body *bodies, unsigned count, V gravity, const float *forces,
                           unsigned nb, unsigned forceBody, float stepH) {
    const float h = fixed ? defaultH : stepH;
    auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto &b = bodies[i];
    if (b.mass.x == 0)
        return;
    b.v = pack(xyz(b.v) + h * gravity, b.v.w);
    if (forced && i % nb == forceBody)
        b.v.x += h * b.mass.x * forces[i / nb];
    const V dw = inertiaMul(inertia(b), xyz(b.torque));
    b.w = pack({__fadd_rn(b.w.x, __fmul_rn(h, dw.x)), __fadd_rn(b.w.y, __fmul_rn(h, dw.y)),
                __fadd_rn(b.w.z, __fmul_rn(h, dw.z))}, b.w.w);
    const Q q = quat(b.dq, b.q);
    // b3IntegrateVelocitiesTask reads the original local inertia, not a second inverse.
    const float xx = b.localX.w, yy = b.localY.w, zz = b.localZ.w;
    const V off = xyz(b.inertiaOffDiagonal);
    const Matrix il = xx > 0 ? Matrix{{xx, off.x, off.y}, {off.x, yy, off.z}, {off.y, off.z, zz}}
                             : inverse({xyz(b.localX), xyz(b.localY), xyz(b.localZ)});
    const float mean = (il.x.x + il.y.y + il.z.z) / 3.0f;
    const V d = {il.x.x - mean, il.y.y - mean, il.z.z - mean};
    const float deviation =
        dot(d, d) + 2.0f * (il.y.x * il.y.x + il.z.x * il.z.x + il.z.y * il.z.y);
    if (2.0f * deviation <= 3.0f * 0.2f * 0.2f * mean * mean)
        return;
    const V omega = rotate(conjugate(q), xyz(b.w)), iw = mul(il, omega);
    const V residual = h * cross(omega, iw);
    const Matrix jacobian = il + h * (mul(skew(omega), il) - skew(iw));
    b.w = pack(rotate(q, omega - mul(inverse(jacobian), residual)));
}
#include "revolute.cuh"
#include "box-sphere.cuh"
#include "contacts.cuh"
#include "actions.cuh"

// Variants for the joint-type sets (bit t for type t) the shipped scenes hold: Go1
// {revolute}, cartpole {prismatic, revolute}, the humanoid {revolute, spherical} and the
// ragdoll {revolute, spherical, filter}. Every other set takes the all-types variant, last.
using Sets = std::integer_sequence<unsigned, 0b0010, 0b0011, 0b0110, 0b1110, 0b1111>;
constexpr unsigned setCount = Sets::size();
template <unsigned... sets> unsigned variantOf(unsigned kinds, std::integer_sequence<unsigned, sets...>) {
    const unsigned list[] = {sets...};
    for (unsigned i = 0; i + 1 < setCount; ++i)
        if (list[i] == kinds)
            return i;
    return setCount - 1;
}
template <Mode mode, bool fixed, bool captureLimitMargins, unsigned... sets>
constexpr auto coloredVariants(std::integer_sequence<unsigned, sets...>) {
    if constexpr (fixed)
        return std::array<void (*)(Scene), setCount>{colored<mode, sets, captureLimitMargins>...};
    else
        return std::array<void (*)(Scene, StepTiming), setCount>{timed::colored<mode, sets, captureLimitMargins>...};
}
template <Mode mode, bool fixed = true, bool captureLimitMargins = false>
constexpr auto coloredKinds = coloredVariants<mode, fixed, captureLimitMargins>(Sets{});
template <unsigned... sets>
constexpr std::array<void (*)(const Body *, Joint *, unsigned), setCount>
prepareVariants(std::integer_sequence<unsigned, sets...>) {
    return {prepareJoints<sets>...};
}
constexpr auto prepareKinds = prepareVariants(Sets{});

struct WordRows {
    unsigned *data[4];
    unsigned words[4];
};
__device__ unsigned idOffset(unsigned row, unsigned k, unsigned world, unsigned nb) {
    return ((row == 1 && k % 92 < 2) || (row == 2 && k % contactFloats < 2)) ? world * nb : 0;
}
__global__ void compare(WordRows rows, unsigned nb, unsigned *result) {
    const unsigned world = blockIdx.x + 1;
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned k = threadIdx.x; k < rows.words[i]; k += 64) {
            if (rows.data[i][world * rows.words[i] + k] !=
                rows.data[i][k] + idOffset(i, k, world, nb)) {
                atomicOr(result, 1u << i);
                break;
            }
        }
}
struct PlanarReset {
    unsigned base, link;
    float pivotHeight, halfLength;
};
__global__ void resetWorlds(WordRows rows, WordRows initial, unsigned nb, unsigned worlds,
                            const unsigned *mask, const Q *states, PlanarReset planar) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= worlds || !mask[world])
        return;
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned k = 0; k < rows.words[i]; ++k)
            rows.data[i][world * rows.words[i] + k] =
                initial.data[i][k] + idOffset(i, k, world, nb);
    if (!states)
        return;
    auto bodies = reinterpret_cast<Body *>(rows.data[0]) + world * nb;
    if (planar.halfLength > 0) {
        const Q s = states[world];
        auto &base = bodies[planar.base];
        auto &link = bodies[planar.link];
        const float x = -planar.halfLength * sinf(s.y), y = planar.halfLength * cosf(s.y);
        base.origin.x = base.p.x = s.x;
        base.v.x = s.z;
        link.origin.x = link.p.x = s.x + x;
        link.origin.y = link.p.y = planar.pivotHeight + y;
        link.q.z = sinf(0.5f * s.y);
        link.q.w = cosf(0.5f * s.y);
        link.v.x = s.z - y * s.w;
        link.v.y = x * s.w;
        link.w.z = s.w;
        return;
    }
    for (unsigned i = 1; i < nb; ++i) {
        const auto state = states + 4 * (world * (nb - 1) + i - 1);
        auto &b = bodies[i];
        const V p = xyz(state[0]), c = xyz(b.center);
        const Q q = state[1];
        b.p = pack(p + c + 2.0f * cross(xyz(q), cross(xyz(q), c) + q.w * c));
        b.origin = pack(p);
        b.q = q;
        b.v = pack(xyz(state[2]));
        b.w = pack(xyz(state[3]));
    }
}

void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
void check(napi_status status) {
    if (status != napi_ok)
        throw std::runtime_error("Invalid CUDA step addon argument");
}
struct Buffer {
    void *data = nullptr;
    size_t bytes = 0;
    ~Buffer() {
        if (data)
            cudaFree(data);
    }
    void allocate(size_t size) {
        bytes = size;
        if (bytes)
            check(cudaMalloc(&data, bytes));
    }
    template <class T> T *as() const { return static_cast<T *>(data); }
};
struct Step {
    unsigned subStepCount, stepsPerFrame;
    float maxAngularSpeed;
    StepTiming timing;
    Buffer rows[4], backup[4], initial[4], drives, targets;
    Buffer shapes, hulls, colors, order, offsets, contactIndex, overflowIndex, mask, states, mismatch;
    Buffer forces, motors, motorGroups, actions;
    unsigned worlds, nb, nj, forceBody = 0, kinds = 0, variant = 0;
    PlanarReset planar{};
    V gravity;
    Scene scene;
    WordRows words(const Buffer (&buffers)[4]) const {
        WordRows result{};
        for (unsigned i = 0; i < 4; ++i) {
            result.data[i] = buffers[i].as<unsigned>();
            result.words[i] = rows[i].bytes / (worlds * sizeof(unsigned));
        }
        return result;
    }
};
struct View {
    void *data;
    size_t bytes;
};
View view(napi_env env, napi_value value, napi_typedarray_type expected) {
    View result;
    napi_typedarray_type type;
    check(
        napi_get_typedarray_info(env, value, &type, &result.bytes, &result.data, nullptr, nullptr));
    if (type != expected)
        throw std::runtime_error("Unexpected CUDA row type");
    result.bytes *= 4;
    return result;
}
void upload(Buffer &buffer, View host) {
    buffer.allocate(host.bytes);
    if (host.bytes)
        check(cudaMemcpy(buffer.data, host.data, host.bytes, cudaMemcpyHostToDevice));
}
unsigned integer(napi_env env, napi_value arg) {
    unsigned result;
    check(napi_get_value_uint32(env, arg, &result));
    return result;
}
void apply(Step &s) {
    if (!s.drives.bytes)
        return;
    applyTargets<<<(s.worlds + 63) / 64, 64>>>(s.rows[0].as<Body>(), s.rows[1].as<Joint>(),
                                               s.drives.as<Drive>(), s.targets.as<float>(),
                                               s.worlds, s.nb, s.nj);
    check(cudaGetLastError());
}
unsigned blocks(unsigned count) {
    return (count + 63) / 64;
}
struct StepEvents {
    std::vector<std::array<cudaEvent_t, 2>> events;
    unsigned count = 0;
    explicit StepEvents(unsigned launches) : events(launches) {}
    ~StepEvents() {
        for (auto &pair : events)
            for (auto event : pair)
                if (event)
                    cudaEventDestroy(event);
    }
    void create() {
        for (auto &pair : events)
            for (auto &event : pair)
                check(cudaEventCreate(&event));
    }
    void begin() {
        if (count == events.size())
            throw std::runtime_error("CUDA profile launch count exceeded");
        check(cudaEventRecord(events[count][0]));
    }
    void end() { check(cudaEventRecord(events[count++][1])); }
    void read(float *out) {
        if (count != events.size())
            throw std::runtime_error("Unexpected CUDA profile launch count");
        check(cudaDeviceSynchronize());
        for (unsigned i = 0; i < count; ++i) {
            float ms;
            check(cudaEventElapsedTime(&ms, events[i][0], events[i][1]));
            out[i] = ms * 1000;
        }
    }
};
#define LAUNCH(kernel, grid, ...)                                                                  \
    do {                                                                                           \
        kernel<<<grid, 64>>>(__VA_ARGS__);                                                         \
        check(cudaGetLastError());                                                                 \
    } while (false)
#define PROFILE_LAUNCH(...)                                                                       \
    do {                                                                                           \
        if (profile) profile->begin();                                                             \
        LAUNCH(__VA_ARGS__);                                                                       \
        if (profile) profile->end();                                                               \
    } while (false)
void applyMotorActions(Step &s) {
    LAUNCH(applyActions, blocks(s.worlds), s.scene.bodies, s.nb, s.worlds,
           s.actions.as<float>(), s.motors.as<Motor>(), s.motors.bytes / sizeof(Motor),
           s.motorGroups.as<MotorGroup>(), s.motorGroups.bytes / sizeof(MotorGroup));
}
template <bool fixed>
void advanceStep(Step &s, unsigned substep, unsigned stage, StepEvents *profile) {
    if (profile) profile->begin();
    apply(s);
    if (s.actions.bytes)
        applyMotorActions(s);
    if (profile) profile->end();
    const unsigned nb = s.worlds * s.nb, nj = s.worlds * s.nj;
    const auto scene = s.scene;
    const unsigned coloredBlocks = (s.worlds + 1) / 2;
    PROFILE_LAUNCH(prepareBodies, blocks(nb), scene.bodies, nb);
    if (nj)
        PROFILE_LAUNCH(prepareKinds[s.variant], blocks(nj), scene.bodies, scene.joints, nj);
    if (scene.nc) {
        PROFILE_LAUNCH(updatePairs, blocks(s.worlds), scene);
        PROFILE_LAUNCH(prepareContacts, blocks(s.worlds * scene.nc), scene);
        PROFILE_LAUNCH(updateGraph, blocks(s.worlds), scene);
    }
    for (unsigned i = 0; i < s.subStepCount; ++i) {
        PROFILE_LAUNCH((s.forces.bytes ? velocities<true, fixed> : velocities<false, fixed>), blocks(nb),
                       scene.bodies, nb, s.gravity, s.forces.as<float>(), s.nb, s.forceBody, s.timing.h);
        if (i == substep && stage == 0)
            return;
        if (scene.nc)
            PROFILE_LAUNCH(solveOverflow<Warm>, blocks(s.worlds), scene);
        PROFILE_LAUNCH(coloredKinds<Warm>[s.variant], coloredBlocks, scene);
        if (i == substep && stage == 1)
            return;
        if (scene.nc) {
            if constexpr (fixed)
                PROFILE_LAUNCH(solveOverflow<Solve>, blocks(s.worlds), scene);
            else
                PROFILE_LAUNCH(timed::solveOverflow<Solve>, blocks(s.worlds), scene, s.timing);
        }
        if (i == substep && stage == 2) {
            // Keep ordinary solve kernels separate from snapshot instrumentation.
            if constexpr (fixed)
                PROFILE_LAUNCH((coloredKinds<Solve, true, true>[s.variant]), coloredBlocks, scene);
            else
                PROFILE_LAUNCH((coloredKinds<Solve, false, true>[s.variant]), coloredBlocks, scene, s.timing);
            return;
        }
        if constexpr (fixed)
            PROFILE_LAUNCH(coloredKinds<Solve>[s.variant], coloredBlocks, scene);
        else
            PROFILE_LAUNCH((coloredKinds<Solve, false>[s.variant]), coloredBlocks, scene, s.timing);
        PROFILE_LAUNCH(positions<fixed>, blocks(nb), scene.bodies, nb, s.timing.h, s.maxAngularSpeed);
        if (i == substep && stage == 3)
            return;
        if (scene.nc) {
            if constexpr (fixed)
                PROFILE_LAUNCH(solveOverflow<Relax>, blocks(s.worlds), scene);
            else
                PROFILE_LAUNCH(timed::solveOverflow<Relax>, blocks(s.worlds), scene, s.timing);
        }
        if (i == substep && stage == 4) {
            // As with solve, keep recording out of the ordinary rollout kernel.
            if constexpr (fixed)
                PROFILE_LAUNCH((coloredKinds<Relax, true, true>[s.variant]), coloredBlocks, scene);
            else
                PROFILE_LAUNCH((coloredKinds<Relax, false, true>[s.variant]), coloredBlocks, scene, s.timing);
            return;
        }
        if constexpr (fixed)
            PROFILE_LAUNCH(coloredKinds<Relax>[s.variant], coloredBlocks, scene);
        else
            PROFILE_LAUNCH((coloredKinds<Relax, false>[s.variant]), coloredBlocks, scene, s.timing);
    }
    if (scene.nc) {
        PROFILE_LAUNCH(storeOverflowContacts, blocks(s.worlds), scene);
        PROFILE_LAUNCH(storeContacts, blocks(s.worlds * scene.nc), scene);
    }
    PROFILE_LAUNCH(finalize, blocks(nb), scene.bodies, nb);
    if (scene.ns)
        PROFILE_LAUNCH(finalizeShapes, blocks(s.worlds * scene.ns), scene);
}
void advance(Step &s, unsigned substep, unsigned stage, StepEvents *profile = nullptr) {
    // Keep the default step's constant-folded arithmetic for existing batches.
    if (s.timing.h == defaultH && s.timing.jointHertz == defaultJointHertz &&
        s.timing.contactHertz == defaultContactHertz && s.timing.contactSpeed == defaultContactSpeed)
        advanceStep<true>(s, substep, stage, profile);
    else
        advanceStep<false>(s, substep, stage, profile);
}
template <napi_value (*Fn)(napi_env, napi_callback_info)>
napi_value guarded(napi_env env, napi_callback_info info) {
    try {
        return Fn(env, info);
    } catch (const std::exception &error) {
        napi_throw_error(env, nullptr, error.what());
        return nullptr;
    }
}
napi_value availableMemory(napi_env env, napi_callback_info) {
    size_t freeBytes, totalBytes;
    check(cudaMemGetInfo(&freeBytes, &totalBytes));
    napi_value result;
    check(napi_create_double(env, double(freeBytes), &result));
    return result;
}

napi_value create(napi_env env, napi_callback_info info) {
    size_t argc = 23;
    napi_value args[23];
    check(napi_get_cb_info(env, info, &argc, args, nullptr, nullptr));
    if (argc != 23)
        throw std::runtime_error(
            "Expected dimensions, gravity, rows, drive, shapes and color schedule");
    auto s = std::make_unique<Step>();
    s->subStepCount = integer(env, args[19]);
    double jointHertz, contactSpeed;
    check(napi_get_value_double(env, args[20], &jointHertz));
    check(napi_get_value_double(env, args[21], &contactSpeed));
    s->stepsPerFrame = integer(env, args[22]);
    if (!s->subStepCount || !s->stepsPerFrame || !(jointHertz >= 0 && std::isfinite(jointHertz)) ||
        !(contactSpeed >= 0 && std::isfinite(float(contactSpeed))))
        throw std::runtime_error("Invalid scene step parameters");
    s->worlds = integer(env, args[0]);
    s->nb = integer(env, args[1]);
    s->nj = integer(env, args[2]);
    const auto gravity = view(env, args[3], napi_float32_array);
    if (!s->worlds || s->worlds > 65535 || s->nb < 2 || s->nb > 32 || gravity.bytes != 12)
        throw std::runtime_error("Invalid scene dimensions");
    s->forceBody = integer(env, args[13]);
    if (s->forceBody < s->nb) {
        s->forces.allocate(s->worlds * sizeof(float));
        check(cudaMemset(s->forces.data, 0, s->forces.bytes));
    } else if (s->forceBody != none) {
        throw std::runtime_error("Invalid force body");
    }
    const auto planar = view(env, args[14], napi_float32_array);
    if (planar.bytes) {
        const auto p = static_cast<const float *>(planar.data);
        if (planar.bytes != 16 || !(p[0] >= 0 && p[0] < s->nb && p[1] >= 0 &&
                                    p[1] < s->nb && p[3] > 0))
            throw std::runtime_error("Invalid planar reset geometry");
        s->planar = {unsigned(p[0]), unsigned(p[1]), p[2], p[3]};
    }
    const auto g = static_cast<const float *>(gravity.data);
    s->gravity = {g[0], g[1], g[2]};
    for (unsigned i = 0; i < 4; ++i) {
        const auto host = view(env, args[4 + i], napi_uint32_array);
        if ((i == 0 && host.bytes != sizeof(Body) * s->worlds * s->nb) ||
            (i == 1 && host.bytes != sizeof(Joint) * s->worlds * s->nj) ||
            host.bytes % (s->worlds * 4))
            throw std::runtime_error("Invalid row size");
        if (i == 1) {
            const auto data = static_cast<const unsigned *>(host.data);
            for (size_t k = 0; k < host.bytes / 4; k += 92) {
                if (data[k + 2] > 3)
                    throw std::runtime_error("Unsupported CUDA joint type");
                s->kinds |= 1u << data[k + 2];
            }
            s->variant = variantOf(s->kinds, Sets{});
        }
        upload(s->rows[i], host);
        s->backup[i].allocate(host.bytes);
        upload(s->initial[i], {host.data, host.bytes / s->worlds});
    }
    const auto drive = view(env, args[8], napi_float32_array);
    if (drive.bytes) {
        if (drive.bytes != 13 * 4 * s->nj)
            throw std::runtime_error("Invalid drive size");
        // Drive has float4 alignment; transfer packed TS rows through aligned host rows.
        auto padded = std::make_unique<Drive[]>(s->nj);
        auto d = static_cast<const float *>(drive.data);
        for (unsigned j = 0; j < s->nj; ++j, d += 13)
            padded[j] = {{d[0], d[1], d[2], d[3]}, {d[4], d[5], d[6], d[7]},
                         {d[8], d[9], d[10], d[11]}, d[12]};
        upload(s->drives, {padded.get(), sizeof(Drive) * s->nj});
        s->targets.allocate(sizeof(float) * s->worlds * s->nj);
    }
    const auto shapes = view(env, args[9], napi_float32_array);
    const auto colors = view(env, args[10], napi_uint32_array);
    const auto order = view(env, args[11], napi_uint32_array);
    const auto offsets = view(env, args[12], napi_uint32_array);
    const unsigned ns = shapes.bytes / sizeof(Shape), nc = s->initial[2].bytes / sizeof(Contact);
    const unsigned broadWords = s->initial[3].bytes / 4;
    if (bool(nc) != bool(ns) || shapes.bytes % sizeof(Shape) || s->initial[2].bytes % sizeof(Contact) ||
        broadWords != (nc ? broadHeader + 8 * ns + 2 * nc : 0) || order.bytes != 4 * s->nj ||
        offsets.bytes != 24 * 4)
        throw std::runtime_error("Invalid shape, contact, broad-phase or joint order dimensions");
    const auto hostShapes = static_cast<const float *>(shapes.data);
    auto kind = [&](unsigned i) {
        unsigned value;
        std::memcpy(&value, hostShapes + 12 * i + 1, 4);
        return value;
    };
    const auto hulls = view(env, args[18], napi_uint32_array);
    const unsigned nh = hulls.bytes / sizeof(hullSat::HullRow);
    if (hulls.bytes % sizeof(hullSat::HullRow))
        throw std::runtime_error("Invalid CUDA hull row size");
    for (unsigned i = 0; i < nh; ++i) {
        hullSat::HullRow h;
        std::memcpy(&h, static_cast<const char *>(hulls.data) + i * sizeof(h), sizeof(h));
        if (h.vertexCount < 4 || h.vertexCount > 64 || h.faceCount < 4 || h.faceCount > 64 ||
            h.edgeCount < 6 || h.edgeCount > 256 || h.edgeCount % 2)
            throw std::runtime_error("Invalid CUDA hull counts");
        for (unsigned j = 0; j < h.edgeCount; ++j) {
            const auto e = h.edges[j];
            if (e.origin >= h.vertexCount || e.face >= h.faceCount || e.next >= h.edgeCount)
                throw std::runtime_error("Invalid CUDA hull edge");
        }
        for (unsigned j = 0; j < h.faceCount; ++j) {
            unsigned start = h.faceEdges[j], edge = start, count = 0;
            do {
                if (edge >= h.edgeCount || h.edges[edge].face != j || ++count > h.edgeCount)
                    throw std::runtime_error("Invalid CUDA hull face loop");
                edge = h.edges[edge].next;
            } while (edge != start);
            if (count < 3 || count > hullSat::maxClipPoints)
                throw std::runtime_error("Invalid CUDA hull face size");
        }
        for (unsigned j = 0; j < h.vertexCount; ++j) {
            unsigned start = h.vertexEdges[j], edge = start, count = 0;
            do {
                if (edge >= h.edgeCount || h.edges[edge].origin != j || ++count > h.edgeCount)
                    throw std::runtime_error("Invalid CUDA hull vertex loop");
                edge = h.edges[edge ^ 1].next;
            } while (edge != start);
        }
    }
    for (unsigned i = 0; i < ns; ++i) {
        const unsigned type = kind(i);
        unsigned index;
        std::memcpy(&index, hostShapes + 12 * i + 2, 4);
        if (type > 3 || (type == 3 && index >= nh))
            throw std::runtime_error("Unsupported CUDA shape type or hull index");
    }
    const auto hostContacts =
        static_cast<const unsigned *>(view(env, args[6], napi_uint32_array).data);
    for (unsigned i = 0; i < nc; ++i) {
        const unsigned a = hostContacts[contactFloats * i + 4], b = hostContacts[contactFloats * i + 5];
        if (a >= ns || b >= ns)
            throw std::runtime_error("Invalid CUDA contact shape index");
        const unsigned ka = kind(a), kb = kind(b);
        if ((kb == 2 && ka != 2) || (kb == 3 && ka < 2) || (ka == 1 && kb != 1))
            throw std::runtime_error("Unsupported CUDA contact pair order");
        // Box3D iterates restitution after the substeps; no scene here has any, and the step leaves it out.
        if (hostContacts[contactFloats * i + 10])
            throw std::runtime_error("Unsupported CUDA contact restitution");
    }
    unsigned bound = 0;
    const auto bodyRows = view(env, args[4], napi_uint32_array);
    const auto hostBodies = static_cast<const unsigned *>(bodyRows.data);
    for (unsigned i = 0; i < s->nb; ++i)
        if (hostBodies[i * 68 + 24] != 0)
            ++bound;
    upload(s->shapes, shapes);
    upload(s->hulls, hulls);
    upload(s->colors, colors);
    upload(s->order, order);
    upload(s->offsets, offsets);
    if (nc) {
        s->contactIndex.allocate(size_t(s->worlds) * 23 * (bound + 1) * 4);
        s->overflowIndex.allocate(size_t(s->worlds) * nc * sizeof(unsigned));
    }
    const auto motors = view(env, args[15], napi_uint32_array);
    const auto groups = view(env, args[16], napi_uint32_array);
    if (motors.bytes % sizeof(Motor) || groups.bytes % sizeof(MotorGroup) ||
        bool(motors.bytes) != bool(groups.bytes))
        throw std::runtime_error("Invalid motor table dimensions");
    if (motors.bytes) {
        const unsigned nm = motors.bytes / sizeof(Motor);
        auto motor = static_cast<const unsigned *>(motors.data);
        for (unsigned i = 0; i < nm; ++i) {
            const unsigned frame = motor[8 * i + 4], a = motor[8 * i + 5], b = motor[8 * i + 6];
            if (frame == none ? (a >= nm || b >= nm || motor[8 * a + 4] >= s->nb ||
                                 motor[8 * b + 4] >= s->nb) : frame >= s->nb)
                throw std::runtime_error("Invalid motor frame");
        }
        auto group = static_cast<const unsigned *>(groups.data);
        for (size_t i = 0; i < groups.bytes / 4; i += 6) {
            const unsigned count = group[i + 2];
            if (group[i] >= s->nb || group[i + 1] >= s->nb || count < 1 || count > 3)
                throw std::runtime_error("Invalid motor group");
            for (unsigned k = 0; k < count; ++k)
                if (group[i + 3 + k] >= nm)
                    throw std::runtime_error("Invalid motor index");
        }
        upload(s->motors, motors);
        upload(s->motorGroups, groups);
        s->actions.allocate(size_t(s->worlds) * nm * sizeof(float));
        check(cudaMemset(s->actions.data, 0, s->actions.bytes));
    }
    s->mask.allocate(s->worlds * 4);
    check(cudaMemset(s->mask.data, 0, s->mask.bytes));
    const bool templateReset = integer(env, args[17]) != 0;
    if (!templateReset) {
        const unsigned resetVec4s = s->planar.halfLength > 0 ? 1 : (s->nb - 1) * 4;
        s->states.allocate(size_t(s->worlds) * resetVec4s * sizeof(Q));
    }
    s->mismatch.allocate(4);
    s->scene = {s->worlds,
                s->nb,
                s->nj,
                nc,
                ns,
                broadWords,
                bound,
                unsigned(colors.bytes / 4),
                s->rows[0].as<Body>(),
                s->rows[1].as<Joint>(),
                s->rows[2].as<Contact>(),
                s->shapes.as<Shape>(),
                s->rows[3].as<unsigned>(),
                s->contactIndex.as<unsigned>(),
                s->colors.as<unsigned>(),
                s->order.as<unsigned>(),
                s->offsets.as<unsigned>(),
                s->hulls.as<hullSat::HullRow>(),
                s->overflowIndex.as<unsigned>()};
    const float dt = frameDt / s->stepsPerFrame, invDt = 1.0f / dt;
    s->maxAngularSpeed = s->stepsPerFrame == 1 ? defaultMaxAngularSpeed : maxRotation * invDt;
    if (s->stepsPerFrame == 1 && s->subStepCount == 4 && float(jointHertz) >= defaultJointHertz) {
        s->timing = {defaultH, defaultInvH, defaultJointHertz, defaultContactHertz, float(contactSpeed)};
    } else {
        // Box3D rounds the frame interval before deriving h and inv_h separately.
        const float h = dt / s->subStepCount, invH = s->subStepCount * invDt;
        s->timing = {h, invH, fminf(float(jointHertz), 0.25f * invH),
                     fminf(defaultContactHertz, 0.125f * invH), float(contactSpeed)};
    }
    auto owner = std::make_unique<std::unique_ptr<Step>>(std::move(s));
    napi_value handle;
    check(napi_create_external(
        env, owner.get(),
        [](napi_env, void *ptr, void *) { delete static_cast<std::unique_ptr<Step> *>(ptr); },
        nullptr, &handle));
    owner.release();
    return handle;
}
napi_value command(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    check(napi_get_cb_info(env, info, &argc, args, nullptr, nullptr));
    if (argc < 2)
        throw std::runtime_error("Expected CUDA handle and operation");
    void *ptr;
    check(napi_get_value_external(env, args[0], &ptr));
    auto &owner = *static_cast<std::unique_ptr<Step> *>(ptr);
    if (!owner)
        throw std::runtime_error("CUDA step is disposed");
    auto &s = *owner;
    const unsigned op = integer(env, args[1]);
    switch (op) {
    case 0: {
        if (argc != 3)
            throw std::runtime_error("Expected targets");
        auto src = view(env, args[2], napi_float32_array);
        if (src.bytes != s.targets.bytes)
            throw std::runtime_error("Invalid target size");
        check(cudaMemcpy(s.targets.data, src.data, src.bytes, cudaMemcpyHostToDevice));
        break;
    }
    case 1:
        apply(s);
        break;
    case 2: {
        const unsigned steps = argc == 3 ? integer(env, args[2]) : s.stepsPerFrame;
        if (!steps || steps > s.stepsPerFrame)
            throw std::runtime_error("Invalid physics step count");
        unsigned substep = argc == 4 ? integer(env, args[2]) : none;
        const unsigned stage = argc == 4 ? integer(env, args[3]) : none;
        for (unsigned i = 0; i < steps; ++i) {
            if (substep < s.subStepCount) {
                advance(s, substep, stage);
                break;
            }
            advance(s, none, none);
            if (substep != none)
                substep -= s.subStepCount;
        }
        break;
    }
    case 3:
    case 4: {
        const bool capture = op == 3;
        for (unsigned i = 0; i < 4; ++i)
            if (s.rows[i].bytes)
                check(cudaMemcpy(capture ? s.backup[i].data : s.rows[i].data,
                                 capture ? s.rows[i].data : s.backup[i].data, s.rows[i].bytes,
                                 cudaMemcpyDeviceToDevice));
        break;
    }
    case 5: {
        if (argc != 4 && argc != 5)
            throw std::runtime_error("Expected row index, destination and optional first world");
        unsigned i = integer(env, args[2]);
        auto host = view(env, args[3], napi_uint32_array);
        const unsigned first = argc == 5 ? integer(env, args[4]) : 0;
        if (i >= 4 || first > s.worlds)
            throw std::runtime_error("Invalid readback range");
        const size_t offset = first * (s.rows[i].bytes / s.worlds);
        if (host.bytes > s.rows[i].bytes - offset)
            throw std::runtime_error("Invalid readback size");
        if (host.bytes)
            check(cudaMemcpy(host.data, s.rows[i].as<unsigned>() + offset / 4,
                             host.bytes, cudaMemcpyDeviceToHost));
        break;
    }
    case 6: {
        check(cudaDeviceSynchronize());
        if (s.scene.nc) {
            const auto flags = std::make_unique<unsigned[]>(s.worlds);
            check(cudaMemcpy2D(flags.get(), sizeof(unsigned), s.scene.broad + 2,
                               s.scene.broadStride * sizeof(unsigned), sizeof(unsigned), s.worlds,
                               cudaMemcpyDeviceToHost));
            for (unsigned world = 0; world < s.worlds; ++world)
                if (flags[world])
                    throw std::runtime_error("CUDA contact color list is full: world " + std::to_string(world) +
                                             ", color " + std::to_string(flags[world] - 1));
        }
        break;
    }
    case 7: {
        if (argc != 4)
            throw std::runtime_error("Expected mask and states");
        const auto mask = view(env, args[2], napi_uint32_array),
                   states = view(env, args[3], napi_float32_array);
        if (mask.bytes != s.mask.bytes || states.bytes != s.states.bytes)
            throw std::runtime_error("Invalid reset size");
        check(cudaMemcpy(s.mask.data, mask.data, mask.bytes, cudaMemcpyHostToDevice));
        if (states.bytes)
            check(cudaMemcpy(s.states.data, states.data, states.bytes, cudaMemcpyHostToDevice));
        LAUNCH(resetWorlds, blocks(s.worlds), s.words(s.rows), s.words(s.initial), s.nb, s.worlds,
               s.mask.as<unsigned>(), s.states.as<Q>(), s.planar);
        if (s.scene.ns && s.states.bytes)
            LAUNCH(finalizeShapes, blocks(s.worlds * s.scene.ns), s.scene, s.mask.as<unsigned>());
        break;
    }
    case 8: {
        unsigned flags = 0;
        if (s.worlds > 1) {
            check(cudaMemset(s.mismatch.data, 0, 4));
            LAUNCH(compare, s.worlds - 1, s.words(s.rows), s.nb, s.mismatch.as<unsigned>());
            check(cudaMemcpy(&flags, s.mismatch.data, 4, cudaMemcpyDeviceToHost));
        }
        napi_value result;
        check(napi_create_uint32(env, flags, &result));
        return result;
    }
    case 9:
        owner.reset();
        break;
    case 10: // Joints
    case 12: { // Bodies
        if (argc != 4)
            throw std::runtime_error("Expected row offset and data");
        auto &row = s.rows[op == 10 ? 1 : 0];
        const size_t offset = size_t(integer(env, args[2])) * 4;
        const auto source = view(env, args[3], napi_float32_array);
        if (offset > row.bytes || source.bytes > row.bytes - offset)
            throw std::runtime_error("Invalid row write size");
        // The batch's kernel variants hold only the joint types it was created with.
        const auto words = static_cast<const unsigned *>(source.data);
        for (size_t k = 0; op == 10 && k < source.bytes / 4; ++k)
            if ((offset / 4 + k) % 92 == 2 && (words[k] > 3 || !(s.kinds >> words[k] & 1)))
                throw std::runtime_error("Joint type outside the batch's types");
        check(cudaMemcpy(row.as<char>() + offset, source.data, source.bytes, cudaMemcpyHostToDevice));
        break;
    }
    case 11: {
        if (argc != 3)
            throw std::runtime_error("Expected CUDA profile destination");
        const auto out = view(env, args[2], napi_float32_array);
        const auto &scene = s.scene;
        const unsigned launches = 3 + (s.nj != 0) + (scene.ns != 0) + 5 * s.subStepCount +
                                  (scene.nc ? 5 + 3 * s.subStepCount : 0);
        if (out.bytes != launches * sizeof(float))
            throw std::runtime_error("Invalid CUDA profile destination size");
        auto *result = static_cast<float *>(out.data);
        for (unsigned i = 0; i < s.stepsPerFrame; ++i) {
            StepEvents profile(launches);
            profile.create();
            advance(s, none, none, &profile);
            std::vector<float> times(launches);
            profile.read(times.data());
            for (unsigned j = 0; j < launches; ++j)
                result[j] = i ? result[j] + times[j] : times[j];
        }
        break;
    }
    case 13: {
        napi_value result;
        check(napi_create_object(env, &result));
        const char *names[] = {"bodies", "joints", "targets", "resetMask", "resetStates", "forces", "actions"};
        const Buffer *buffers[] = {&s.rows[0], &s.rows[1], &s.targets, &s.mask, &s.states, &s.forces, &s.actions};
        for (unsigned i = 0; i < 7; ++i) {
            if (!buffers[i]->bytes)
                continue;
            napi_value address;
            check(napi_create_bigint_uint64(env, reinterpret_cast<uintptr_t>(buffers[i]->data), &address));
            check(napi_set_named_property(env, result, names[i], address));
        }
        return result;
    }
    case 14:
        LAUNCH(resetWorlds, blocks(s.worlds), s.words(s.rows), s.words(s.initial), s.nb, s.worlds,
               s.mask.as<unsigned>(), s.states.as<Q>(), s.planar);
        if (s.scene.ns && s.states.bytes)
            LAUNCH(finalizeShapes, blocks(s.worlds * s.scene.ns), s.scene, s.mask.as<unsigned>());
        break;
    case 15:
    case 16: {
        if (argc != 3)
            throw std::runtime_error("Expected input values");
        const auto &dest = op == 15 ? s.forces : s.actions;
        const auto src = view(env, args[2], napi_float32_array);
        if (!dest.bytes || src.bytes != dest.bytes)
            throw std::runtime_error("Invalid input size");
        check(cudaMemcpy(dest.data, src.data, src.bytes, cudaMemcpyHostToDevice));
        break;
    }
    case 17:
        if (!s.actions.bytes)
            throw std::runtime_error("No action table");
        applyMotorActions(s);
        break;
    case 18: {
        if (argc != 3)
            throw std::runtime_error("Expected step timing destination");
        const auto out = view(env, args[2], napi_float32_array);
        if (out.bytes != 3 * sizeof(float))
            throw std::runtime_error("Invalid step timing destination size");
        auto *values = static_cast<float *>(out.data);
        values[0] = s.timing.h;
        values[1] = s.timing.jointHertz;
        values[2] = s.timing.contactHertz;
        break;
    }
    default:
        throw std::runtime_error("Unknown CUDA operation");
    }
    napi_value result;
    check(napi_get_undefined(env, &result));
    return result;
}
} // namespace

NAPI_MODULE_INIT() {
    napi_property_descriptor methods[] = {
        {"availableMemory", nullptr, guarded<availableMemory>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"create", nullptr, guarded<create>, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"command", nullptr, guarded<command>, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(methods) / sizeof(*methods), methods);
    return exports;
}
