__device__ V operator-(V a) {
    return {-a.x, -a.y, -a.z};
}
__device__ V operator/(V a, float s) {
    return {a.x / s, a.y / s, a.z / s};
}
__device__ V &operator+=(V &a, V b) {
    return a = a + b;
}
__device__ V &operator-=(V &a, V b) {
    return a = a - b;
}
__device__ V operator*(Matrix a, V b) {
    return mul(a, b);
}
__device__ Q operator+(Q a, Q b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
__device__ Q operator-(Q a) {
    return {-a.x, -a.y, -a.z, -a.w};
}
__device__ Q operator*(float s, Q a) {
    return {s * a.x, s * a.y, s * a.z, s * a.w};
}
__device__ float dot(Q a, Q b) {
    return dot(xyz(a), xyz(b)) + a.w * b.w;
}
__device__ Q normalize(Q a) {
    const float square = dot(a, a);
    return square > 1000.0f * FLT_MIN ? (1.0f / sqrtf(square)) * a : Q{0, 0, 0, 1};
}
__device__ float length(V a) {
    return sqrtf(dot(a, a));
}
__device__ V defaultSoft(float hertz, float damping) {
    const float omega = 2.0f * 3.14159265359f * hertz;
    const float a1 = 2.0f * damping + defaultH * omega, a2 = defaultH * omega * a1,
                a3 = 1.0f / (1.0f + a2);
    return {omega / a1, a2 * a3, a3};
}
template <bool fixed>
__device__ V soft(float stepH, float hertz, float damping) {
    const float h = fixed ? defaultH : stepH;
    const float omega = 2.0f * 3.14159265359f * hertz;
    const float a1 = 2.0f * damping + h * omega, a2 = h * omega * a1, a3 = 1.0f / (1.0f + a2);
    return {omega / a1, a2 * a3, a3};
}
template <bool fixed>
__device__ V softness(float h, float jointHertz) {
    return soft<fixed>(h, fixed ? defaultJointHertz : jointHertz, 2);
}
__device__ float atan2b(float y, float x) {
    if (x == 0 && y == 0)
        return 0;
    const float ax = fabsf(x), ay = fabsf(y), a = fminf(ay, ax) / fmaxf(ay, ax);
    const float s = a * a, c = s * a, q = s * s;
    float r = 0.024840285f * q + 0.18681418f;
    const float t = -0.094097948f * q - 0.33213072f;
    r = r * s + t;
    r = r * c + a;
    if (ay > ax)
        r = 1.57079637f - r;
    if (x < 0)
        r = 3.14159274f - r;
    return y < 0 ? -r : r;
}
__device__ float twist(Q q) {
    float sign = q.w < 0 ? -1 : 1;
    return 2 * atan2b(sign * q.z, sign * q.w);
}
template <bool fixed>
__device__ float limitImpulse(float c, float speed, float mass, float old, bool biasEnabled,
                              float stepH, float jointHertz) {
    const float h = fixed ? defaultH : stepH;
    V s = {0, 1, 0};
    float bias = 0;
    if (c > 0)
        bias = c / h;
    else if (biasEnabled) {
        s = softness<fixed>(h, jointHertz);
        bias = s.x * c;
    }
    return fmaxf(old - s.y * mass * (speed + bias) - s.z * old, 0) - old;
}
// Clamp spherical limit increments before accumulating them, as Box3D does.
template <bool fixed>
__device__ float sphericalLimit(float c, float speed, float mass, float old, bool useBias,
                                float stepH, float jointHertz) {
    const float h = fixed ? defaultH : stepH;
    const V s = c <= 0 && useBias ? softness<fixed>(h, jointHertz) : V{0, 1, 0};
    const float bias = c > 0 ? c * (1.0f / h) : s.x * c;
    return fmaxf(-s.y * mass * (speed + bias) - s.z * old, -old);
}
using P = float2;
__device__ P operator+(P a, P b) {
    return {a.x + b.x, a.y + b.y};
}
__device__ P operator-(P a, P b) {
    return {a.x - b.x, a.y - b.y};
}
__device__ P operator*(float s, P a) {
    return {s * a.x, s * a.y};
}
__device__ P xy(Q a) {
    return {a.x, a.y};
}
__device__ float dot(P a, P b) {
    return a.x * b.x + a.y * b.y;
}
__device__ P solve2(float xx, float xy, float yy, P b) {
    const float d = xx * yy - xy * xy;
    if (d <= 1.17549435e-35f)
        return {};
    const float i = 1.0f / d;
    return {i * yy * b.x - i * xy * b.y, -i * xy * b.x + i * xx * b.y};
}
__device__ void saveVelocity(Body &b, V v, V w) {
    if (b.mass.x > 0) {
        b.v = pack(v);
        b.w = pack(w);
    }
}
template <unsigned kinds> __device__ void warm(Body *bodies, const Joint &j) {
    if (is<kinds>(j, 3))
        return;
    auto &a = bodies[j.ids.x];
    auto &b = bodies[j.ids.y];
    const auto ia = inertia(a), ib = inertia(b);
    const auto ra = rotate(a.dq, xyz(j.ra)), rb = rotate(b.dq, xyz(j.rb));
    if (is<kinds>(j, 0)) {
        const V d = xyz(b.dp) - xyz(a.dp) + xyz(j.dc) + (rb - ra);
        const V px = rotate(a.dq, rotate(j.qa, {1, 0, 0}));
        const V py = rotate(a.dq, rotate(j.qa, {0, 1, 0}));
        const V pz = rotate(a.dq, rotate(j.qa, {0, 0, 1}));
        const float axial = j.bounds.x - j.bounds.y;
        const V p = axial * px + j.linear.x * py + j.linear.y * pz;
        const V la = axial * cross(ra + d, px) + j.linear.x * cross(ra + d, py) +
                     j.linear.y * cross(ra + d, pz) + xyz(j.angular);
        const V lb = axial * cross(rb, px) + j.linear.x * cross(rb, py) +
                     j.linear.y * cross(rb, pz) + xyz(j.angular);
        saveVelocity(a, xyz(a.v) - a.mass.x * p, xyz(a.w) - ia * la);
        saveVelocity(b, xyz(b.v) + b.mass.x * p, xyz(b.w) + ib * lb);
        return;
    }
    const V p = xyz(j.linear);
    const V angular =
        is<kinds>(j, 2) ? xyz(j.spring) + xyz(j.motor) - j.bounds.z * xyz(j.swingAxis) +
                          (j.bounds.x - j.bounds.y) * xyz(j.twistAxis)
                    : j.angular.x * xyz(j.axisX) + j.angular.y * xyz(j.axisY) +
                          (j.spring.x + j.motor.x + j.bounds.x - j.bounds.y) * xyz(j.axisZ);
    saveVelocity(a, xyz(a.v) - a.mass.x * p, xyz(a.w) - ia * (cross(ra, p) + angular));
    saveVelocity(b, xyz(b.v) + b.mass.x * p, xyz(b.w) + ib * (cross(rb, p) + angular));
}
// Box3D joint.h: b3SolvePointConstraint. Copyright (c) 2026 Erin Catto.
// MIT: ../LICENSE-BOX3D. Apply the symmetric cofactors before dividing by det.
__device__ float differenceOfProducts(float a, float b, float c, float d) {
    return __fsub_rn(__fmul_rn(a, b), __fmul_rn(c, d));
}
__device__ V pointConstraint(Matrix ia, Matrix ib, V ra, V rb, float m, V rhs) {
    const auto d = differenceOfProducts;
    const auto scaledDifference = [=](float a, V b, float c, V e) -> V {
        return {d(a, b.x, c, e.x), d(a, b.y, c, e.y), d(a, b.z, c, e.z)};
    };
    const float axy = d(ra.z, ia.y.y, ra.y, ia.z.y), axz = d(ra.z, ia.y.z, ra.y, ia.z.z);
    const float bxy = d(rb.z, ib.y.y, rb.y, ib.z.y), bxz = d(rb.z, ib.y.z, rb.y, ib.z.z);
    const V ay = scaledDifference(ra.x, ia.z, ra.z, ia.x), az = scaledDifference(ra.y, ia.x, ra.x, ia.y);
    const V by = scaledDifference(rb.x, ib.z, rb.z, ib.x), bz = scaledDifference(rb.y, ib.x, rb.x, ib.y);
    const float xx = __fadd_rn(__fadd_rn(d(axy, ra.z, axz, ra.y), d(bxy, rb.z, bxz, rb.y)), m);
    const float yy = __fadd_rn(__fadd_rn(d(ay.z, ra.x, ay.x, ra.z), d(by.z, rb.x, by.x, rb.z)), m);
    const float zz = __fadd_rn(__fadd_rn(d(az.x, ra.y, az.y, ra.x), d(bz.x, rb.y, bz.y, rb.x)), m);
    const float xy = __fadd_rn(d(ay.y, ra.z, ay.z, ra.y), d(by.y, rb.z, by.z, rb.y));
    const float xz = __fadd_rn(d(az.y, ra.z, az.z, ra.y), d(bz.y, rb.z, bz.z, rb.y));
    const float yz = __fadd_rn(d(az.z, ra.x, az.x, ra.z), d(bz.z, rb.x, bz.x, rb.z));
    const V cx = {d(yy, zz, yz, yz), d(xz, yz, xy, zz), d(xy, yz, yy, xz)};
    const V cy = {cx.y, d(xx, zz, xz, xz), d(xy, xz, xx, yz)};
    const V cz = {cx.z, cy.z, d(xx, yy, xy, xy)};
    const float det = inertiaDot(V{xx, xy, xz}, cx);
    return fabsf(det) > 1000 * FLT_MIN ? (1 / det) * inertiaMul({cx, cy, cz}, rhs) : V{};
}
// Box3D revolute_joint.c: carry scalar axial speed through the spring,
// motor and limits, then apply the sum to angular velocity once.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
__device__ V addAxial(V w, float impulse, V axis) {
    return {__fadd_rn(w.x, __fmul_rn(impulse, axis.x)),
            __fadd_rn(w.y, __fmul_rn(impulse, axis.y)),
            __fadd_rn(w.z, __fmul_rn(impulse, axis.z))};
}
__device__ V revoluteSoft(float h, float hertz, float damping) {
    const float omega = 2.0f * 3.14159265359f * hertz;
    const float a1 = __fadd_rn(2 * damping, __fmul_rn(h, omega));
    const float a2 = h * omega * a1, a3 = 1.0f / (1.0f + a2);
    return {omega / a1, __fmul_rn(a2, a3), a3};
}
template <bool captureLimitMargins>
__device__ void revoluteAxial(Joint &j, Matrix ia, Matrix ib, V &wa, V &wb, Q rel,
                              bool useBias, float h, float invH, V constraintSoftness) {
    const V axis = xyz(j.axisZ), ga = inertiaMul(ia, axis), gb = inertiaMul(ib, axis);
    const float angle = twist(rel), mass = j.axisZ.w;
    const float k = inertiaDot(axis, ga + gb);
    float speed = inertiaDot(wb - wa, axis), impulse = 0;
    const auto accumulate = [&](float increment) {
        speed = __fadd_rn(speed, __fmul_rn(k, increment));
        impulse += increment;
    };
    const auto delta = [=](float cdot, float bias, V s, float old) {
        return __fsub_rn(__fmul_rn(__fmul_rn(-s.y, mass), __fadd_rn(cdot, bias)),
                         __fmul_rn(s.z, old));
    };
    const V ss = revoluteSoft(h, j.options.x, j.options.y);
    const float spring = delta(speed, __fmul_rn(ss.x, angle), ss, j.spring.x);
    j.spring.x += spring;
    accumulate(spring);
    const float cap = h * j.options.z, oldMotor = j.motor.x;
    const float motor = clamp(__fmul_rn(-mass, speed), -cap - oldMotor, cap - oldMotor);
    j.motor.x = oldMotor + motor;
    accumulate(motor);
    if (j.limits.w == 0) {
        const float lower = angle - j.limits.x, upper = j.limits.y - angle;
        if constexpr (captureLimitMargins) {
            j.bounds.z = lower;
            j.bounds.w = upper;
        }
        const auto limit = [&](float c, float cdot, float old) {
            const V s = c <= 0 && useBias ? constraintSoftness : V{0, 1, 0};
            const float bias = c > 0 ? __fmul_rn(c, invH) : s.x * c;
            return fmaxf(delta(cdot, bias, s, old), -old);
        };
        const float dl = limit(lower, speed, j.bounds.x);
        j.bounds.x += dl;
        accumulate(dl);
        const float du = limit(upper, -speed, j.bounds.y);
        j.bounds.y += du;
        impulse -= du;
    }
    wa = addAxial(wa, -impulse, ga);
    wb = addAxial(wb, impulse, gb);
}
template <unsigned kinds, bool fixed, bool captureLimitMargins = false>
__device__ void solve(Body *bodies, Joint &j, bool useBias, float stepH, float jointHertz, float invH) {
    const float h = fixed ? defaultH : stepH;
    if (is<kinds>(j, 3))
        return;
    auto &a = bodies[j.ids.x];
    auto &b = bodies[j.ids.y];
    const auto ia = inertia(a), ib = inertia(b), isum = ia + ib;
    V va = xyz(a.v), vb = xyz(b.v), wa = xyz(a.w), wb = xyz(b.w);
    const bool revolute = is<kinds>(j, 1);
    const V ra = revolute ? revoluteRotate(a.dq, xyz(j.ra)) : rotate(a.dq, xyz(j.ra));
    const V rb = revolute ? revoluteRotate(b.dq, xyz(j.rb)) : rotate(b.dq, xyz(j.rb));
    const Q qa = revolute ? revoluteFrame(a.dq, j.qa) : quat(a.dq, j.qa);
    Q qb = revolute ? revoluteFrame(b.dq, j.qb) : quat(b.dq, j.qb);
    if (is<kinds>(j, 0)) {
        const V cs = useBias ? softness<fixed>(h, jointHertz) : V{0, 1, 0};
        const float mm = a.mass.x + b.mass.x;
        const V d = xyz(b.dp) - xyz(a.dp) + xyz(j.dc) + (rb - ra);
        if (j.options.w != 0) {
            const V axis = rotate(a.dq, rotate(j.qa, {1, 0, 0}));
            const V ax = cross(ra + d, axis), bx = cross(rb, axis);
            const float mass = reciprocal(mm + dot(ax, ia * ax) + dot(bx, ib * bx));
            const float translation = dot(d, axis);
            const float speculative = 0.25f * (j.limits.y - j.limits.x);
            for (unsigned side = 0; side < 2; ++side) {
                float &bound = side ? j.bounds.y : j.bounds.x;
                const float sign = side ? -1.0f : 1.0f;
                const float c = side ? j.limits.y - translation : translation - j.limits.x;
                if (c < speculative) {
                    const float speed = sign * dot(vb + cross(wb, rb) - va - cross(wa, ra + d), axis);
                    const float delta = limitImpulse<fixed>(c, speed, mass, bound, useBias, h, jointHertz);
                    bound += delta;
                    const float impulse = sign * delta;
                    va -= a.mass.x * impulse * axis;
                    vb += b.mass.x * impulse * axis;
                    wa -= impulse * (ia * ax);
                    wb += impulse * (ib * bx);
                } else {
                    bound = 0;
                }
            }
        }
        const Q rel = quat(conjugate(qa), qb);
        const V c = rotate(qa, (rel.w < 0 ? -2.0f : 2.0f) * xyz(rel));
        const V angular = -cs.y * (inverse(isum) * (wb - wa + cs.x * c)) - cs.z * xyz(j.angular);
        j.angular = pack(xyz(j.angular) + angular);
        wa -= ia * angular;
        wb += ib * angular;
        const V py = rotate(a.dq, rotate(j.qa, {0, 1, 0}));
        const V pz = rotate(a.dq, rotate(j.qa, {0, 0, 1}));
        const V ay = cross(ra + d, py), az = cross(ra + d, pz);
        const V by = cross(rb, py), bz = cross(rb, pz);
        const V vr = vb + cross(wb, rb) - va - cross(wa, ra + d);
        const P cdot = {dot(py, vr), dot(pz, vr)};
        const P bias = cs.x * P{dot(py, d), dot(pz, d)};
        const P sol = solve2(mm + dot(ay, ia * ay) + dot(by, ib * by),
                             dot(ay, ia * az) + dot(by, ib * bz),
                             mm + dot(az, ia * az) + dot(bz, ib * bz), cdot + bias);
        const P impulse = -cs.y * sol - cs.z * xy(j.linear);
        const P linear = xy(j.linear) + impulse;
        j.linear = {linear.x, linear.y, 0, 0};
        const V p = impulse.x * py + impulse.y * pz;
        saveVelocity(a, va - a.mass.x * p, wa - ia * (impulse.x * ay + impulse.y * az));
        saveVelocity(b, vb + b.mass.x * p, wb + ib * (impulse.x * by + impulse.y * bz));
        return;
    }
    if (dot(qa, qb) < 0)
        qb = -qb;
    const Q rel = revolute ? revoluteFrame(conjugate(qa), qb) : quat(conjugate(qa), qb);
    const V cs = useBias ? softness<fixed>(h, jointHertz) : V{0, 1, 0};
    const float mm = a.mass.x + b.mass.x;
    if (j.options.w != 0 && revolute) {
        revoluteAxial<captureLimitMargins>(j, ia, ib, wa, wb, rel, useBias, h, invH,
                                           revoluteSoft(h, fixed ? defaultJointHertz : jointHertz, 2));
    } else if (j.options.w != 0) {
        const V ss = soft<fixed>(h, j.options.x, j.options.y);
        const float angle = twist(rel), cap = h * j.options.z;
        const V axis = xyz(j.twistAxis), iAxisA = ia * axis, iAxisB = ib * axis;
        const Matrix mass = inverse(isum);
        // b3DeltaQuatToRotation(rel, goal), negated and rotated by qa.
        const Q source = dot(rel, j.goal) < 0 ? -rel : rel;
        const V rotation = 2.0f * xyz(quat(j.goal + (-source), conjugate(source)));
        const V c = -rotate(qa, rotation);
        const V impulse = -ss.y * (mass * (wb - wa + ss.x * c)) - ss.z * xyz(j.spring);
        j.spring = pack(xyz(j.spring) + impulse);
        wa -= ia * impulse;
        wb += ib * impulse;
        const V old = xyz(j.motor);
        V total = old - mass * (wb - wa);
        const float speed = length(total);
        if (speed > cap)
            total = (cap / speed) * total;
        const V delta = total - old;
        j.motor = pack(total);
        wa -= ia * delta;
        wb += ib * delta;
        const float dl = sphericalLimit<fixed>(angle - j.limits.x, dot(wb - wa, axis),
                                               j.twistAxis.w, j.bounds.x, useBias, h, jointHertz);
        j.bounds.x += dl;
        wa -= dl * iAxisA;
        wb += dl * iAxisB;
        const float du = sphericalLimit<fixed>(j.limits.y - angle, dot(wa - wb, axis),
                                               j.twistAxis.w, j.bounds.y, useBias, h, jointHertz);
        j.bounds.y += du;
        wa += du * iAxisA;
        wb -= du * iAxisB;
        const float swingAngle = 2.0f * atan2b(sqrtf(dot(xy(rel), xy(rel))),
                                              sqrtf(rel.z * rel.z + rel.w * rel.w));
        const V swing = xyz(j.swingAxis);
        const float ds = sphericalLimit<fixed>(j.limits.z - swingAngle, dot(wa - wb, swing),
                                             j.swingAxis.w, j.bounds.z, useBias, h, jointHertz);
        j.bounds.z += ds;
        wa += ds * (ia * swing);
        wb -= ds * (ib * swing);
    }
    if (revolute) {
        const V px = 0.5f * revoluteRotate(qa, {rel.w, rel.z, -rel.y});
        const V py = 0.5f * revoluteRotate(qa, {-rel.z, rel.w, rel.x});
        j.axisX = pack(px);
        j.axisY = pack(py);
        const V wr = wb - wa;
        const P speed = {dot(wr, px), dot(wr, py)};
        const P sol = solve2(dot(px, isum * px), dot(px, isum * py), dot(py, isum * py),
                             speed + cs.x * xy(rel));
        const P impulse = -cs.y * sol - cs.z * xy(j.angular), angularTotal = xy(j.angular) + impulse;
        j.angular = {angularTotal.x, angularTotal.y, 0, 0};
        const V angular = impulse.x * px + impulse.y * py;
        wa -= ia * angular;
        wb += ib * angular;
    }
    const V cdot = vb + cross(wb, rb) - va - cross(wa, ra);
    const V separation = xyz(b.dp) - xyz(a.dp) + (rb - ra) + xyz(j.dc);
    const V rhs = cdot + cs.x * separation;
    const V response = pointConstraint(ia, ib, ra, rb, mm, rhs);
    const V p = -cs.y * response - cs.z * xyz(j.linear);
    j.linear = pack(xyz(j.linear) + p);
    va -= a.mass.x * p;
    vb += b.mass.x * p;
    wa -= ia * cross(ra, p);
    wb += ib * cross(rb, p);
    saveVelocity(a, va, wa);
    saveVelocity(b, vb, wb);
}
template <bool fixed>
__global__ void positions(Body *bodies, unsigned count, float stepH, float stepMaxAngularSpeed) {
    const float h = fixed ? defaultH : stepH;
    const float maxAngularSpeed = fixed ? defaultMaxAngularSpeed : stepMaxAngularSpeed;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || bodies[i].mass.x == 0)
        return;
    auto &b = bodies[i];
    const float speed = length(xyz(b.v)), angularSpeed = length(xyz(b.w));
    if (speed > 400)
        b.v = pack((400 / speed) * xyz(b.v));
    if (angularSpeed > maxAngularSpeed)
        b.w = pack((maxAngularSpeed / angularSpeed) * xyz(b.w));
    b.dp = pack(xyz(b.dp) + h * xyz(b.v));
    b.dq = normalize(b.dq + quat(pack((0.5f * h) * xyz(b.w)), b.dq));
}
__global__ void finalize(Body *bodies, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto &b = bodies[i];
    b.p = b.p + b.dp;
    b.q = normalize(quat(b.dq, b.q));
    b.origin = pack(xyz(b.p) - rotate(b.q, xyz(b.center)));
}
