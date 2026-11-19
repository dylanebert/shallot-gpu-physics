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
__device__ V soft(float hertz, float damping) {
    const float omega = 2.0f * 3.14159265359f * hertz;
    const float a1 = 2.0f * damping + h * omega, a2 = h * omega * a1, a3 = 1.0f / (1.0f + a2);
    return {omega / a1, a2 * a3, a3};
}
__device__ V softness() {
    return soft(60, 2);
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
__device__ float limitImpulse(float c, float speed, float mass, float old, bool biasEnabled) {
    V s = {0, 1, 0};
    float bias = 0;
    if (c > 0)
        bias = c / h;
    else if (biasEnabled) {
        s = softness();
        bias = s.x * c;
    }
    return fmaxf(old - s.y * mass * (speed + bias) - s.z * old, 0) - old;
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
__device__ void warm(Body *bodies, const Joint &j) {
    auto &a = bodies[j.ids.x];
    auto &b = bodies[j.ids.y];
    const auto ia = inertia(a), ib = inertia(b);
    const auto ra = rotate(a.dq, xyz(j.ra)), rb = rotate(b.dq, xyz(j.rb));
    if (j.ids.z == 0) {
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
    const V angular = j.angular.x * xyz(j.axisX) + j.angular.y * xyz(j.axisY) +
                      (j.spring.x + j.motor.x + j.bounds.x - j.bounds.y) * xyz(j.axisZ);
    saveVelocity(a, xyz(a.v) - a.mass.x * p, xyz(a.w) - ia * (cross(ra, p) + angular));
    saveVelocity(b, xyz(b.v) + b.mass.x * p, xyz(b.w) + ib * (cross(rb, p) + angular));
}
__device__ void solve(Body *bodies, Joint &j, bool useBias) {
    auto &a = bodies[j.ids.x];
    auto &b = bodies[j.ids.y];
    const auto ia = inertia(a), ib = inertia(b), isum = ia + ib;
    V va = xyz(a.v), vb = xyz(b.v), wa = xyz(a.w), wb = xyz(b.w);
    const V ra = rotate(a.dq, xyz(j.ra)), rb = rotate(b.dq, xyz(j.rb));
    const Q qa = quat(a.dq, j.qa);
    Q qb = quat(b.dq, j.qb);
    if (j.ids.z == 0) {
        const V cs = useBias ? softness() : V{0, 1, 0};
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
                    const float delta = limitImpulse(c, speed, mass, bound, useBias);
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
    const Q rel = quat(conjugate(qa), qb);
    const V cs = useBias ? softness() : V{0, 1, 0};
    const float mm = a.mass.x + b.mass.x;
    if (j.options.w != 0) {
        const V ss = soft(j.options.x, j.options.y), axis = xyz(j.axisZ);
        const V iAxisA = ia * axis, iAxisB = ib * axis;
        const float angle = twist(rel);
        const float impulse =
            -ss.y * j.axisZ.w * (dot(wb - wa, axis) + ss.x * angle) - ss.z * j.spring.x;
        j.spring.x += impulse;
        wa -= impulse * iAxisA;
        wb += impulse * iAxisB;
        const float old = j.motor.x, cap = h * j.options.z;
        j.motor.x = clamp(old - j.axisZ.w * dot(wb - wa, axis), -cap, cap);
        const float delta = j.motor.x - old;
        wa -= delta * iAxisA;
        wb += delta * iAxisB;
        const float dl =
            limitImpulse(angle - j.limits.x, dot(wb - wa, axis), j.axisZ.w, j.bounds.x, useBias);
        j.bounds.x += dl;
        wa -= dl * iAxisA;
        wb += dl * iAxisB;
        const float du =
            limitImpulse(j.limits.y - angle, dot(wa - wb, axis), j.axisZ.w, j.bounds.y, useBias);
        j.bounds.y += du;
        wa += du * iAxisA;
        wb -= du * iAxisB;
    }
    const V x = {1, 0, 0}, y = {0, 1, 0};
    const V px = 0.5f * rotate(qa, rel.w * x + cross(xyz(rel), x));
    const V py = 0.5f * rotate(qa, rel.w * y + cross(xyz(rel), y));
    j.axisX = pack(px);
    j.axisY = pack(py);
    const V wr = wb - wa;
    const P speed = {dot(wr, px), dot(wr, py)};
    const P sol =
        solve2(dot(px, isum * px), dot(px, isum * py), dot(py, isum * py), speed + cs.x * xy(rel));
    const P impulse = -cs.y * sol - cs.z * xy(j.angular), angularTotal = xy(j.angular) + impulse;
    j.angular = {angularTotal.x, angularTotal.y, 0, 0};
    const V angular = impulse.x * px + impulse.y * py;
    wa -= ia * angular;
    wb += ib * angular;
    const V cdot = vb + cross(wb, rb) - va - cross(wa, ra);
    const V separation = xyz(b.dp) - xyz(a.dp) + (rb - ra) + xyz(j.dc);
    const Matrix sa = skew(ra), sb = skew(rb);
    const Matrix k =
        Matrix{{mm, 0, 0}, {0, mm, 0}, {0, 0, mm}} - (mul(sa, mul(ia, sa)) + mul(sb, mul(ib, sb)));
    const V p = -cs.y * (inverse(k) * (cdot + cs.x * separation)) - cs.z * xyz(j.linear);
    j.linear = pack(xyz(j.linear) + p);
    va -= a.mass.x * p;
    vb += b.mass.x * p;
    wa -= ia * cross(ra, p);
    wb += ib * cross(rb, p);
    saveVelocity(a, va, wa);
    saveVelocity(b, vb, wb);
}
__global__ void positions(Body *bodies, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || bodies[i].mass.x == 0)
        return;
    auto &b = bodies[i];
    const float speed = length(xyz(b.v)), angularSpeed = length(xyz(b.w));
    constexpr float maxAngularSpeed = 0.25f * 3.14159265359f * 60.0f;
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
