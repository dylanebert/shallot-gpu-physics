// Derived from Box3D contact_solver.c, contact_solver_wide.inl and Shallot contact_wide.rs.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
__device__ V wideInvRotateNormal(Q q, V n) {
    const V t = roundedScale(2, gjkCross(xyz(q), n));
    return roundedAdd(roundedAdd(n, roundedScale(-q.w, t)), gjkCross(xyz(q), t));
}

// Instantiated with compile-time defaults or with launch-local step settings.
template <bool overflow, bool captureSeparation = false>
__device__ void solveContact(Body *bodies, Contact &c, bool useBias STEP_PARAMS) {
    if (!c.ids.w)
        return;
    auto &a = bodies[c.ids.x];
    auto &b = bodies[c.ids.y];
    const auto ia = inertia(a), ib = inertia(b);
    V va = xyz(a.v), vb = xyz(b.v), wa = xyz(a.w), wb = xyz(b.w);
    const V n = xyz(c.normal);
    const V dp = roundedAdd(xyz(b.dp), -xyz(a.dp));
    const float normalSeparation = overflow ? 0 : gjkDot(n, dp);
    const V normalA = overflow ? V{} : wideInvRotateNormal(a.dq, n);
    const V normalB = overflow ? V{} : wideInvRotateNormal(b.dq, n);
    float total = 0, lever = 0;
    const V ss = a.mass.x == 0 || b.mass.x == 0 ? STATIC_SOFTNESS : CONTACT_SOFTNESS;
    for (unsigned k = 0; k < c.ids.w; ++k) {
        auto &cp = c.points[k];
        const V ra = xyz(cp.ra), rb = xyz(cp.rb);
        // The scalar overflow solver subtracts rotated anchors before adding dp.
        // The wide graph solver instead projects dp and both inverse-rotated normals.
        // Preserve the float32 operation order: cancellation here changes speculative bias.
        float s;
        if constexpr (overflow) {
            const V ds = roundedAdd(dp, roundedAdd(collisionRotate(b.dq, rb), -collisionRotate(a.dq, ra)));
            s = __fadd_rn(gjkDot(ds, n), cp.ra.w);
        } else {
            const float anchorSeparation = __fsub_rn(gjkDot(normalB, rb), gjkDot(normalA, ra));
            s = __fadd_rn(__fadd_rn(normalSeparation, anchorSeparation), cp.ra.w);
        }
        if constexpr (captureSeparation)
            cp.stored.w = s;
        float bias = 0, ms = 1, isc = 0;
        if (s > 0)
            bias = __fmul_rn(s, STEP_INV_INTERVAL);
        else if (useBias) {
            bias = fmaxf(ss.y * ss.x * s, -PUSH_SPEED);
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
        const V dw = wb - wa;
        // Pinned: under -fmad=true the compiler chose which product to round by the shape of
        // the colored loop, and a loop change flipped it by one ULP (f69a1d0).
        const float twistSpeed = __fmaf_rn(n.z, dw.z, __fmaf_rn(n.x, dw.x, __fmul_rn(n.y, dw.y)));
        c.friction.w = clamp(oldTwist - c.friction.z * twistSpeed, -twistMax, twistMax);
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

// Box3D solver.c runs the serial overflow stage before the graph colors.
template <Mode mode>
__global__ void solveOverflow(Scene s STEP_PARAMS) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= s.worlds)
        return;
    const auto list = s.overflowIndex + world * s.nc;
    for (unsigned j = 0, count = s.broad[world * s.broadStride + 3]; j < count; ++j) {
        auto &c = s.contacts[list[j]];
        if constexpr (mode == Restitution)
            restituteContact(s.bodies, c);
        else if constexpr (mode == Warm)
            warmContact(s.bodies, c);
        else
            solveContact<true>(s.bodies, c, mode == Solve STEP_ARGS);
    }
}

template <Mode mode, unsigned kinds = 0, bool captureLimitMargins = false>
__global__ void colored(Scene s STEP_PARAMS) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned world = blockIdx.x * 2 + warp;
    if (world >= s.worlds)
        return;
    __shared__ unsigned counts[2][23];
    if (lane < 23)
        counts[warp][lane] = s.nc ? index(s, world, lane)[0] : 0;
    __syncwarp();
    for (unsigned i = 0; i < s.colorCount; ++i) {
        const unsigned color = s.colors[i];
        const unsigned count = counts[warp][color];
        const unsigned start = s.offsets[color], end = s.offsets[color + 1];
        if (!count && (mode == Restitution || start == end))
            continue;
        if constexpr (mode != Restitution)
            for (unsigned j = start + lane; j < end; j += 32) {
                auto &joint = s.joints[world * s.nj + s.order[j]];
                if constexpr (mode == Warm)
                    warm<kinds>(s.bodies, joint);
                else
                    solve<kinds, FIXED_STEP, captureLimitMargins>(
                        s.bodies, joint, mode == Solve, STEP_INTERVAL, JOINT_HERTZ, STEP_INV_INTERVAL);
            }
        // Preserve joint-before-contact dispatch order, then fence the next color.
        __syncwarp();
        const auto list = count ? index(s, world, color) : nullptr;
        for (unsigned j = lane; j < count; j += 32) {
            auto &c = s.contacts[list[j + 1]];
            if constexpr (mode == Restitution)
                restituteContact(s.bodies, c);
            else if constexpr (mode == Warm)
                warmContact(s.bodies, c);
            else
                solveContact<false, captureLimitMargins>(s.bodies, c, mode == Solve STEP_ARGS);
        }
        __syncwarp();
    }
}
