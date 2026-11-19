struct Motor {
    V axis;
    float gear;
    unsigned frame, first, last;
    float sign;
};
static_assert(sizeof(Motor) == 8 * sizeof(float));
struct MotorGroup {
    unsigned a, b, count, indices[3];
};
static_assert(sizeof(MotorGroup) == 6 * sizeof(unsigned));
__device__ V motorAxis(const Body *bodies, const Motor *motors, unsigned i) {
    const Motor m = motors[i];
    if (m.frame != none)
        return rotate(bodies[m.frame].q, m.axis);
    const Motor a = motors[m.first], b = motors[m.last];
    return m.sign * unit(cross(rotate(bodies[a.frame].q, a.axis), rotate(bodies[b.frame].q, b.axis)));
}
__global__ void applyActions(Body *bodies, unsigned nb, unsigned worlds, const float *actions,
                             const Motor *motors, unsigned nm, const MotorGroup *groups, unsigned ng) {
    const unsigned world = blockIdx.x * blockDim.x + threadIdx.x;
    if (world >= worlds)
        return;
    bodies += world * nb;
    actions += world * nm;
    V torques[32]{};
    for (unsigned g = 0; g < ng; ++g) {
        const MotorGroup group = groups[g];
        const unsigned i = group.indices[0];
        const V x = motorAxis(bodies, motors, i);
        const float tx = motors[i].gear * clamp(actions[i], -1, 1);
        V t = tx * x;
        if (group.count > 1) {
            const unsigned j = group.indices[1], k = group.indices[2];
            const V y = motorAxis(bodies, motors, j);
            const V z = group.count == 3 ? motorAxis(bodies, motors, k) : unit(cross(x, y));
            const V xy = cross(x, y), yz = cross(y, z), zx = cross(z, x);
            const float ty = motors[j].gear * clamp(actions[j], -1, 1);
            t = tx * yz + ty * zx;
            if (group.count == 3)
                t += (motors[k].gear * clamp(actions[k], -1, 1)) * xy;
            t = t / dot(x, yz);
        }
        torques[group.b] += t;
        torques[group.a] -= t;
    }
    for (unsigned b = 1; b < nb; ++b)
        bodies[b].torque = pack(torques[b]);
}
