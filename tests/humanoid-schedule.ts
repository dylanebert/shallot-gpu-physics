// The humanoid's oracle schedule and what it must reach: the step oracle's 1500-step hold drives the
// port with these actions, and tests/humanoid-schedule.gpu.test.ts holds that they drive every joint
// past its limits, every pair kind into contact and the body onto the ground.
import { ACTION_COUNT, type BatchRows } from "../src";
import { CONTACT_FLOATS } from "../src/contacts";
import { conjugate, humanoidModel, parts, qmul, swingAngle, twistAngle } from "../src/humanoid";
import { BODY_FLOATS } from "../src/scene";

export const HUMANOID_STEPS = 1500;
export const HUMANOID_WORLDS = 4;

/** Full-scale torques held 20 steps then reversed, every motor together on even worlds and in
 * alternating phases on odd ones, as the whole-rollout smoke test drives them. */
export const humanoidActions = (step: number, world: number) =>
    Float32Array.from({ length: ACTION_COUNT }, (_, m) =>
        (Math.floor((step - 1) / 20) + (world % 2 === 0 ? 0 : 3 + m)) % 2 === 0 ? 1 : -1,
    );

/** Each joint's extremes, the pair kinds touched and the lowest dynamic body over a run's rows. */
export class HumanoidCoverage {
    private readonly model = humanoidModel();
    private readonly reached: { low: number; high: number; cone: number }[][];
    private readonly touched = new Set<string>();
    private lowest = Infinity;

    constructor(private readonly worlds: number) {
        this.reached = Array.from({ length: worlds }, () =>
            this.model.joints.map(() => ({ low: Infinity, high: -Infinity, cone: 0 })),
        );
    }

    observe(after: BatchRows): void {
        const bodies = new Float32Array(after.bodies.buffer);
        const count = this.model.bodies.length;
        for (let w = 0; w < this.worlds; w++) {
            const q = (b: number) => {
                const o = (w * count + b) * BODY_FLOATS + 4;
                return Array.from(bodies.subarray(o, o + 4));
            };
            this.model.joints.forEach((joint, j) => {
                const rel = qmul(
                    conjugate(qmul(q(joint.a), joint.frameA)),
                    qmul(q(joint.b), joint.frameB),
                );
                const r = this.reached[w][j];
                r.low = Math.min(r.low, twistAngle(rel));
                r.high = Math.max(r.high, twistAngle(rel));
                r.cone = Math.max(r.cone, swingAngle(rel));
            });
            for (let b = 1; b < count; b++)
                this.lowest = Math.min(this.lowest, bodies[(w * count + b) * BODY_FLOATS + 1]);
            const contacts = after.contacts;
            const per = contacts.length / this.worlds;
            for (let o = w * per; o < (w + 1) * per; o += CONTACT_FLOATS)
                if (contacts[o + 3])
                    this.touched.add(
                        [contacts[o + 4], contacts[o + 5]]
                            .map((shape) => this.model.shapes[shape].kind)
                            .join("/"),
                    );
        }
    }

    /** Degrees short of each limit per world and joint, negative once past it; a lock's band is the
     * default pose's twist ±1 degree, from its spring target. */
    shortfall(): number[][][] {
        const deg = (x: number) => (x * 180) / Math.PI;
        return this.reached.map((joints) =>
            joints.map((r, j) => {
                const joint = this.model.joints[j];
                if (joint.kind === "revolute")
                    return [deg(r.low - joint.lower), deg(joint.upper - r.high)];
                const locked = parts[joint.b - 1].hinges.length === 2;
                const rest = twistAngle(joint.target);
                const [lower, upper] = locked
                    ? [rest - Math.PI / 180, rest + Math.PI / 180]
                    : [joint.lower, joint.upper];
                return [deg(joint.cone - r.cone), deg(r.low - lower), deg(upper - r.high)];
            }),
        );
    }

    /** What the schedule must reach, each part true: every limit reached or passed, all five pair
     * kinds (capsule 0, sphere 1, ground box 2) touching, a body's center within 0.1 m of the
     * ground; the feet's rest 0.24 m. */
    verdict() {
        return {
            everyLimit: this.shortfall().every((w) => w.every((s) => s.every((x) => x <= 0))),
            pairKinds: [...this.touched].sort(),
            onTheGround: this.lowest < 0.1,
        };
    }

    summary() {
        return {
            pairKinds: [...this.touched].sort(),
            lowest: this.lowest,
            shortfall: this.shortfall().map((w) => w.map((s) => s.map(Math.round))),
        };
    }
}

export const HUMANOID_REACHED = {
    everyLimit: true,
    pairKinds: ["0/0", "0/1", "1/1", "2/0", "2/1"],
    onTheGround: true,
};
