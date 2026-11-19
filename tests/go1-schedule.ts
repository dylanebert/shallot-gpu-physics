import { GO1_HOME, go1Model } from "../src/go1";

// First settle at home, then alternate lateral and longitudinal support and
// drive the hinges between their control endpoints. One bit per actuator.
const patterns = [
    0b000011001111, 0b111100110000, 0b101010101010, 0b010101010101, 0b111111111111, 0,
    0b011100111000, 0b100011000111,
];
const block = 40;

export const GO1_STEPS = 10 + block * patterns.length;
const model = go1Model();

/** Zero-based frame in the shared-input stress rollout. */
export function go1Target(step: number, joint: number): number {
    if (step < 10) return GO1_HOME[joint];
    return model[1 + joint].hinge!.range[(patterns[Math.floor((step - 10) / block)] >> joint) & 1];
}
