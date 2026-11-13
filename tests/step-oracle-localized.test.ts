import { expect, test } from "bun:test";
import { type Localized, localizedVerdict } from "./step-oracle-world";

test("an unrelated failing world-step cannot catch a below-threshold injection", () => {
    const probe: Localized = {
        place: "body linear velocity",
        kind: "floor",
        step: 12,
        key: "bodies.1.linearVelocity",
        tolerance: 1e-4,
        model: "exact",
        cleanExceed: 0,
        cleanRatio: 0.1,
        multiples: [
            { m: 0.01, exceed: 0, ratio: 0.01 },
            { m: 2, exceed: 1, ratio: 2 },
        ],
    };
    const held = {
        count: 4,
        threshold: 0,
        ratioThreshold: 1.74,
        topRatios: [{ step: 1354, world: 0, ratio: 2.418 }],
    };
    const judged = localizedVerdict(probe, held);
    expect(judged.multiples[0].caughtBy).toBe("missed");
    expect(judged.multiples[1].caughtBy).toBe("count+ratio");
    expect(judged.multiples[0].largest).toBe(0.01);
    const alreadyFailing = localizedVerdict({ ...probe, cleanExceed: 4, cleanRatio: 2.418 }, held);
    expect(alreadyFailing.multiples[1].caughtBy).toBe("missed");
});
