import { createHash } from "node:crypto";
import {
    encodeState,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
} from "box3d-oracle/bin/step.ts";

class Results<T> {
    private readonly identities = new Map<string, Map<string, Promise<T>>>();
    constructor(private readonly capacity: number) {}
    get(oracle: Pick<StepOracle, "identity">, input: string, compute: () => Promise<T>) {
        // The getter checks the executing snapshot before a hit just as before a fresh run.
        const identity = oracle.identity;
        let entries = this.identities.get(identity);
        if (!entries) this.identities.set(identity, (entries = new Map()));
        const key = createHash("sha256").update(input).digest("hex");
        let result = entries.get(key);
        if (result) entries.delete(key);
        else {
            const bucket = entries;
            result = compute().catch((error) => {
                if (bucket.get(key) === result) bucket.delete(key);
                throw error;
            });
        }
        entries.set(key, result);
        if (entries.size > this.capacity) entries.delete(entries.keys().next().value!);
        return result.then((value) => {
            void oracle.identity;
            return value;
        });
    }
}

/** A worker's bounded reuse of exact seeded ensembles across holds with different bound quantiles. */
export class RunReuse {
    private readonly results: Results<StepResult[]>;
    constructor(capacity = 4) {
        this.results = new Results(capacity);
    }
    wrap(oracle: Pick<StepOracle, "identity" | "independentRuns">, scene: StepScene) {
        const compute = oracle.independentRuns.bind(oracle);
        return (state: StepState, count: number, purpose = "null") =>
            this.results.get(oracle, `${purpose}\n${count}\n${encodeState(scene, state)}`, () =>
                compute(state, count, purpose),
            );
    }
}

/** Native world-steps with byte-identical input need no second lane request, across worlds or holds. */
export class NativeReuse {
    private readonly results = new Results<StepResult>(16);
    wrap(oracle: Pick<StepOracle, "identity" | "step">, scene: StepScene) {
        return (state: StepState) =>
            this.results.get(oracle, encodeState(scene, state), () => oracle.step(state));
    }
}
