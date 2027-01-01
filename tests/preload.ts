import { setDefaultTimeout } from "bun:test";
import { shallot } from "@dylanebert/shallot/bun";
import { plugin } from "bun";

// Ends a hang; other work on the machine must not fail a slow test.
setDefaultTimeout(60_000);
// Of the tests, only qualify-oracle's draw randomly rounded runs. Naming Verificarlo makes box3d-oracle check its whole
// installation at every native step, 2 ms each on the A10G's host.
if (process.env.NODE_ENV === "test" && !process.env.QUALIFY_ORACLE)
    delete process.env.VERIFICARLO_PREFIX;
plugin(shallot({ root: import.meta.dir }));
