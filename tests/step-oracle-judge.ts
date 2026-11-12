// A lane host's judge: reads requests (step-oracle-judging.ts's JudgeRequest) as lines on stdin, from
// any number of holds and scenes, judges them on one worker thread per core of this host, and writes
// each score as a line on stdout, in any order, tagged with its request's id, until stdin ends. A hold
// reaches it through a pipe, local or over ssh (STEP_ORACLE_JUDGE), so decoding and scoring share the
// lanes' host.
import { type JudgeRequest, Pool } from "./step-oracle-judging";
import { fromWire, toWire } from "./step-oracle-world";

const pool = new Pool();
const reader = Bun.stdin.stream().getReader();
const decoder = new TextDecoder();
let buffered = "";
const running: Promise<void>[] = [];
for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffered += decoder.decode(value, { stream: true });
    const lines = buffered.split("\n");
    buffered = lines.pop()!;
    for (const line of lines.filter(Boolean)) {
        const request = fromWire(line) as JudgeRequest;
        running.push(
            pool.run(request).then((answer) => {
                process.stdout.write(`${toWire({ id: request.id, ...answer })}\n`);
            }),
        );
    }
}
await Promise.all(running);
pool.close();
