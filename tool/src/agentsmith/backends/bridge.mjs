// The Node side of the bridge to Python (`langgraphjs/bridge.py`), shared by the frameworks that run in Node. Python
// sends one operation per JSON line on standard input and reads its result on standard output; while an operation
// runs, it may call back to Python, which owns the semantics and the checks.
import { AsyncLocalStorage } from "node:async_hooks";
import readline from "node:readline";

const send = (message) => process.stdout.write(JSON.stringify(message) + "\n");
// Standard output carries the protocol alone, so a framework's logs are dropped; console.error and Node's own
// errors remain.
for (const level of ["log", "info", "debug", "warn"]) console[level] = () => {};

// A failure of a callback comes back as the token of the exception Python keeps and the failure effects it declares,
// so that the framework can retry or recover it and Python can raise the original exception again.
export class PythonFailure extends Error {
  constructor({ token, name, message, effects }) {
    super(message);
    this.name = name;
    this.token = token;
    this.effects = effects;
  }
}

// Each callback carries the workflow it serves (the number of builds so far, inherited by everything an operation
// starts); Python refuses a callback of an earlier workflow, from work that outlived its run.
let calls = 0, built = 0;
const epochs = new AsyncLocalStorage();
const waiting = new Map();
export function python(call) {
  const id = ++calls;
  send({ callback: id, epoch: epochs.getStore(), ...call });
  return new Promise((resolve, reject) => waiting.set(id, { resolve, reject }));
}

// Serve `operations` (by name, `build` starting a new workflow) until standard input closes: the process ends with
// its owner, and work of an abandoned run ends with it. `serialized` turns an error into what Python rebuilds.
export function serve(operations, serialized) {
  const run = async ({ id, op, ...args }) => {
    try {
      if (op === "build") built += 1;
      send({ id, result: (await epochs.run(built, () => operations[op](args))) ?? null });
    } catch (error) {
      send({ id, error: serialized(error) });
    }
  };
  readline.createInterface({ input: process.stdin }).on("close", () => process.exit(0)).on("line", (line) => {
    const message = JSON.parse(line);
    if ("reply" in message) {
      const { resolve, reject } = waiting.get(message.reply);
      waiting.delete(message.reply);
      if ("failure" in message) reject(new PythonFailure(message.failure));
      else resolve(message.result);
    } else {
      run(message);
    }
  });
}
