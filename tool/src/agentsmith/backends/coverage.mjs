// Shared by both JavaScript backends. Instrumentation lives only in a separate coverage deployment's node_modules;
// an ordinary hunt never calls these operations. Each measured execution has a fresh worker and Node process.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

export async function prepareCoverage() {
  const root = join(process.cwd(), "node_modules");
  const manifest = JSON.parse(readFileSync(join(root, ".coverage-manifest.json"), "utf8"));
  const failed = [];
  for (const name of Object.keys(manifest.files).sort()) {
    try {
      await import(pathToFileURL(join(root, name)).href);
    } catch {  // Optional integrations may not import; their files still belong to the fixed denominator.
      failed.push(name);
    }
  }
  takeCoverage();  // All module-loading work is outside the execution's measurement.
  return failed;
}

export function takeCoverage() {
  if (!globalThis.__coverage__) throw new Error("the framework's packages are not instrumented");
  const hits = {};
  for (const [path, file] of Object.entries(globalThis.__coverage__)) {
    const statements = Object.keys(file.s).filter((id) => file.s[id] > 0).map(Number);
    const branches = [];
    for (const [id, counts] of Object.entries(file.b)) {
      counts.forEach((count, outcome) => {
        if (count > 0) branches.push([Number(id), outcome]);
        counts[outcome] = 0;
      });
    }
    for (const id of statements) file.s[id] = 0;
    if (statements.length || branches.length) hits[path] = { statements, branches };
  }
  return hits;
}
