// Instruments a JavaScript framework's packages with Istanbul in a separate copy, and writes the
// denominators: every file's statements and branches, whether or not a run loads it.
//
//     node instrument.mjs SOURCE_NODE_MODULES OUT_NODE_MODULES [langgraphjs|mastra]
//
// OUT_NODE_MODULES is a copy of SOURCE_NODE_MODULES in which the JavaScript files of the measured packages carry
// Istanbul's counters (in globalThis.__coverage__), and OUT_NODE_MODULES/.coverage-manifest.json lists, per file (by
// its path below node_modules), its statement ids and its branches with their numbers of outcomes. The measured
// packages and scopes are shared with the meter through backends/javascript_coverage.json. LangGraph.js measures its
// graph, checkpointers and LangChain core; Mastra measures core (including bundled chunks) and its libsql store.
// Only their ES modules count: the bridge's server imports them, and the packages ship a CommonJS twin of nearly every
// file (.cjs), which it never loads and which would count the same code twice.
//
// SOURCE_NODE_MODULES must hold what the bridge's package-lock.json (beside it) pins, as `npm ci` installs it: every
// package the lockfile lists is checked. The manifest records the lockfile's digest, the measured packages' versions,
// the Node version that ran this and the digest of the instrumented files (each one's name and content, in the order of
// their names), which the meter checks before it measures.
import { createHash } from "node:crypto";
import { cpSync, existsSync, readFileSync, readdirSync, realpathSync, statSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { createInstrumenter } from "istanbul-lib-instrument";

const profiles = JSON.parse(readFileSync(new URL("../backends/javascript_coverage.json", import.meta.url), "utf8"));
const [source, out, framework = "langgraphjs"] = process.argv.slice(2);
if (!source || !out || !profiles[framework]) {
  throw new Error("usage: node instrument.mjs SOURCE_NODE_MODULES OUT_NODE_MODULES [langgraphjs|mastra]");
}
const { packages: PACKAGES, scopes } = profiles[framework];
if (existsSync(join(source, ".coverage-manifest.json"))) throw new Error("source is already instrumented");
if (existsSync(out)) throw new Error(`${out} exists: the instrumented copy goes to a new directory`);
const lockfile = readFileSync(join(source, "..", "package-lock.json"));
for (const [key, entry] of Object.entries(JSON.parse(lockfile).packages)) {
  if (!key.startsWith("node_modules/")) continue;  // The bridge's own package.
  const installed = join(source, key.slice("node_modules/".length), "package.json");
  if (!existsSync(installed)) {
    if (entry.optional) continue;  // For another platform.
    throw new Error(`${key} is in the lockfile but not installed`);
  }
  const version = JSON.parse(readFileSync(installed, "utf8")).version;
  if (version !== entry.version) throw new Error(`${key}: ${version} installed, ${entry.version} in the lockfile`);
}
// Dereference both the root and any linked packages: instrumenting the copy must never change the original hunt.
cpSync(realpathSync(source), out, { recursive: true, dereference: true });

const instrumenter = createInstrumenter({ esModules: true, coverageVariable: "__coverage__", compact: true,
  produceSourceMap: false, autoWrap: true });
const manifest = {};

function* scripts(directory) {
  for (const name of readdirSync(directory)) {
    const path = join(directory, name);
    if (name === "node_modules") continue;  // A package's own dependencies are not measured.
    if (statSync(path).isDirectory()) yield* scripts(path);
    else if (/\.m?js$/.test(name)) yield path;
  }
}

for (const pkg of PACKAGES) {
  const root = join(out, pkg);
  if (!existsSync(root)) throw new Error(`${pkg} is not installed in ${source}`);
  for (const path of scripts(root)) {
    const name = relative(out, path);
    if (!Object.values(scopes).flat().some((prefix) => name.startsWith(prefix))) continue;
    if (!/^[\x20-\x7e]+$/.test(name)) throw new Error(`${name}: not an ASCII name`);
    const code = readFileSync(path, "utf8");
    const instrumented = instrumenter.instrumentSync(code, name);  // Counters keyed by the manifest's name.
    const coverage = instrumenter.lastFileCoverage();
    writeFileSync(path, instrumented);
    manifest[name] = { statements: Object.keys(coverage.statementMap).map(Number),
      branches: Object.entries(coverage.branchMap).map(([id, branch]) => [Number(id), branch.locations.length]) };
  }
}
const instrumentedFiles = createHash("sha256");  // Names are ASCII: JavaScript sorts them as Python does.
for (const name of Object.keys(manifest).sort()) {
  instrumentedFiles.update(name).update("\0").update(readFileSync(join(out, name))).update("\0");
}
const versions = Object.fromEntries(PACKAGES.map((pkg) => [pkg, JSON.parse(readFileSync(join(out, pkg, "package.json"), "utf8")).version]));
writeFileSync(join(out, ".coverage-manifest.json"), JSON.stringify({ framework, scopes, node: process.version,
  lockfile_sha256: createHash("sha256").update(lockfile).digest("hex"), packages: versions,
  instrumented_sha256: instrumentedFiles.digest("hex"), files: manifest }));
const files = Object.keys(manifest).length;
const statements = Object.values(manifest).reduce((sum, file) => sum + file.statements.length, 0);
const branches = Object.values(manifest).reduce((sum, file) => sum + file.branches.reduce((n, [, outcomes]) => n + outcomes, 0), 0);
console.log(JSON.stringify({ framework, node: process.version, packages: versions, files, statements, branches }));
