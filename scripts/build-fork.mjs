// Build entry for this fork's in-place replacement install.
//
// Upstream stamps a plain `npm run build` as data channel "dev", which sends
// the proxy to ~/.local/share/billion-context-dev. Installing such an artifact
// over a released package (which uses the main channel and the historical
// ~/.local/share/billion-context root) makes every existing session's blocks
// invisible without deleting anything. This fork is only installed as a
// drop-in replacement, so its build must be stamped "main": run it through
// `npm run build:fork`, never install the output of a plain `npm run build`.
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const requested = process.env.BILI_DATA_CHANNEL;

if (requested && requested !== "main") {
    console.error(
        `build:fork: refusing BILI_DATA_CHANNEL=${requested} — a non-main stamp writes an isolated data root ` +
            "and would hide the sessions/blocks of an existing released install. Use plain `npm run build` for dev/test builds.",
    );
    process.exit(1);
}

const npmCli = process.env.npm_execpath;
if (!npmCli) {
    console.error("build:fork: run this through `npm run build:fork` (npm_execpath is not set)");
    process.exit(1);
}

const result = spawnSync(process.execPath, [npmCli, "run", "build"], {
    cwd: root,
    env: { ...process.env, BILI_DATA_CHANNEL: "main" },
    stdio: "inherit",
});
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);

const info = JSON.parse(fs.readFileSync(path.join(root, "dist", "build-info.json"), "utf8"));
if (info.channel !== "main") {
    console.error(`build:fork: built stamp has channel=${String(info.channel)} — expected main; do not install this dist`);
    process.exit(1);
}
console.log(`build:fork: channel=main (compatible with the released data root) commit=${String(info.commit)}`);
