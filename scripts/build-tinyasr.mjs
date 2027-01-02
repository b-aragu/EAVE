/* global fetch */
import { Buffer } from "node:buffer";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { spawnSync } from "node:child_process";
import console from "node:console";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const TINYASR_REV = "82df8aaa266baacd80f54f80459028dd24e55b31";
const RAW_BASE = `https://raw.githubusercontent.com/dkaraush/tinyasr/${TINYASR_REV}`;

/**
 * Only the Rust crate source files (~700 KB total). The upstream GitHub repo also stores
 * ~1.3 GB of model binaries under `models/`, which we deliberately never clone or fetch here;
 * Eave downloads only the user's selected language packs from Hugging Face at runtime.
 */
const UPSTREAM_FILES = [
  "Cargo.toml",
  "LICENSE",
  "README.md",
  "include/tinyasr.h",
  "include/tinylid.h",
  "src/compat.rs",
  "src/context.rs",
  "src/fbank.rs",
  "src/ffi.rs",
  "src/file.rs",
  "src/kernels.rs",
  "src/lib.rs",
  "src/model.rs",
  "src/no_std_runtime.rs",
  "src/onnx.rs",
  "src/par.rs",
  "src/pool.rs",
  "src/session.rs",
  "src/text.rs",
  "src/tinypar.rs",
  "src/vad.rs",
  "src/zapformer.rs",
  "src/lid/ffi.rs",
  "src/lid/gemm.rs",
  "src/lid/mod.rs",
];

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const engineDir = join(repoRoot, "engine", "tinyasr");
const upstreamDir = join(engineDir, ".upstream");
const binName = process.platform === "win32" ? "eave-tinyasr.exe" : "eave-tinyasr";

function findCargo() {
  const fromPath = spawnSync(process.platform === "win32" ? "where" : "which", ["cargo"], {
    encoding: "utf-8",
  });
  if (fromPath.status === 0 && fromPath.stdout.trim()) {
    return fromPath.stdout.trim().split(/\r?\n/)[0];
  }
  const cargoHome = join(process.env.CARGO_HOME || join(homedir(), ".cargo"), "bin");
  const candidate = join(cargoHome, process.platform === "win32" ? "cargo.exe" : "cargo");
  if (existsSync(candidate)) return candidate;
  throw new Error(
    "Rust cargo binary was not found. Install Rust stable from https://rustup.rs and retry.",
  );
}

async function ensureUpstreamSource() {
  const revFile = join(upstreamDir, ".rev");
  if (
    existsSync(revFile) &&
    existsSync(join(upstreamDir, "Cargo.toml")) &&
    existsSync(join(upstreamDir, "src", "lib.rs"))
  ) {
    return;
  }
  console.log(
    `[build-tinyasr] Fetching pinned TinyASR crate sources (${TINYASR_REV.slice(0, 12)}, ~700 KB)...`,
  );
  rmSync(upstreamDir, { recursive: true, force: true });
  mkdirSync(upstreamDir, { recursive: true });

  await Promise.all(
    UPSTREAM_FILES.map(async (rel) => {
      const dest = join(upstreamDir, ...rel.split("/"));
      mkdirSync(dirname(dest), { recursive: true });
      const res = await fetch(`${RAW_BASE}/${rel}`);
      if (!res.ok) {
        throw new Error(`Failed fetching ${rel} (HTTP ${res.status})`);
      }
      const buf = Buffer.from(await res.arrayBuffer());
      writeFileSync(dest, buf);
    }),
  );
  writeFileSync(revFile, `${TINYASR_REV}\n`);
  console.log(`[build-tinyasr] Fetched ${UPSTREAM_FILES.length} source files cleanly.`);
}

await ensureUpstreamSource();

const cargo = findCargo();
console.log(`[build-tinyasr] Building release sidecar with ${cargo}...`);

const res = spawnSync(
  cargo,
  ["build", "--release", "--manifest-path", join(engineDir, "Cargo.toml")],
  { cwd: engineDir, stdio: "inherit" },
);

if (res.status !== 0) {
  process.exit(res.status ?? 1);
}

const builtBin = join(engineDir, "target", "release", binName);
if (!existsSync(builtBin)) {
  throw new Error(`Expected built binary at ${builtBin}`);
}

const outDir = join(engineDir, "bin");
mkdirSync(outDir, { recursive: true });
const targetBin = join(outDir, binName);
copyFileSync(builtBin, targetBin);
if (process.platform !== "win32") {
  chmodSync(targetBin, 0o755);
}
console.log(`[build-tinyasr] Installed stripped sidecar -> ${targetBin}`);
