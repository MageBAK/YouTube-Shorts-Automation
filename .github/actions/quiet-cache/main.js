const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { pathToFileURL } = require("node:url");

const originalStdoutWrite = process.stdout.write.bind(process.stdout);
const transferLine = /^Received \d+ of \d+ \(\d+(?:\.\d+)?%\), \d+(?:\.\d+)? MBs\/sec$/;
let stdoutBuffer = "";

process.stdout.write = function (chunk, encoding, callback) {
  const text = Buffer.isBuffer(chunk) ? chunk.toString("utf8") : String(chunk);
  stdoutBuffer += text;
  let newline;
  while ((newline = stdoutBuffer.indexOf("\n")) !== -1) {
    const line = stdoutBuffer.slice(0, newline).replace(/\r$/, "");
    stdoutBuffer = stdoutBuffer.slice(newline + 1);
    if (!transferLine.test(line)) originalStdoutWrite(line + "\n");
  }
  if (stdoutBuffer.length > 65536) {
    originalStdoutWrite(stdoutBuffer);
    stdoutBuffer = "";
  }
  const done = typeof encoding === "function" ? encoding : callback;
  if (typeof done === "function") done();
  return true;
};

function flushStdout() {
  if (stdoutBuffer && !transferLine.test(stdoutBuffer.trim())) {
    originalStdoutWrite(stdoutBuffer);
  }
  stdoutBuffer = "";
}

function input(name) {
  const value = process.env["INPUT_" + name.toUpperCase()];
  if (!value) throw new Error("Missing required action input: " + name);
  return value.trim();
}

function setOutput(name, value) {
  const outputPath = process.env.GITHUB_OUTPUT;
  if (!outputPath) return;
  fs.appendFileSync(outputPath, name + "=" + value + os.EOL, "utf8");
}

async function loadCacheLibrary() {
  const dependencyRoot = path.join(os.tmpdir(), "quiet-github-cache-node");
  const packageFile = path.join(dependencyRoot, "package.json");
  const cacheModule = path.join(dependencyRoot, "node_modules", "@actions", "cache", "lib", "cache.js");
  const coreModule = path.join(dependencyRoot, "node_modules", "@actions", "core", "lib", "core.js");
  if (!fs.existsSync(cacheModule) || !fs.existsSync(coreModule)) {
    fs.mkdirSync(dependencyRoot, { recursive: true });
    if (!fs.existsSync(packageFile)) {
      fs.writeFileSync(packageFile, JSON.stringify({ name: "quiet-github-cache-client", private: true }), "utf8");
    }
    const install = spawnSync(
      "npm",
      ["install", "--prefix", dependencyRoot, "--silent", "--no-audit", "--no-fund", "@actions/cache@6.3.0"],
      { encoding: "utf8", maxBuffer: 10 * 1024 * 1024 }
    );
    if (install.status !== 0) {
      throw new Error("Could not prepare the GitHub cache client: " + String(install.stderr || install.stdout || "").slice(0, 1500));
    }
  }
  const [cache, core] = await Promise.all([
    import(pathToFileURL(cacheModule).href),
    import(pathToFileURL(coreModule).href),
  ]);
  return { cache, core };
}

async function run() {
  const operation = input("operation").toLowerCase();
  const cachePath = input("path");
  const key = input("key");
  if (operation !== "restore" && operation !== "save") {
    throw new Error("operation must be restore or save.");
  }

  let modules;
  try {
    modules = await loadCacheLibrary();
  } catch (error) {
    if (operation === "restore") setOutput("cache-hit", "false");
    process.stderr.write(
      "[quiet-cache] Cache client unavailable; continuing without cache: "
      + String(error).slice(0, 1000) + os.EOL
    );
    return;
  }
  const { cache, core } = modules;

  if (operation === "restore") {
    try {
      const restoredKey = await cache.restoreCache([cachePath], key);
      setOutput("cache-hit", restoredKey === key ? "true" : "false");
      core.info(restoredKey === key ? "Gemma model cache restored." : "Gemma model cache miss.");
    } catch (error) {
      setOutput("cache-hit", "false");
      core.warning("Gemma model cache restore failed; downloading the model instead: " + String(error).slice(0, 800));
    }
    return;
  }

  if (operation === "save") {
    try {
      await cache.saveCache([cachePath], key);
      core.info("Gemma model cache saved.");
    } catch (error) {
      core.warning("Gemma model cache save failed; this run can continue: " + String(error).slice(0, 800));
    }
    return;
  }
}

run()
  .catch((error) => {
    flushStdout();
    process.stderr.write(String(error && error.stack ? error.stack : error) + os.EOL);
    process.exitCode = 1;
  })
  .finally(flushStdout);
