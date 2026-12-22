#!/usr/bin/env bash
# Pipeline contract: `npm test` tests the images the build step of the
# reusable workflow built, and builds none of its own.
#
# No npm script named `test` or `test:*`, no pre or post script of one and no
# script one of them calls with `npm run` builds an image. A second build
# resolves the parent images again; when a parent was published in between, the
# cache misses and the whole image is built a second time. A runner that a test
# script hands no image builds one itself, and the test jobs of the pipeline
# together run every suite.
#
# Usage: tests/pipeline-contract.sh [PROJECT_DIRECTORY]

set -uo pipefail
cd "${1:-$(dirname "$0")/..}" || exit 1

PASS=0
FAIL=0
declare -a FAILED_NAMES

_pass() { PASS=$((PASS + 1)); echo "  PASS  $1"; }
_fail() { FAIL=$((FAIL + 1)); FAILED_NAMES+=("$1"); echo "  FAIL  $1: $2"; }

echo "==> Pipeline contract: the tests build no image"

# every test script and every script it reaches, one per line as `name<TAB>command`
if REACHED=$(node -e '
const scripts = require(process.cwd() + "/package.json").scripts || {};
const seen = new Set();
const walk = (name) => {
  if (seen.has(name) || !(name in scripts)) return;
  seen.add(name);
  walk("pre" + name);
  walk("post" + name);
  const calls = /npm(?:\s+--?[\w-]+(?:[ =]\S+)?)*\s+(?:run(?:-script)?\s+([\w:.-]+)|(test|t|start|stop|restart)\b)/g;
  for (const match of scripts[name].matchAll(calls)) walk(match[1] || (match[2] === "t" ? "test" : match[2]));
};
for (const name of Object.keys(scripts)) if (name === "test" || name.startsWith("test:")) walk(name);
for (const name of seen) console.log(name + "\t" + scripts[name]);
' 2>&1); then
    BUILDS=$(echo "${REACHED}" | grep -E 'docker[ -]compose (.* )?(build|up .*--build|run .*--build)|docker (buildx |image )?build|buildx bake' | cut -f1 | tr '\n' ' ')
    if [[ -z "${REACHED}" ]]; then
        _fail "test_reads_built_image" "package.json has no test script"
    elif [[ -n "${BUILDS// /}" ]]; then
        _fail "test_reads_built_image" "the tests build the image in: ${BUILDS}"
    else
        _pass "test_reads_built_image"
    fi
else
    _fail "test_reads_built_image" "package.json cannot be read: ${REACHED}"
fi

# a test script that names the image under test gives it to each runner it calls
# that would otherwise build the image itself, as tests/run-runtime.sh does; such
# a runner builds app only inside a branch, its other builds name their services
# or clear COMPOSE_PROFILES, so the profile build cannot build app over the image
if OWN_BUILDS=$(node -e '
const fs = require("fs");
const scripts = require(process.cwd() + "/package.json").scripts || {};
const runner = /^((?:\w+=\S+\s+)*)bash\s+(tests\/[\w.\/-]+\.sh)\s*(.*)$/;
const source = (file) => fs.existsSync(file) ? fs.readFileSync(file, "utf8") : "";
const builds = (file) => /docker compose\s.*\bbuild\b.*\bapp\b/.test(source(file));
const given = (call) => /\bE2E_IMAGE=\S/.test(call[1]) || call[3].split(/\s+/).some((word) => word.includes("/") && !word.endsWith(".py"));
const stray = (file) => source(file).split("\n").filter((line) => /^\s*(COMPOSE_PROFILES=\s+)?docker compose\s.*\sbuild\b/.test(line)).filter((line) => {
  const services = line.replace(/^.*\sbuild\b/, "").trim().split(/\s+/).filter((word) => word && !word.startsWith("-"));
  if (services.includes("app")) return !/^\s+/.test(line);
  return services.length === 0 && !/^\s*COMPOSE_PROFILES=\s/.test(line);
});
for (const [name, command] of Object.entries(scripts)) {
  if (name !== "test" && !name.startsWith("test:")) continue;
  const calls = command.split(/&&|\|\||;/).map((part) => part.trim().match(runner)).filter(Boolean);
  if (!calls.some(given)) continue;
  for (const call of calls) {
    if (!given(call) && builds(call[2])) console.log(name + ": " + call[2]);
    else if (given(call)) for (const line of stray(call[2])) console.log(name + ": " + call[2] + " runs «" + line.trim() + "»");
  }
}
' 2>&1); then
    if [[ -n "${OWN_BUILDS}" ]]; then
        _fail "runners_test_the_named_image" "a script names the image under test, but a runner can build its own: ${OWN_BUILDS//$'\n'/, }"
    else
        _pass "runners_test_the_named_image"
    fi
else
    _fail "runners_test_the_named_image" "package.json cannot be read: ${OWN_BUILDS}"
fi

# the test jobs of .github/workflows/docker.yml are npm scripts and together run
# the contracts, every e2e test file and the per-user homes; a script split into
# :long and :rest runs the same files with complementary -k selections
if UNCOVERED=$(node -e '
const fs = require("fs");
const scripts = require(process.cwd() + "/package.json").scripts || {};
const line = fs.readFileSync(".github/workflows/docker.yml", "utf8").match(/^\s*test-jobs:\s*\x27(.*)\x27\s*$/m);
if (!line) { console.log(".github/workflows/docker.yml sets no test-jobs"); process.exit(0); }
const named = [];
for (const job of JSON.parse(line[1])) {
  const match = job.match(/^npm run ([\w:.-]+)$/);
  if (match && match[1] in scripts) named.push(match[1]);
  else console.log(job + " is no npm script of package.json");
}
for (const base of new Set(named.filter((name) => /:(long|rest)$/.test(name)).map((name) => name.replace(/:(long|rest)$/, "")))) {
  const long = (scripts[base + ":long"] || "").match(/^(.*) -k "(.+)"$/);
  if (!long || long[1] !== scripts[base] || !named.includes(base + ":long") || !named.includes(base + ":rest")
      || scripts[base + ":rest"] !== long[1] + " -k \"not (" + long[2] + ")\"")
    console.log(base + ":long and " + base + ":rest do not split " + base + " into complementary parts");
}
const reached = named.map((name) => scripts[name]).join("\n");
for (const file of fs.readdirSync("tests/e2e").filter((name) => /^test_\w+\.py$/.test(name)))
  if (!reached.includes(file)) console.log(file + " runs in no test job");
for (const whole of ["test:contracts", "test:homes:image"]) if (!named.includes(whole)) console.log(whole + " runs in no test job");
' 2>&1); then
    if [[ -n "${UNCOVERED}" ]]; then
        _fail "test_jobs_cover_every_suite" "${UNCOVERED//$'\n'/; }"
    else
        _pass "test_jobs_cover_every_suite"
    fi
else
    _fail "test_jobs_cover_every_suite" "package.json or .github/workflows/docker.yml cannot be read: ${UNCOVERED}"
fi

echo ""
echo "==> Pipeline contract results: ${PASS} passed, ${FAIL} failed"
if [[ ${FAIL} -gt 0 ]]; then
    echo "==> Failed contracts: ${FAILED_NAMES[*]}"
    exit 1
fi
