// Claude Code PreToolUse hook: refuses the git, merge and Cloudflare moves that had to be undone by hand.
// Same file in baggiponte/blog, editor and brag; change all three together.
import { execFileSync } from "node:child_process";

export interface Denial {
  deny: string;
}

export type Verdict = Denial | null;

interface HookInput {
  tool_name: string;
  tool_input: { command?: string; code?: string };
}

type CiState = "green" | "pending" | "red";

// Split a shell line into simple commands and their words; quoting is ignored on purpose,
// because a false refusal only costs a rephrase while a miss costs a rework.
export function commands(line: string): string[][] {
  return line
    .split(/&&|\|\||;|\||\n/)
    .map(part => part.trim().split(/\s+/).filter(Boolean))
    .map(words => words.slice(words.findIndex(word => !/^\w+=/.test(word))))
    .filter(words => words.length > 0);
}

// Drop git's global options so `git -C dir merge` reads as `merge`.
function gitArgs(words: string[]): string[] {
  const args = words.slice(1);
  while (args[0]?.startsWith("-")) {
    args.splice(0, args[0] === "-C" || args[0] === "-c" ? 2 : 1);
  }
  return args;
}

export function checkGit(words: string[]): Verdict {
  if (words[0] !== "git") {
    return null;
  }
  const [sub, ...rest] = gitArgs(words);
  if (sub === "merge" && !rest.some(arg => ["--ff-only", "--abort", "--continue", "--quit"].includes(arg))) {
    return {
      deny: "Luca wants rebase only: never merge into a branch. Use `git rebase origin/main` (or `git merge --ff-only`).",
    };
  }
  if (sub === "pull" && !rest.some(arg => arg === "--rebase" || arg === "--ff-only" || arg === "-r")) {
    return { deny: "Pull with `git pull --rebase` (or `--ff-only`): a plain pull can create a merge commit." };
  }
  if ((sub === "commit" || sub === "push") && rest.includes("--no-verify")) {
    return { deny: "Don't skip the prek hooks with --no-verify: fix what they report." };
  }
  return null;
}

export interface MergeTarget {
  repo: string | null;
  number: string;
}

export function mergeTarget(words: string[]): MergeTarget | null {
  if (words[0] !== "gh") {
    return null;
  }
  if (words[1] === "pr" && words[2] === "merge") {
    const number = words.slice(3).find(word => /^\d+$/.test(word));
    return number ? { repo: null, number } : null;
  }
  const path = words.find(word => /pulls\/\d+\/merge$/.test(word));
  const put = words.some((word, i) => /^(-X|--method)$/.test(word) && /^put$/i.test(words[i + 1] ?? ""));
  const match = path?.match(/repos\/([^/]+\/[^/]+)\/pulls\/(\d+)\/merge$/);
  return match && put ? { repo: match[1], number: match[2] } : null;
}

export function ciVerdict(state: CiState): Verdict {
  if (state === "green") {
    return null;
  }
  return { deny: `CI is ${state} on this PR: merge only once every check run is green.` };
}

// A Worker made through the API is not linked to Workers Builds, and cf then refuses to deploy over it.
export function checkCloudflare(code: string): Verdict {
  if (/workers\/scripts/.test(code) && /["'`](PUT|POST|PATCH)["'`]/.test(code)) {
    return {
      deny: "Create and deploy Workers from the repo (Workers Builds or `pnpm run deploy:worker`), not through the Cloudflare API.",
    };
  }
  return null;
}

const PASSING = new Set(["success", "neutral", "skipped"]);

function gh(args: string[]): string {
  return execFileSync("gh", args, { encoding: "utf8" }).trim();
}

function currentRepo(): string {
  const url = execFileSync("git", ["remote", "get-url", "origin"], { encoding: "utf8" });
  return url
    .replace(/\.git\s*$/, "")
    .split(/[/:]/)
    .slice(-2)
    .join("/");
}

function ciState({ repo, number }: MergeTarget): CiState {
  const slug = repo ?? currentRepo();
  const sha = gh(["api", `repos/${slug}/pulls/${number}`, "--jq", ".head.sha"]);
  const runs: { status: string; conclusion: string | null }[] = JSON.parse(
    gh(["api", `repos/${slug}/commits/${sha}/check-runs?per_page=100`, "--jq", ".check_runs"]),
  );
  if (runs.some(run => run.status !== "completed")) {
    return "pending";
  }
  return runs.length > 0 && runs.every(run => PASSING.has(run.conclusion ?? "")) ? "green" : "red";
}

export function review(input: HookInput, ci: (target: MergeTarget) => CiState): Verdict {
  if (input.tool_input.code !== undefined) {
    return checkCloudflare(input.tool_input.code);
  }
  for (const words of commands(input.tool_input.command ?? "")) {
    const target = mergeTarget(words);
    const verdict = checkGit(words) ?? (target ? ciVerdict(ci(target)) : null);
    if (verdict) {
      return verdict;
    }
  }
  return null;
}

if (import.meta.main) {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) {
    chunks.push(chunk);
  }
  const input: HookInput = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  const verdict = review(input, target => {
    try {
      return ciState(target);
    } catch {
      return "pending";
    }
  });
  if (verdict) {
    process.stdout.write(
      JSON.stringify({
        hookSpecificOutput: {
          hookEventName: "PreToolUse",
          permissionDecision: "deny",
          permissionDecisionReason: verdict.deny,
        },
      }),
    );
  }
}
