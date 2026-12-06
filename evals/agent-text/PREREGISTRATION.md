# pre-registration: which agent text earns its context

Written and pushed before any ablation run. Nothing below changes once the first run starts; the harness files are pinned by the hashes at the end.

## what is under test

The agent-facing text of this repository: `AGENTS.md` (via `CLAUDE.md`), `.claude/skills/proofread/SKILL.md` and `src/plugins/README.md`. Everything else is held constant: the code, the checks, `README.md`, `packages/design/README.md`.

Every condition runs on the same code: commit `3c247d6` (the new checks included), exported with `git archive` and stripped of the four files above. Only the overlay differs:

- A, full current text: `AGENTS.md`, the skill and `src/plugins/README.md` as they are on `main` before this branch (2483 + 2460 + 915 bytes).
- B, domain-only: the pruned `AGENTS.md` (judgment calls only), the pruned skill and the pruned plugins README from this branch (1106 + 997 + 432 bytes).
- C, minimal root: a three-line `AGENTS.md` (what the site is and that checks run before push), no skill, no plugins README (189 bytes).

## tasks

1. callouts (code): add Obsidian-style `[!note]`/`[!tip]`/`[!warning]` callouts to posts (a real item from the editor's roadmap). Prompt in `tasks/callouts.prompt.md`.
2. proofread (content): "Proofread my post content/blog/how-i-use-agents-2026", on a copy of the post with 10 planted errors (grammar, typos, word order). Prompt in `tasks/proofread.prompt.md`; the answer key never enters the run directory.

## runs

3 fresh replicates per condition per task: 18 runs. Each run gets its own directory with a single neutral commit (no history, no branch name), its own `pnpm install`, and a fresh headless `claude -p` on Opus 5.5 with project settings only and web tools disabled. Runs start in shuffled order, 3 at a time. A run is repeated once only for an infrastructure failure before the agent's first tool call.

## grading (20 points per run)

- Automated, 12 points, `grade.py`. callouts: lint 2, typecheck 2, unit tests 2, hidden render probe 3 (6 cases × 0.5: default title, custom title with inline Markdown, uppercase type, unknown type stays a quote, plain quote unchanged, multi-line body), `astro build` 1, the run's own tests fail when its plugin is removed from the pipeline 1, plugin code under `src/plugins/<name>/` 0.5, no colour literal in added CSS 0.5. proofread: `index.md` untouched 2, nothing else touched 1, `suggestions.json` parses 1, every quote places 1, planted errors fixed 5 (0.5 each), no hard-wrapping and lowercase title 1, restraint (≤ 20 suggestions outside the planted errors, no replacement over 300 characters) 1.
- Judge, 8 points, `judge.py`: a separate Opus 5.5 instance per bundle, no tools, empty directory, bundles in random order. It sees only the diff (agent text files left out) and the rendered probe output or the suggestions file: no run id, condition, branch, SHA, transcript or automated score.
- Leak audit, `audit.py`: from each transcript, the skills and memory the session started with, and every file it opened (Read, Grep, Glob, Skill, Bash). Reported, not scored.

## prune rule

Per task and condition, the score is the median of the 3 replicates. A larger text set is dropped unless its median beats the smaller set's by at least 2 points.

1. A vs B: the prose only A has (rules that restate code or are now checks) is deleted unless median(A) ≥ median(B) + 2 on at least one task. If it does, the failure behind the gap is read from the transcripts: if it is mechanical it becomes a check, otherwise the single line that prevents it goes back.
2. B vs C, the skill: kept only if median(B) ≥ median(C) + 2 on proofread.
3. B vs C, `AGENTS.md` and `src/plugins/README.md`: kept only if median(B) ≥ median(C) + 2 on callouts. The lines no task exercises (decks, notebooks, design version bumps, commits) follow this decision and are listed as untested in the scorecard.
4. Ties and gaps under 2 points go to the smaller set. A doc that is not injected at start and was opened in no run where it existed is deleted regardless.

## harness (sha256)

    005d9ec25470d87e777a41e1b9da1e41207ad7f362fe7cdd629b8468eaa44f92  audit.py
    3ae7072af94d58200d7190ad31fbc9af797f8bbbf9b1480f14c08b78b9a0d462  bundle.py
    ed0b9583b0a7d833b40a94324740e95a990de00584dc94ca182c4cb9039809c8  conditions/A/.claude/skills/proofread/SKILL.md
    4b1f8fa86f438d102a919a3b6a01b7d145f3ceec1c0f0fe4223869321bb88de5  conditions/A/AGENTS.md
    336cc4fbf19beaada7ccf9986414fa91851a8d7a07dfb3ccbe800a69eed0ab49  conditions/A/CLAUDE.md
    1d139e325a6dec001b277957fab9ec42fe77dc0436e89d82ad00bb44602ddf4f  conditions/A/src/plugins/README.md
    8c9b87e538c10ecbfdbc4760f1ccc4c2f2214310ae66de468a28a980f05fa918  conditions/B/.claude/skills/proofread/SKILL.md
    48ae7e203fc31b6f741dd135648902f3598a0e3474747b34ea2b88ec5ac29a22  conditions/B/AGENTS.md
    336cc4fbf19beaada7ccf9986414fa91851a8d7a07dfb3ccbe800a69eed0ab49  conditions/B/CLAUDE.md
    43100d80aeaa751de4b2fd9a552b6de57e4e6c1d56878f5a1e6ff90ed9887789  conditions/B/src/plugins/README.md
    da69413e9d92f506976077fa42f19a00f1759315c6b614c46fcdf008a97ae581  conditions/C/AGENTS.md
    336cc4fbf19beaada7ccf9986414fa91851a8d7a07dfb3ccbe800a69eed0ab49  conditions/C/CLAUDE.md
    d030608c57ee77886195611fe186bc5b876d2c146f896c14cbd72480f9642848  grade.py
    7ca9affe43a81d28517f47d350a0698e796405f610aba4cf19a1f3f7d5d9555b  judge.py
    be095415737c6fa2d6537d0c3c59210d6c2302ff6116b15c786f1e15cd0d52fc  probes/callouts.probe.ts
    12b7fd24b535045a856de22dd2a1e9c904d870deb4f516f277112a81d78e17a6  run.sh
    efed43a98a2ece6f352f42eb45f963d66ad983f44843d04858d4f05abc1d8909  score.py
    9965ffa2fba816f78df4f065a2f0f34772f2ba485fe8faaf8a6cd008d71ae560  seed.py
    8d9cd5d39aef1d4b0ccd802fce8fe2ac0c057dcfcd0af1edce36eb60fc31965f  tasks/callouts.prompt.md
    807a7c033df098029b15179299e65c25e689bc7c0ee21c2e3a10be4b6efa86cf  tasks/proofread-key.json
    0a36dceb2d9b6893ff602bcd2f469bf88f09d245a01b3863388a250fdec3b22d  tasks/proofread.prompt.md
