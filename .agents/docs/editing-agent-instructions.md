# Editing Agent Instructions

> Read this before modifying `AGENTS.md` or any document it links to.

## What an agent document holds

- An agent document, `AGENTS.md` or any document or skill it links, holds rules only: a rule
  stays true as the system grows. A supported scope, a current mechanism or a current limitation
  is not a rule; it goes to the description of the system or to the user docs.
- They carry no date or attribution, and no result: a measured value, a speedup, an
  error or a cell's number lives in the issue that measured it. A threshold a rule sets (`≤ 1 %`)
  is part of the rule.
- A document or skill released with the public tree stands on that tree alone: it cites only
  source paths and symbols the public tree ships, and states each design rule in its own
  sentence.
- A change to the code a document or skill describes updates it in the same branch.
- A skill is a task with its own trigger; rules and descriptions are documents under
  `.agents/docs/`.

## Token Budget Mindset

`AGENTS.md` loads on every agent request; domain documents load on entry to a relevant area.
When a file exceeds its budget (200 lines for an `AGENTS.md`, 300 lines for a document under
`.agents/docs/`), split or prune — do not compress prose to fit.

## When NOT to Add Content

Before writing a new rule, ask whether it is actually needed:

- **Agents already do it.** Test with a prompt first. If the agent behaves correctly without the rule, don't add it.
- **One-off incident.** Prefer a code-level fix (lint rule, CI check, test assertion) over a new doc rule.
- **Unchecked paths.** A path in prose goes stale. Write it as a link, which the lint checks, or as a "search for X" pattern.
- **Upstream docs.** Don't reproduce pytest, ruff, or other tool docs — link to them.
- **Contradicts an existing rule.** Search all linked documents before adding. If two rules conflict, consolidate into one.
- **Project words in a general skill.** A skill or guide that lives outside the repository (a user-level
  skill, a shared workflow) NEVER carries a project's names, ticket ids, metrics, file paths, or domain
  knowledge — not even as an example. State the lesson in general terms; the project's own record
  (its plan, its tickets) is where the specific case lives.

If any of the above apply, **do not add the content**.

## Where Content Belongs

The goal is a lean `AGENTS.md` plus rich domain documents that teach agents what they can't learn from the code alone.

| Scope                                                                                            | File         |
| ------------------------------------------------------------------------------------------------ | ------------ |
| Project-wide invariants (contribution policy, env setup, test/lint commands, commit conventions) | `AGENTS.md`  |
| Area-specific knowledge (model patterns, format details, deprecation timelines)                  | Domain document |
| Rules of one code directory                                                                      | The `AGENTS.md` of that directory |

**Rules of thumb:**

- If it only matters for one area, put it in a domain document.
- If it matters for all areas, consider `AGENTS.md` — but first verify agents don't already do it.
- Create a new domain document when you have 5 or more non-obvious instructions sharing a coherent scope.

## What Makes a Good Domain Document

Add what agents can't infer from the code or public docs: project-specific
conventions that differ from standard patterns, correct approaches that require
cross-file context, and fixes for repeated mistakes.
Each entry should be short, specific, and actionable — e.g., which files to
touch, what order to change them in, and which tests to run.

## Keeping Docs Lean

- Every addition should trigger review of surrounding content for stale or redundant items.
- Refer to existing files (e.g., "follow the PR template") instead of restating their content — keep a single source of truth.
- Prefer examples over explanations — a 3-line snippet beats a paragraph of prose.
- Merge related bullets into one principle instead of listing variants.
- Write a path as a link, or as `search for X`; never as plain text.

## Anti-Patterns

| Pattern                   | Problem                                                                 |
| ------------------------- | ----------------------------------------------------------------------- |
| Reactive accumulation     | Adding a rule per incident without pruning leads to bloat               |
| Copy-paste between documents | Duplicated content drifts apart; keep in one place, link from the other |
| Imperative walls          | Long DO NOT lists that agents skim past; consolidate into principles    |
| Config snapshots          | Show the command to get the value, not the value itself                 |
| Project leakage           | A general skill quoting one project's names or numbers; it ages and misleads every other project |

## Change Checklist

Before submitting changes to any agent instruction file:

- [ ] **Non-obvious?** Would an agent do the wrong thing without this rule?
- [ ] **No conflicts?** Searched all linked documents for contradictions?
- [ ] **Right file?** Project-wide goes in `AGENTS.md`, area-specific in a domain document, one directory's rules in its `AGENTS.md`?
- [ ] **Offset the addition?** Removed or consolidated something to compensate?
- [ ] **No unchecked paths?** Every path is a link or a "search for X" pattern?
- [ ] **General stays general?** A skill outside the repository names no project, ticket, metric or path?
- [ ] **Tested?** Verified that an agent actually follows the new instruction?

## Acknowledgements

This document is adapted from the [vLLM project](https://github.com/vllm-project/vllm)'s [`editing-agent-instructions.md`](https://github.com/vllm-project/vllm/blob/main/docs/contributing/editing-agent-instructions.md).

