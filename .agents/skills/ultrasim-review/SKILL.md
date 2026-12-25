---
name: ultrasim-review
description: Review a change to UltraSim against the project's naming conventions, glossary, code standards, testing rules and design rules, and report each violation with its rule. Use before you send a change, and when the request is to review a diff, a branch or a pull request, even when it only says "check this".
---

# Review a change

The review is read-only. It reports findings; it edits nothing unless the request asks for the fix.
It runs two commands only, `git diff` and `scripts/lint.sh`. It runs no test, no `uv` command, no
install and no build; whether the tests ran is the author's statement, not the review's work.
Where the agent can start a subagent, the review runs in one that has not seen the work, with the
diff and this file as its whole brief.

## Steps

1. Take the diff: `git diff $(git merge-base HEAD main)` unless the request names another base.
   Stop when it is empty.
2. Run `scripts/lint.sh`. Report its findings as they are. A rule that the lint checks is not
   reviewed again by reading.
3. Read the documents that the diff calls for, from the table below. Read each one whole; do not
   review from memory of it.
4. Read each changed hunk against those documents.
5. Report.

## Which documents a diff calls for

| The diff | Read |
| --- | --- |
| adds or renames an identifier, a file, a key, a flag or a column | [naming conventions](../../docs/naming-conventions.md) |
| adds prose anywhere: a comment, a docstring, a message, a document | [glossary](../../docs/glossary.md), [code standards](../../docs/code-standards.md) |
| reads an input or raises an error | [code standards](../../docs/code-standards.md) |
| adds or changes a test | [testing](../../docs/testing.md) |
| adds a model term, an input, a flag, an entry, an adapter or a fallback | [design rules](../../docs/design-rules.md) and the `AGENTS.md` of the changed directory, where one exists |
| states a fidelity, a time or a speedup | [fidelity and performance](../../docs/fidelity-and-performance.md) |
| changes `AGENTS.md` or a file under `.agents/` | [editing agent instructions](../../docs/editing-agent-instructions.md) |
| any diff | the Invariants of [AGENTS.md](../../../AGENTS.md) |

## What is a finding

- A finding is a line the diff adds or changes that breaks a rule a document states. Quote the
  rule; a preference that no document states is not a finding.
- An existing name the diff does not touch is a finding only when it breaks a hard rule of the
  naming conventions.
- A name the naming conventions list as never renamed is not a finding.
- A project term used with a meaning other than its glossary row is a finding. A new concept with
  no row is a finding: the change adds the row.

## Report

One line a finding, grouped by file, most severe first:

```text
<path>:<line>  <the offending text>
  rule: <document> — "<the rule, quoted>"
  fix:  <the replacement>
```

Close with the lint's result, the documents read and one verdict: `Ship` when the lint passes and
there is no finding; otherwise `Do not ship`, with the findings that block it.
