## Delegating to Hyperburn in T3 Code

The `hyperburn` provider instance (`{{MODEL}}`) runs locally on this machine through Hyperburn; its tokens cost
nothing. When you are inside T3 Code and `orchestrator_capabilities` lists `providerInstanceId: "hyperburn"`:

- Hand it substantial implementation work: more than a few lines, new files, refactors, writing or fixing tests.
  Make one- or two-line edits yourself.
- Call `delegate_task` with `target: { providerInstanceId: "hyperburn", model: "{{MODEL}}" }`,
  `isolation: "shared"`, `mode: "async"`, and `role: "implementation"` (or `"test"`).
- Write the `task` as a self-contained brief for an engineer who has not seen this thread: the goal, the files and
  functions involved, the conventions and constraints to follow, and the exact command that checks the result.
- Run one local Hyperburn `delegate_task` at a time, never several in parallel (the local GPU serves one turn at a
  time and shares one KV prefix cache).
- When it finishes, inspect `git diff` and test results before accepting or telling the user it is done. If it
  falls short, send it back with specific notes. After two rounds, finish the work yourself.
