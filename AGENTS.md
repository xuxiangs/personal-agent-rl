# Project conventions

## Documentation

- Use direct, affirmative statements about behavior, purpose, implementation status, and acceptance evidence.
- Explain each concept through its responsibilities, inputs, outputs, and evaluation.
- State what was measured and how it was checked, with links to code or artifacts.
- Describe concrete acceptance checks and the scope of the available evidence.
- Keep execution, data preparation, verification, and benchmark procedures in .agents/skills/. Keep design, interfaces, and experiments in docs/.
- Maintain paired English and Chinese explanations listed in docs/bilingual-manifest.json. Review both meanings when editing a pair, preserve technical details, and refresh the reviewed hashes together. Run the documentation verification described in the verification skill.
- Use English for source text, prompts, CLI help, raised errors, and tests. Preserve publisher-owned data and required source-format markers; encode non-English parser markers with Unicode escapes.

## Code and verification

- Keep source files free of comments and docstrings. Describe every maintained file in the English docs/FILE_GUIDE.md. Keep functional model prompts, tool schemas, and runtime help.
- Use published public datasets for formal training. Preparation includes source checks, filtering, deduplication, conversion, and environment adapters. Local generators create regression fixtures.
- Prefer published demonstrations for SFT. Sample online RL trajectories with the current policy on public tasks while preserving official splits and scoring.
- Validate external inputs at their boundary. Use established internal data contracts directly, remove duplicate checks, and report invalid inputs instead of silently substituting unrelated values.
- Preserve checks for data integrity, loss masks, sampled-token alignment, policy versions, state isolation, and correct resource placement.
- Treat text as UTF-8 and preserve an existing BOM. Prefer PowerShell 7 on Windows and specify UTF-8 when reading source files.
- Read .agents/skills/verify-personal-agent-rl/SKILL.md before checks and choose behavior tests relevant to the changes.
- Follow .agents/skills/run-personal-agent-rl/SKILL.md for data and model execution.
- Preserve existing workspace changes and use a new version directory for generated data.
