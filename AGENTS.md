# Repository instructions

## Spec-driven delivery

Use the smallest workflow that makes the outcome verifiable.

- **Small fix or cleanup.** Record the expected behavior and verification in the issue or PR. Run the relevant existing checks.
- **Feature or substantial refactor.** Use the repository's Spec Kit Codex skills to define acceptance criteria, plan the change, and derive implementation tasks. Review the spec against existing contracts. Link the spec and observed checks in the PR.
- **High-impact change.** For authorization, tenant or customer data, money, migrations, external writes, and model decisions, clarify ambiguity and analyze the plan before implementation. Include measurable acceptance criteria, failure cases, recovery where applicable, and the relevant integration or evaluation results. Existing approval and release rules apply.

See [Spec Kit workflow](docs/SPEC-KIT.md).
