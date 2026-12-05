# Spec Kit workflow

This repository ships GitHub Spec Kit v1.4.8 with the Codex CLI integration and Python scripts. Start Codex from the repository root on the task branch. Use a separate checkout for concurrent features.

| Change | Workflow |
| --- | --- |
| Small fix with a known outcome | Describe the expected behavior and check in the issue or PR, then run the relevant repository check. |
| Feature or substantial refactor | `$speckit-specify`, `$speckit-plan`, `$speckit-tasks`, `$speckit-implement`, `$speckit-converge`. |
| High-impact change | Add `$speckit-clarify` before planning and `$speckit-analyze` after tasks. Include acceptance tests or evals for the failure modes and document recovery where applicable. |

Check what will be built before planning and what will be tested before coding. Reference existing contracts and decisions rather than copying them. Carry each acceptance criterion into the tasks and link the results to the exact candidate in the PR. Record open decisions and unrun checks. A skills report cannot substitute for executing the required repository checks or obtaining existing approvals.

Spec Kit keeps the active feature in the ignored `.specify/feature.json` file. On another checkout, select the committed feature directory by setting `SPECIFY_FEATURE_DIRECTORY` to its repository-relative path, such as `specs/001-example`, before invoking the skills. Git branch naming follows the repository's normal rules. Versioned workflow files are local development tooling.

For a quick local check from the repository root, run:

```sh
python3 .specify/scripts/python/resolve_template.py spec-template --json
```

On Windows with the Python launcher, `py -3` is equivalent. The CLI is only needed for initialization or maintenance. Review upstream changes on an isolated branch before upgrading. The [upstream release](https://github.com/github/spec-kit/releases/tag/v1.4.8) and [MIT license](../.specify/LICENSE.md) document the bundled code.

## Repository notes

Read [the experiment guide](../README.md) and [preregistration index](../prereg). Link the exact frozen preregistration for confirmatory work. Keep exploratory work and measured results labeled accordingly.
