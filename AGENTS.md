# positronic-engram — public contributor guide

Public engine library: `engine/src/memeng` (`import memeng`).

Plugin brain access: `positronic-opencode-plugin` exposes `positronic.*` tools + `/positronic:*` slashes globally. Direct `memeng` hacking: `engine/src/memeng` + `positronic-opencode-plugin/src/brains.py`.

```bash
pytest engine/tests/
ruff check engine/src/memeng/ tests/
```

No PII. Henry's deployment lives in `../private-repo` (private, gitignored).

Leak guards: `.github/workflows/ci-gate.yml` runs `ShingWong/sure-ci-gate` on pushes and pull requests (`history: true`), and `.githooks/pre-commit` + `.githooks/pre-push` block private state, databases, `real_mail/`, and raw business documents locally (`git config core.hooksPath .githooks`).
