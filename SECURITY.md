# Security policy

## Local server and credentials
- The optional local HTTP API server binds to `127.0.0.1` by default and compares auth tokens with `hmac.compare_digest`.
- API keys such as `OPENROUTER_API_KEY` load from environment variables or a local `.env` file (excluded by `.gitignore`) and are never written to SQLite stores.

## Reporting a vulnerability
Open a private security advisory on GitHub rather than a public issue.
