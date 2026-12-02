# Security

## API keys and secrets

xgen reads provider API keys from the environment only:

- `OPENROUTER_API_KEY` (infographics)
- `FIREWORKS_API_KEY`, `TOGETHER_API_KEY`, `ATLASCLOUD_API_KEY` (cloud providers)

Each key may also be set with an `XGEN_` prefix. For local use you can put the
keys in a `.env.local` file at the project root; `.gitignore` excludes it and
every other `.env*` file except `.env.example`.

No key, token or credential is stored in this repository. A provider is called
only when its key is set and you use a feature that needs it. xgen sends no
telemetry.

## Network exposure

`xflux serve` binds to `127.0.0.1` by default. `xflux lightbox` binds to
`0.0.0.0` so other devices on your network can reach it; neither server has
authentication. Do not expose them on a public address without a reverse proxy
that adds authentication.

## Reporting a vulnerability

Report a vulnerability privately through GitHub: open the repository's
**Security** tab and choose **Report a vulnerability** (a private security
advisory). Do not open a public issue for a security problem.
