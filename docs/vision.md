# Photo tagging with a local Lemonade vision model (`xflux tag`)

`xflux tag` tags and captions photos with a vision-language model served by a
local [Lemonade](https://github.com/lemonade-sdk/lemonade) server. Lemonade
exposes an OpenAI-compatible `/chat/completions` endpoint; xgen sends each photo
to it and reads back a short JSON reply.

## Local-only guarantee

- The photo goes only to the base URL you configure. The default is
  `http://localhost:13305/api/v1`, a Lemonade server on the same machine. Point
  it at another machine you own with `--base-url` or `XGEN_LEMONADE_BASE_URL`.
  No hosted service is involved and no API key is used.
- What is sent is a downscaled JPEG copy built in memory (long edge
  `--max-edge`, default 1024 px). The original file is opened read-only and is
  never written, moved or re-encoded on disk.
- One request is in flight at a time. Images are processed in the order given.
- Every request has a finite timeout (`XGEN_LEMONADE_TIMEOUT_S`, default 180 s,
  which allows for the model load on the first request).

## Usage

```bash
xflux tag photo1.jpg photo2.jpg
xflux tag *.jpg --labels-file labels.txt --max-edge 768
xflux tag photo.jpg --base-url http://localhost:13305/api/v1 --model Qwen3-VL-4B-Instruct-GGUF
```

`--labels-file` holds one label per line; blank lines and lines starting with
`#` are skipped. With it, the model is asked to choose from the list and any tag
outside the list is dropped.

## Output contract

One JSON object per line on stdout, one line per input path, in input order:

```json
{"path": "photo1.jpg", "tags": ["beach", "sunset"], "caption": "A beach at sunset.", "model": "Qwen3-VL-4B-Instruct-GGUF", "error": null}
{"path": "broken.jpg", "tags": [], "caption": null, "model": "Qwen3-VL-4B-Instruct-GGUF", "error": "cannot read image broken.jpg: ..."}
```

- `tags`: lowercase, trimmed, inner whitespace collapsed, deduplicated in the
  model's order, at most `XGEN_LEMONADE_MAX_TAGS` (default 12).
- `error`: `null` on success, otherwise the failure message. A failed image has
  `tags: []` and `caption: null`; xgen never invents default tags.
- Exit code: `0` when every image succeeded, `1` when any image failed, `2` for
  a usage error (for example an empty labels file).

## Reply parsing

The prompt asks for exactly `{"tags": [...], "caption": "..."}`. A reply wrapped
in a markdown code fence or surrounded by a sentence is accepted. A reply that
still does not parse gets one retry with a stricter instruction; a second bad
reply is reported as an error for that image.

## Python API

```python
from xgen.vision.lemonade import classify_image, LemonadeError

result = classify_image("photo.jpg", labels=["beach", "mountain", "city"])
# {"tags": [...], "caption": "...", "model": "Qwen3-VL-4B-Instruct-GGUF"}
```

`classify_image` raises a `LemonadeError` subclass on failure:
`LemonadeImageError` (unreadable file), `LemonadeHTTPError` (transport, timeout,
non-2xx status, malformed body) or `LemonadeResponseError` (reply not valid JSON
after the retry).

## Configuration

| Env var | Default | Description |
|---|---|---|
| `XGEN_LEMONADE_BASE_URL` | `http://localhost:13305/api/v1` | Lemonade API base URL; `/chat/completions` is appended |
| `XGEN_LEMONADE_MODEL` | `Qwen3-VL-4B-Instruct-GGUF` | Vision model name as Lemonade lists it |
| `XGEN_LEMONADE_TIMEOUT_S` | `180` | Per-request timeout in seconds (must be > 0) |
| `XGEN_LEMONADE_MAX_EDGE` | `1024` | Long edge in px of the copy sent to the model |
| `XGEN_LEMONADE_MAX_TAGS` | `12` | Maximum tags kept per image |
