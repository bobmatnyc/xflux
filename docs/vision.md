# Photo tagging with a local Lemonade vision model (`xflux tag`)

`xflux tag` tags and captions photos with a vision-language model served by a
[Lemonade](https://github.com/lemonade-sdk/lemonade) server you run, by default
on the same machine. Lemonade exposes an OpenAI-compatible `/chat/completions`
endpoint; xgen sends each photo to it and reads back a short JSON reply.

## Where photos are sent

- Each photo is sent over HTTP to the base URL you configure, and to no other
  host. You control that URL with `--base-url` or `XGEN_LEMONADE_BASE_URL`.
- The default is `http://localhost:13305/api/v1`, a Lemonade server on the same
  machine. With the default, photos do not leave the machine.
- xgen does not check that the URL names a local host. If you set it to another
  machine or to a remote service, the photo is sent there. A plain `http://`
  URL to another machine sends the photo unencrypted over the network.
- xgen sends no API key or other credential with the request.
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
outside the list is dropped. If that drops every tag, the image is reported as
an error naming the rejected tags (see "Reply parsing"); it is never returned
as a result with no tags.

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
- A line with `"error": null` always has at least one tag and a non-empty
  caption. `tags: []` therefore always means failure, and a cache can key on
  `error` alone.
- Exit code: `0` when every image succeeded, `1` when any image failed, `2` for
  a usage error (for example an empty labels file).

## Reply parsing

The prompt asks for exactly `{"tags": [...], "caption": "..."}`. A reply wrapped
in a markdown code fence or surrounded by a sentence is accepted.

A reply is invalid when any of these hold:

- it does not parse as that JSON object;
- `caption` is empty;
- `tags` holds no non-empty tag;
- with `--labels-file`, every tag falls outside the label list.

An invalid reply gets one retry with a stricter instruction. A second invalid
reply is reported as an error for that image, and the exit code is `1`. For the
label case the error names the rejected tags, for example
`every tag is outside the label list: beaches, mountains`. xgen raises an error
here instead of returning an empty result, so a cache never records an image
as tagged when it has no tags.

## Python API

```python
from xgen.vision.lemonade import classify_image, LemonadeError

result = classify_image("photo.jpg", labels=["beach", "mountain", "city"])
# {"tags": [...], "caption": "...", "model": "Qwen3-VL-4B-Instruct-GGUF"}
```

`classify_image` raises a `LemonadeError` subclass on failure:
`LemonadeImageError` (unreadable file), `LemonadeHTTPError` (transport, timeout,
non-2xx status, malformed body) or `LemonadeResponseError` (invalid reply after
the retry, as defined under "Reply parsing"). A returned result always has at
least one tag and a non-empty caption.

## Configuration

| Env var | Default | Description |
|---|---|---|
| `XGEN_LEMONADE_BASE_URL` | `http://localhost:13305/api/v1` | Lemonade API base URL; `/chat/completions` is appended |
| `XGEN_LEMONADE_MODEL` | `Qwen3-VL-4B-Instruct-GGUF` | Vision model name as Lemonade lists it |
| `XGEN_LEMONADE_TIMEOUT_S` | `180` | Per-request timeout in seconds (must be > 0) |
| `XGEN_LEMONADE_MAX_EDGE` | `1024` | Long edge in px of the copy sent to the model |
| `XGEN_LEMONADE_MAX_TAGS` | `12` | Maximum tags kept per image |
