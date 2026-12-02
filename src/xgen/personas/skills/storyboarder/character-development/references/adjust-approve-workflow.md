# Character Adjust → Approve Workflow

## Full workflow diagram

```
character add --id ada --ref base.png
      ↓
character adjust ada --instruction "..." --count 3 --seed 0
      ↓ (generates candidates 0, 1, 2)
review candidates in output/character/ada/candidates/
      ↓ (pick best, e.g. index 1)
character variant approve ada --as v1 --index 1
      ↓
refs/ada__v1__v1.png (committed to refs/)
      ↓
shots use: characters: [ada@v1]
```

## candidates.json sidecar

After `character adjust`, a sidecar file is written:

```
output/character/<char_id>/candidates/candidates.json
```

Contents (example):
```json
{
  "char_id": "ada",
  "instruction": "refine facial features",
  "source": "base",
  "source_ref": "/path/to/refs/ada-base.png",
  "candidates": [
    {"index": 0, "seed": 0, "path": ".../ada_cand_0_seed0.png"},
    {"index": 1, "seed": 100, "path": ".../ada_cand_1_seed100.png"},
    {"index": 2, "seed": 200, "path": ".../ada_cand_2_seed200.png"}
  ]
}
```

The `--index <N>` flag on `variant approve` reads this sidecar to resolve
the candidate path. If you approve by path directly (`--candidate <path>`),
the sidecar is not read.

## Versioning

Each `variant approve` call increments the version number:
- First approve of variant "v1" → `refs/ada__v1__v1.png`
- Second approve of variant "v1" → `refs/ada__v1__v2.png`

The manifest always points to the latest version.

## derive_from lineage

When adjusting from a named variant (`--from v1`), the approved result
automatically records `derived_from: v1` in the manifest. This preserves
the lineage chain for auditing and re-generation.

## Common errors

| Error | Exit code | Recovery |
|---|---|---|
| `E_CHARACTER_UNKNOWN` | 3 | Run `character add --id <id>` first |
| `E_REF_MISSING` | 4 | Add a ref with `character add --ref <path>` |
| `E_CANDIDATE_NOT_FOUND` | 4 | Run `character adjust` first; then approve |
| `E_VARIANT_UNKNOWN` | 3 | Check `character variant list <id>` |

Exit codes from `src/xgen/project/errors.py`:
- E_CHARACTER_UNKNOWN → 3
- E_REF_MISSING → 4
- E_CANDIDATE_NOT_FOUND → 4
- E_VARIANT_UNKNOWN → 3
