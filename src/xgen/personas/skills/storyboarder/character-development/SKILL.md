---
name: Character Development
description: >
  Build and iterate on a character's visual identity using the adjust →
  review → variant approve workflow. Covers character add, adjust (candidate
  generation via qwen-edit), and variant approve (promote to refs/).
---

# Character Development

## When to use

Characters need locked reference images before shots can render consistently.
The workflow is: declare the character → generate candidate edits from a
base ref → review → approve the best candidate as a versioned variant ref.

This skill covers the `project character` sub-commands, including
the full variant lifecycle (adjust → approve → iterate).

## Step 1 — Declare the character

```bash
# Add a character with a starting reference image
xgen project character add \
  --id ada \
  --name "Ada Chen" \
  --description "30s, short black hair with undercut, cyberpunk setting" \
  --ref refs/ada-base.png \
  --seed 777

# Check it landed correctly
xgen project character show ada --json
```

Flags:
- `--id <id>` — slug-safe, unique, stable (used in shot.characters)
- `--name <name>` — display name for prompts
- `--description <desc>` — identity tokens appended to every shot prompt
- `--ref <path>` — starting reference image (repeatable); first is primary anchor
- `--seed <n>` — locks the identity seed for reproducibility

## Step 2 — Generate candidates (adjust)

`character adjust` generates N candidate variants from the base ref using
`qwen-edit`. Review these candidates and promote the best.

```bash
# Generate 3 candidates with the default base instruction
xgen project character adjust ada \
  --instruction "refine the facial features, sharpen the eyes, clean up the hair" \
  --count 3 \
  --seed 0

# See the candidates in output/character/ada/candidates/
# and the sidecar candidates.json for index-to-path mapping
```

Candidates are written to `output/character/<char_id>/candidates/` with a
`candidates.json` sidecar. Each candidate is assigned an index (0, 1, 2…).

## Step 3 — Approve the best candidate

After reviewing, promote the chosen candidate to `refs/` as a versioned ref:

```bash
# Approve candidate at index 1 as variant "v1"
xgen project character variant approve ada \
  --as v1 \
  --index 1

# Or approve a specific file path
xgen project character variant approve ada \
  --as v1 \
  --candidate output/character/ada/candidates/ada_cand_1_seed100.png
```

This copies the candidate to `refs/ada__v1__v1.png` and records it in the
manifest. The variant is now available for shots as `ada@v1`.

## Step 4 — Verify

```bash
# List all variants on a character
xgen project character variant list ada --json

# Check the full character record
xgen project character show ada --json
```

## Iterate from a variant

To refine further, adjust from an existing variant (not the base ref):

```bash
xgen project character adjust ada \
  --instruction "add a light cyberpunk glow to the eyes" \
  --from v1 \
  --count 3 --seed 200

xgen project character variant approve ada \
  --as v1-glow \
  --index 0
```

## References

- [Adjust and approve workflow](references/adjust-approve-workflow.md)

## Source-verified commands

- `xgen project character add --id <id>` — `src/xgen/project/cli.py` line 333
- `xgen project character adjust <id> --instruction "..." --count <n> --seed <n>`
  — `src/xgen/project/cli.py` line 1139
- `xgen project character variant approve <id> --as <variant_id> --index <N>`
  — `src/xgen/project/cli.py` line 880
- `--from` flag on adjust — `src/xgen/project/cli.py` line 1149 (`from_source`)
- `xgen project character variant list <id>` — `src/xgen/project/cli.py` line 723
