---
name: Color Grading
description: >
  Post-processing colour grade and analogue film emulation vocabulary mapped to
  --color-grade and --film-stock flags. Covers all nine ColorGrade values and
  six FilmStock values with their canonical prompt phrases and usage recipes.
---

# Color Grading

## When to use

When the tonal and chromatic character of the image matters — cinematic blockbuster
grade, vintage film grain, bleached matte, or rich monochrome. Use `--color-grade`
for a post-processing look and `--film-stock` for analogue emulation. Both flags
inject deterministic vocabulary into the prompt; they can be combined.

## Core technique

**Flags:**
- `--color-grade <VALUE>` — post-processing grade look
- `--film-stock <VALUE>` — analogue film emulation

Both map to canonical prompt phrases. They can be used together (e.g. grade for
overall tone, film stock for grain character).

### ColorGrade vocabulary table

| CLI value | Prompt phrase injected | Character | Typical use |
|---|---|---|---|
| `teal_orange` | `teal and orange color grade, filmic blockbuster grade` | Warm skin tones against cool shadows | Cinematic portrait, action |
| `faded_matte` | `faded matte, lifted blacks, desaturated, soft tonal grade` | Lo-fi, indie film look | Street, documentary |
| `cross_processed` | `cross-processed, split toning, warm highlights cool shadows, cross-process aesthetic` | Edgy, high-fashion | Editorial, experimental |
| `sepia` | `sepia tone, warm amber, vintage monochrome` | Nostalgic, archival | Heritage, antique subjects |
| `black_and_white` | `black and white, monochrome, classic greyscale` | Timeless, contrast-driven | Portrait, architecture, fine art |
| `warm` | `warm 3200K color grade, amber cast, golden tones` | Cosy, inviting | Interior, lifestyle |
| `cool` | `cool 8000K, steel blue cast, cold tonal quality` | Clinical, dramatic, winter | Thriller, winter landscape |
| `desaturated` | `desaturated palette, near-monochrome, faded colour` | Subdued, melancholic | Documentary, war, grief |
| `vibrant` | `highly saturated, vivid colour, punchy grade` | Commercial, tropical, celebratory | Product, travel, advertising |

### FilmStock vocabulary table

| CLI value | Prompt phrase injected | Character |
|---|---|---|
| `kodak_portra_400` | `Kodak Portra 400 film grain, subtle colour shift, organic tones` | Warm, flattering skin tones; slight colour cast |
| `fujifilm_velvia` | `Fujifilm Velvia, vivid saturated colours, high contrast slide film` | Hyper-saturated landscapes, punchy greens |
| `kodak_tri_x` | `Kodak Tri-X 400, classic black and white film grain, high contrast` | Gritty BW street and documentary |
| `ilford_hp5` | `Ilford HP5, fine black and white grain, wide exposure latitude` | Smooth tonal BW, fine grain |
| `kodachrome` | `Kodachrome, warm reds, rich saturation, classic Kodachrome palette` | 1960–70s colour nostalgia |
| `ektachrome` | `Ektachrome, cool blues, sharp grain, reversal film look` | Scientific, reportage, cool slide film |

## Quick examples

```bash
# Blockbuster teal-orange — cinematic portrait
xflux image "woman on a rooftop at dusk, city behind her, leather jacket" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --shot-size MCU \
  --aperture f_2 \
  --color-grade teal_orange \
  --width 1152 --height 1536 \
  --seed 42

# Kodak Portra — warm film portrait
xflux image "couple in a sun-drenched garden, soft afternoon light" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --natural-light golden_hour_frontfill \
  --film-stock kodak_portra_400 \
  --width 1536 --height 1024 \
  --seed 7

# Black and white street — classic BW with film grain
xflux image "jazz musician playing saxophone in a doorway, rain falling outside" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --color-grade black_and_white \
  --film-stock kodak_tri_x \
  --lighting-style low_key \
  --width 1152 --height 1536 \
  --seed 100

# Faded matte — lo-fi indie documentary
xflux image "market stalls in morning fog, vendors setting up, quiet moment" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --shot-size WS \
  --natural-light overcast \
  --color-grade faded_matte \
  --width 1920 --height 1080

# Velvia landscape — hyper-saturated wilderness
xflux image "autumn forest trail, maples at peak colour, dappled sunlight" \
  --model dev \
  --steps 25 --guidance 3.5 \
  --natural-light golden_hour_frontfill \
  --film-stock fujifilm_velvia \
  --width 1920 --height 1080 \
  --seed 55

# Cross-processed editorial — high fashion, edgy
xflux image "model in avant-garde outfit, stark white studio, hard shadows" \
  --model dev \
  --steps 25 --guidance 4.0 \
  --lighting-style split \
  --color-grade cross_processed \
  --width 1152 --height 1536

# Sepia vintage — archival nostalgia
xflux image "old typewriter on a wooden desk, leather journal, candle light" \
  --model dev \
  --steps 20 --guidance 3.5 \
  --natural-light window_soft \
  --color-grade sepia \
  --seed 33
```

## Combining grade + film stock

Use `--color-grade` for the overall tonal look and `--film-stock` for grain and
colour-response character. They can coexist:

```bash
# Golden-hour portrait with Portra grain and warm grade
xflux image "surfer on the beach at sunset, silhouette" \
  --preset photographer-golden-hour \
  --color-grade warm \
  --film-stock kodak_portra_400 \
  --seed 9
```

## Equivalent prompt-text approach

If you prefer not to use flags, add the phrase text directly to the prompt:

| Instead of flag | Add to prompt |
|---|---|
| `--color-grade teal_orange` | `"..., teal and orange color grade, filmic blockbuster grade"` |
| `--film-stock kodak_portra_400` | `"..., Kodak Portra 400 film grain, subtle colour shift, organic tones"` |
| `--color-grade black_and_white` | `"..., black and white, monochrome, classic greyscale"` |

## Source-verified commands

- `--color-grade` — `src/xgen/cli.py` (image command; values: `teal_orange faded_matte cross_processed sepia black_and_white warm cool desaturated vibrant`)
- `--film-stock` — `src/xgen/cli.py` (image command; values: `kodak_portra_400 fujifilm_velvia kodak_tri_x ilford_hp5 kodachrome ektachrome`)
- `--exposure-style` — `src/xgen/cli.py` (image command; values: `high_key low_key overexposed_film underexposed_noir high_contrast_editorial soft_matte hdr silhouette`)
- Enum definitions: `src/xgen/controls/_enums.py` classes `ColorGrade`, `FilmStock`
