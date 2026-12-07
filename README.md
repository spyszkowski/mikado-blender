# mikado-blender

Synthetic training data generator for [mikado-judge](https://github.com/spyszkowski/mikado-judge).

Uses Blender's rigid-body physics to simulate Mikado sticks falling into a pile,
renders from above, and auto-exports YOLO-OBB labels.

## How it works

1. Sticks are created as cylinders with coloured tip caps
2. Rigid-body simulation drops them onto a flat surface
3. Camera looks straight down, renders the settled pile
4. Label file is written with the projected OBB of each stick

## Usage

### Google Colab (recommended)

Open `notebooks/generate.ipynb` in Colab and run all cells.
Blender is installed automatically via `apt-get`.

### Local (requires Blender installed)

```bash
blender --background --python scripts/generate.py -- \
    --count 200 \
    --output output/ \
    --config configs/
```

## Configuration

| File | Purpose |
|------|---------|
| `configs/sticks.yaml` | Stick dimensions, colours, counts per class |
| `configs/render.yaml` | Image size, camera, table, physics settings |

## Scale

The camera matches the scale of the real photos. A real 180 mm stick is 1777 px
long in a 4624 px wide photo, so the long image side covers 468 mm; from 500 mm
height that is a field of view of 2 * atan(234 / 500) = 50.2 deg
(`camera.fov_deg`). At the default width of 1280 px a stick is then 492 px long,
like a real photo scaled to the detector input size.

Use the default resolution (`output`, 1280x960) for detector training data: it has
13 times fewer pixels than `--resolution highres` (4624x3472), which took over
4 minutes per image on Colab. The render time at the default resolution has not been
measured yet.

The scale fix is a config value checked by arithmetic; no render was made with it yet.
What is still missing (labels only for visible sticks, before/after pairs with known
movement, colours, pile variety) is listed in [`docs/next_steps.md`](docs/next_steps.md).

## Output

```
output/
├── images/
│   ├── synthetic_00000.png
│   ├── synthetic_00001.png
│   └── ...
└── labels/
    ├── synthetic_00000.txt
    ├── synthetic_00001.txt
    └── ...
```

Label format is identical to mikado-judge YOLO-OBB format:
```
class_id x1 y1 x2 y2 x3 y3 x4 y4   (normalised 0-1)
```

## Integration with mikado-judge

After generating, merge the synthetic images/labels with your real dataset
and re-run `prepare_dataset.py` to rebuild the training split.
