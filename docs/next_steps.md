# Next steps

What is left for the generator after the scale fix, and why. Numbers are measured on the real
photos of `mikado-judge` unless marked otherwise.

## Done so far

- **Scale.** `camera.fov_deg` is 50.2: the longer image side covers 468 mm of table, as in
  the real photos (a 180 mm stick is 1777 px long in a 4624 px wide photo). At the default
  1280 px width a stick is 492 px long, the same as a real photo scaled to the detector input.
- **Config.** Keys that `generate.py` never read were removed.
- **Use the default resolution for detector training data.** One 4624x3472 render took
  4 min 10 s on the Colab GPU (render 1:28, "synchronization" 2:37); only 5 of 200 requested
  images were produced. The detector trains at 1280 px, so 1280x960 renders are enough.

None of the code changes below has been made yet. No Blender was available where the scale
fix was done; the fix is a config value checked by arithmetic, not by a render.

## 1. Labels only for sticks that can be seen

Today every stick gets a full-length label, even when it is buried. The real labels contain
visible sticks only.

- Compute, for every stick, the fraction of its centre line that the camera sees: a point is
  hidden if the ray from the camera to it passes inside another stick before reaching it.
  This is pure geometry on the settled poses; put it in a module that does not import `bpy`
  (`scripts/pile_geometry.py`) and test it with pytest (crossing sticks with known order,
  parallel neighbours, a stick fully under another).
- Write a label only above `labels.min_visible_fraction` (start with 0.25).
- Label thickness from `label_thickness_mm: 2.84` times the pixel scale (the real labels are
  28 px wide at 9.87 px/mm). Today the thickness is the rendered stick width.
- Write `meta/<name>.json` next to each image: pixel scale, and per stick the class, both
  end points in pixels, the visible fraction and its line number in the label file.

## 2. Before/after pairs with known movement (`--pairs N`)

The judge decides whether a stick other than the one taken has moved. There is no ground
truth for this anywhere; real recordings cannot give it at 0.1 mm. This is the most valuable
thing the generator can produce.

Per pair: settle a pile and render BEFORE. Choose the target among fully visible sticks
(nothing lies on them) and remove it. With probability 0.5 move one or two other sticks
(visible fraction >= 0.3) by a known rigid motion in the table plane. Apply a small camera
jitter. Change the Cycles noise seed. Render AFTER.

- Motion kinds: `lateral` (sideways), `pivot` (rotation about one end; size = travel of the
  other end), `axial` (slide along its own axis). Size log-uniform in 0.05-6 mm: the judge
  must also handle movements larger than a stick is wide (3 mm).
- Pair kinds, not only "one taken, maybe one moved": one taken and nothing else (legal);
  one taken and one or two moved; nothing taken and one moved (turn not finished); nothing
  taken and nothing moved; two taken; one taken from a touching pair while the neighbour
  slides into its place; both sticks of a touching pair taken.
- Keep the same pile and seed across a sweep of movement sizes, so that detection can be
  compared size by size on the same scene. Split evaluation sets by pile, not by pair.
- Camera jitter between the two renders: translation within +-1 mm and roll within
  +-0.05 deg by default. The real recordings are hand-held: the image shifts by 0.4-10 px at
  2 px/mm between the two stills of a turn. A true 3D jitter also produces the parallax of
  sticks that lie on top of others.
- Use saturated table colours only (default: the green cloth). The judge separates sticks
  from the mat by colour.
- Limit to state in the README: sticks that rested on the target would fall in reality; here
  they stay. Do not re-simulate; exact ground truth matters more.

Output layout (an interface to `mikado-judge/scripts/evaluate_judge.py`, keep it exactly):

```
<output>/pairs.csv
<output>/images/pair_00000_before.png   pair_00000_after.png
<output>/labels/pair_00000_before.txt   pair_00000_after.txt      (YOLO-OBB, class = colour id)
<output>/meta/pair_00000.json
```

`pairs.csv` header:
`before_image,after_image,expected_fault,target_class,moved_count,max_move_mm,kinds`
Paths are relative to the folder of the CSV, `expected_fault` is 0 or 1, `kinds` are joined
by `+` and empty when nothing moved.

`meta/pair_XXXXX.json`: `px_per_mm`, `image_size`, `camera_shift_px` (shift of the table
centre between the frames), `camera_roll_deg`, and `sticks`: a list of
`{id, class, role: "target"|"moved"|"static", visible_fraction, before: {p1, p2},
after: {p1, p2} | null, label_index_before, label_index_after, move: {kind, mm} | null}`
with end points in pixels of the respective frame.

Added after an independent review of the plan (do these with the pairs, not later):
- Also store the exact world pose of every stick before and after, and the camera matrix
  and pose of both frames. Image-space numbers alone cannot separate stick motion from camera
  motion when the camera rolls or tilts.
- Render an object-index pass (which stick each pixel shows) and a depth pass for both
  frames. From them: the visible intervals along each stick, not only one visible fraction.
  A stick that is visible only near its pivot tells nothing about its far end.
- `max_move_mm` and `kinds` describe a turn. Store the movement per stick as well, so that
  the judge can be scored on naming the right stick, not only on the verdict.
- Besides exact commanded movements, make a second, smaller set in which the pile is
  re-simulated after the target is removed. Commanded nudges can push a stick through its
  neighbours; the re-simulated set shows what real faults look like, with ground truth from
  the pose difference.

## 3. Pile variety

Always 19-41 sticks dropped inside a 25 mm zone. The real photos show 1-16 sticks spread over
the mat, and a game goes from 41 sticks down to 1.

- `sticks_per_scene: [3, 41]`, uniform, classes in the proportions of the full set.
- Random spread of the drop zone per scene, from a tight pile to sticks all over the field.
- A real throw releases a vertical bundle; consider simulating that instead of dropping flat
  sticks, and compare the result with real opening piles once such photos exist.
- Bend the sticks a little. Real sticks are not straight: the middle lies 0.27 mm (median)
  off the line through the ends, 90% below 0.73 mm, the largest 1.8 mm (measured on 380
  sticks in the photos). Synthetic sticks are perfectly straight. Labels stay tip to tip.
- Optional: lens distortion of 1-2% applied to the rendered image, with the labels mapped
  the same way. The photo camera shows about 1.4% at the extreme corner (rough estimate).

## 4. Colours

Real medians as photographed (sRGB): stick body [249,247,239]; tips: blue [29,143,236], red
(it is pink) [248,192,232], yellow (ochre) [234,208,146], green (a very pale mint)
[237,254,254]; mat [1,159,156]. In CIELAB (L, a, b): body (97,-1,4), blue (58,4,-55), red
(84,26,-12), yellow (84,0,34), green (98,-6,-2), mat (59,-35,-8).
The config renders tan sticks and a dark grey-green "green". Bring body, tips and the green
mat close to these values (target: CIELAB distance <= 20 in a test render), with an explicit,
predictable view transform (Standard). Keep the other table colours for variety.

## 5. Robustness and speed

- `prefs.compute_device_type = 'CUDA'` is set outside the `try`: the script crashes on a
  machine without CUDA. Choose CUDA or OptiX if present, else Metal, else CPU.
- Add `--samples N`.
- Find the cause of the long "synchronization" (2:37 of 4:10 per image) and fix what is cheap:
  for example persistent render data inside a pair.
- The Blender version on Colab is whatever `apt-get install blender` provides; keep the script
  working from 3.0 to 4.x and print the version at start.

## 6. Several cameras (agreed)

`mikado-judge` will support an optional second camera (its milestone 6): one fixed top camera
stays the default; a low camera at the side adds vertical movement and a view past the hand.
The generator has to deliver the same scene from every camera.

- `cameras:` list in `render.yaml` instead of one `camera:`. Per camera: name, height,
  elevation above the table (90 = straight down), direction around the table, field width.
  Default: one top camera, as today.
- Every image, label file and meta file gets the camera name. Labels use the projection of
  each camera; the visibility of a stick is computed per camera (section 1).
- Pairs (section 2): BEFORE and AFTER are rendered from every camera of the list, with one
  shared ground truth and a separate camera jitter per camera. `pairs.csv` gets a `camera`
  column, so a pair has one row per camera and the same pair id.
- Add a motion kind `drop`: one end of a stick moves straight down by 0.5-3 mm (only for
  sticks whose end is above the table). This is the movement a top camera cannot see near the
  image centre and the reason for the second camera.
- Print four markers on the mat (AprilTag or ChArUco at known positions, switchable): the
  judge rectifies a tilted view with them.
- A tilted view is useful down to about 45 deg as the only camera and 20-30 deg as the second
  camera; render training images for both.

## 7. Other stick sets (agreed)

`mikado-judge` will support other sticks as one profile per set (its milestone 7). The
generator has to render a set from such a profile, so that the detector can be trained for
a set before many real photos exist.

- `sticks.yaml` describes one set: dimensions (one length and one diameter per set), classes
  with counts and points, body colour, and the marking of each class.
- Marking styles: `tips` (one colour at both ends, as today), `bands` (a list of rings: colour,
  position, width), `spiral` (the Mikado stick), `full` (the whole stick in one colour).
- Keep several set files (`configs/sets/<name>.yaml`) and choose one with `--set`.
- Rejected, do not build: sticks of different lengths in one scene, two sets in one scene.
- A set only works for the judge if the table colour differs clearly from every stick colour,
  the body included; warn when a set and a table colour of the config are too close.

## How to check the result

1. Unit tests of the geometry module (no Blender).
2. Three renders at default resolution: median label length within 2% of 492 px for sticks
   fully inside the image; label thickness 7.8 px.
3. For every labelled stick, sample its centre line in the render: on average at least 90% of
   the samples are not table-coloured.
4. Six pairs with a seed: the files follow the layout; for every moved stick, project the
   same stick end through the before-camera and the after-camera from the stored world poses:
   the difference equals the commanded motion within 0.05 px. (Subtracting one camera shift
   is not correct when the camera rolls or tilts.) The target has no label in the after file.
   Check the labels against the object-index pass, not against "not table-coloured": a centre
   line can be covered by another stick.
5. Then run `mikado-judge/scripts/evaluate_judge.py` on a set of pairs: this gives the fault
   detection rate by movement size, and the false-fault rate on legal turns.
6. Two cameras: labels of the side camera lie on the rendered sticks (same test as 3); a
   `drop` of 2 mm near the image centre changes the top view by less than 0.1 mm and the
   side view by more than 1 mm (from the meta files).
7. Two set files render without code changes; the Mikado stick shows its spiral.
