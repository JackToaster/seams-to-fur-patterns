# bodyscan

Local RGB-D body scanning for garment patterns, built around the Orbbec Gemini 336L.
A short scan of a standing person becomes a smooth, watertight
[Anny](https://github.com/naver/anny) body mesh (Apache-2.0, MakeHuman topology) plus
tape-style girth and length measurements. Every scan has the **same mesh topology**, so
seam curves drawn once on the template transfer to every person (see "seams-to-fur"
below). Nothing leaves the machine.

```
capture ──► person masks ──► camera tracking on the room ──► floor-aligned world
        (DeepLabV3)     (RGB-D odometry + loop closure,     │
                         person removed from depth)          ▼
                                  per-frame body points (cylinder above the floor,
                                  depth-edge pixels dropped)
                                                             ▼
                      Anny fit: shared shape + per-vertex offsets, per-frame wiggle pose
                                                             ▼
                      body_stance.obj · body_apose.obj · body_tpose.obj · measurements.json
```

There are two ways to scan:

* **Fixed camera** (recommended, below): the camera stays on a tripod and the person turns
  on their own feet, pausing at 8 orientations. No camera tracking.
* **Hand-held orbit:** the person stands still and someone walks the camera around them. The
  diagram above shows this one.

Both share the body model, the measurements and the chart.

## Setup

```fish
cd bodyscan
uv venv -p 3.12 .venv
uv pip install -p .venv --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -p .venv -e .
```

The camera needs the Orbbec udev rules once (otherwise the SDK sees it but
`openUsbDevice` fails):

```fish
sudo cp .venv/lib/python3.12/site-packages/pyorbbecsdk/shared/99-obsensor-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules; sudo udevadm trigger
```

Then replug it into a **USB3** port. `lsusb -t` should show it at 5000M; at 480M it can't
stream 1280×800 depth and colour together.

The first run downloads the DeepLabV3 weights from download.pytorch.org and builds
Anny's cache (~1 min). Images are never uploaded.

## Fixed camera: the person turns

```fish
.venv/bin/bodyscan view --name alex                                   # frame, then record
.venv/bin/bodyscan reconstruct-stops scans/alex-<time> out/alex       # ~3 min
.venv/bin/bodyscan chart out/alex                                     # see "Checking against a tape"
```

The window says what to do next at every step, so this is mostly for reference.

**Setting up.** Mount the camera sideways (portrait), level, about 1.1 m up, with the person's
mark about 1.3 m away. The list on the right checks this live: camera level, floor visible,
distance, head and feet in view (with room for the feet to come round as you turn), depth coverage.
A red cross comes with what to change. `r` rotates the picture if it isn't upright.

**Recording.** Don't move the camera between the two steps; the window warns if it moved.

1. `b`, then leave the picture: records the empty room after a 10 s countdown.
2. `space`, then stand on the mark facing the camera. The countdown waits up to 15 s for you to be
   in place. At each high tone hold still for 2 s; at each low tone turn about 45° to **your left**.
   The screen shows which way to face, and a voice says it if `espeak-ng`, `espeak` or `spd-say` is
   installed. A long low tone means done.
3. Stay there until each stop has been checked for movement, missing frames, framing and depth gaps.
   If any look bad, `d` records only those again and saves a second, complete scan with the good
   stops kept. The first one stays on disk; use the later one.

`space` again records another scan with the same empty room. Closing the window waits for saving.

| Key | | Key | |
|---|---|---|---|
| `b` | record the empty room | `h` | switch between body and head close-up |
| `space` | scan, or stop a recording | `v` | voice on or off |
| `d` | redo the bad stops | `m` | blended, colour or depth picture |
| `n` | name the next scans | `s` | save a snapshot |
| `r` | rotate the picture | `f` | full screen |
| `q` | quit | `esc` | stop a recording, otherwise quit |

`--lead`, `--hold`, `--turn` and `--stops` change the timing, `--no-voice` leaves only the tones, and
`--fullscreen` starts that way.

**Feet.** Depth can't tell the lowest centimetre of a foot from the floor, so the scan alone gets foot
length wrong (it came out 4 cm short on a real person). Measure barefoot from the heel to the longest toe and pass it
in cm, once or as left,right:

```fish
.venv/bin/bodyscan reconstruct-stops scans/alex-<time> out/alex --foot-length 28.5
```

Only the part in front of the ankle is stretched to it; heel and ankle come from the scan. The soles
are assumed flat on the floor. A warning is printed if the feet don't match the scan.

Clothing and arm pose are as for the orbit below. Shorts add to the hip girth. The angles don't have
to be exact, and small pose changes between stops are fine.

**Head and neck close-ups (optional).** The body scan sees the head from far away and misses the
crown, so its neck girth in particular is unreliable. A close-up fixes that:

```fish
.venv/bin/bodyscan view --head                                        # or press h
.venv/bin/bodyscan reconstruct-stops scans/alex-<time> out/alex --head scans/head-<time>
```

Sit on a stool (a swivel stool is ideal) 60-70 cm from the camera, camera level with the chin,
head and shoulder tops in view. Look straight ahead and turn the whole body, not just the head.
Repeat `--head` to use several passes; a second one from above, tilted down, covers the crown. The
accelerometer gives the vertical, so the floor needn't be visible. Close-ups refine only the head
and neck shape, after the body fit; torso and limbs stay as they were.

**How it works** (`stops.py`, `fit.py`):

* Each pause (and the empty room) is fused into one depth image by per-pixel median. The floor
  is found in the empty room; the person is whatever is in front of it.
* One body shape is shared. Each stop has its own turn angle, floor position and pose. A search
  places every stop before the joint fit refines it, because a stop that starts too far off can
  settle at a wrong angle and distort the shared shape.
* The body outline is matched too. It comes from the colour images, since the depth edge sits
  about 2 px inside the real one.
* `stop_fit_mm` in `measurements.json` is the median scan-to-body distance per stop; about 2 mm
  is normal. A stop that didn't fit gives a warning, and those measurements shouldn't be used.
  `scripts/stops_check.py SCAN OUT` draws the fit against the scan for each stop.

**Accuracy so far.** On three simulated people (`scripts/stops_sim.py`: ideal raycast depth plus
noise, shortened fits) the mean girth error is 0.8 cm, against 1.5 cm without the outline. An
outline 2 mm too wide makes chest, waist and hip about 1 cm larger. On one real person checked
with a tape the mean girth error was about 1 cm, mostly reading large. The hip was the worst at
3-4 cm, measured over shorts. Across three scans of that person the taped girths varied by 0.7 cm on
average. Waist height and nape-to-waist aren't repeatable yet (4-5 cm), because the narrowest point
of the torso is poorly defined. With two close-up passes the neck came within about 1 cm of the
tape, where body scans alone were 2-9 cm small.

## Hand-held orbit


```fish
.venv/bin/bodyscan probe                       # check the camera, list presets/profiles
.venv/bin/bodyscan capture scans/alex --seconds 40
.venv/bin/bodyscan reconstruct scans/alex out/alex
```

**Protocol.** Accuracy depends on this more than on anything in the code:

* **Clothing:** tight, matte, not black (IR stereo loses black fabric). For heads,
  wear a light swim cap or wig cap, because hair reads as noise.
* **Pose:** feet hip-width apart, arms held ~30–45° away from the body (Anny's rest
  A-pose) so the armpits and inner thighs are visible. Resting the hands lightly on two
  poles or chair backs cuts arm sway a lot.
* **Breathe normally and don't hold your breath.** The fit averages breathing out, and
  held breath drifts.
* **Camera path:** start in front of the person. Walk two slow laps at ~1 m: the first
  with the camera at head height tilted down, the second at hip height tilted up. ~20 s
  per lap. Keep some of the room in view; the camera is tracked on the room, not on the
  person.
* **Heads (hoods, fursuit heads):** add a third pass with the camera held *above* the
  head looking down. The two body laps never see the crown, and head girth is then
  only as good as the shape prior (2–5 cm off in synthetic tests).
* **Stand still and support the hands.** Arm motion is the largest error source left.
  Hands resting on poles or chair backs are worth more than any setting below.
* **Room:** textured walls or furniture within ~3 m help tracking. A bare white room
  doesn't.

## Outputs

| file | what |
|---|---|
| `body_stance.obj` | fitted body in the person's mean standing pose (measurements come from this) |
| `body_apose.obj` | the same body in Anny's canonical A-pose |
| `body_tpose.obj` | the same body with the arms straight out sideways, palms down |
| `measurements.json` | girths/lengths in cm, plus fitted phenotype |
| `scan_points.ply` | the body points that were fitted, for a visual check |
| `cameras.npy` | camera-to-world poses (floor at z=0, z up) |
| `fit.npz` | every fitted parameter |

OBJs are written Y-up, so Blender's default OBJ import lands them Z-up, facing −Y, in
metres, with the feet on z = 0.

### Rigged model for Blender

```fish
.venv/bin/bodyscan rig out/alex
```

writes `body_rigged.blend`: the fitted body as quads with UVs, a skeleton and skin weights. Its rest
pose is the A-pose; the actions `A-pose`, `T-pose` and `Standing` hold the exported poses. Needs Blender.

To bring it into another scene, build and install the importer extension:

```fish
blender --command extension build --source-dir ../body_scan_importer --output-dir /tmp
blender --command extension install-file --repo user_default --enable /tmp/body_scan_importer-0.1.0.zip
```

Then use **File > Import > Body Scan** and pick the reconstruction folder or its `body_rigged.blend`.
The **Body Scan** tab in the 3D view's sidebar (N) switches the selected scan between scan pose, A-pose
and T-pose.

## Checking against a tape

```fish
.venv/bin/bodyscan chart out/alex
```

writes `measurement_chart.pdf`, `.png` and `.html` into the reconstruction folder: front, side
and back views with every tape path drawn where it was measured, and a table with positions and
a blank column for tape readings. The PDF and PNG need Chromium or Chrome installed; otherwise
print the HTML. Everything stays local.

## Synthetic validation of the orbit

`bodyscan synth` renders a ground-truth scan with Blender. It generates a random Anny
body with off-model bumps, wiggle and breathing, and a hand-held two-lap camera path
through a furnished room. The renders get Gemini-like stereo depth noise: disparity
noise, edge fattening, flying pixels, grazing-angle dropouts and holes. `reconstruct`
then reports camera ATE and per-measurement error against ground truth.

```fish
.venv/bin/bodyscan synth data/synth2 --seed 2          # ~6-10 s/frame on CPU
.venv/bin/bodyscan reconstruct data/synth2 out/synth2
```

**Results so far** (end to end: Blender renders with Gemini-like noise, DeepLab masks,
the tracker and the fit; nothing taken from ground truth). Errors are fit − truth in cm:

| | synth2: fidgety subject + breathing | synth3: realistic sway + breathing |
|---|---|---|
| camera ATE (median) | 5.9 mm | 5.8 mm |
| bust / waist / hip | −0.4 / −0.4 / 0.0 | −0.4 / +0.9 / +1.3 |
| neck | −0.4 | −0.3 |
| thigh / knee / calf (L) | +0.2 / +0.2 / −0.2 | +0.2 / −0.4 / +0.7 |
| bicep L / R | −1.8 / −1.0 | −1.8 / −2.0 |
| stature | −2.0 | −0.1 |
| head | −5.8 (crown never seen) | +2.7 (crown never seen) |
| **mean of all girths** | **0.88** | **0.89** |

On idealised data, a subject who holds still reaches ~0.2–0.6 cm. Known biases:

* Upper arms and ankles read 1–2 cm small. The inner arm is hidden against the torso.
* Head girth and stature need the overhead pass.
* Hip in the stance mesh depends on how far apart the feet are. `measurements_apose_cm`
  gives the same body in Anny's standard A-pose, which is better for comparing people
  or scans.

The orbit mode hasn't been checked against a real person and a tape measure yet.

`scripts/fit_ideal.py` checks the fitter alone, on raycast observations with no
rendering or tracking. `scripts/track_eval.py` checks tracking alone.

## How motion is handled in the orbit

The camera is tracked on the room with the person masked out, so the person moving
doesn't corrupt the camera poses. The fit then has one shared body shape and a
per-frame pose:

* **Limbs and head:** free per-frame rotations (small, temporally smooth prior).
* **Whole-body sway:** a per-frame root shift, but only *across* each frame's image,
  never along the viewing ray.
* **Torso bones:** shared across frames.

The restrictions matter. A single moving camera sees one side of the body at a time,
so if the body may also move toward the camera, the fit can make it smaller and move it
toward the camera with no change in the residual. Synthetic tests showed the bust coming
out 3–4 cm small that way. Sway along the ray is left as blur, which averages out.

## Measurement definitions

Girths are tape girths: the convex-hull perimeter of a planar section, which is what a
snug tape reads. Torso and hip sections exclude the arms (by skinning weight).
Bust/hip are the maximum girth in their region and waist the minimum; thigh, calf and
bicep are maxima; ankle and wrist are minima; neck is the minimum perpendicular to the
neck axis. These approximate ISO 8559-1 landmarks but aren't identical, so compare
against a tape with that in mind.

## seams-to-fur

All outputs share Anny's vertex order. Draw seams once on `body_apose.obj` of any scan
(or on the default Anny body). The vertex indices along each seam then identify the
same anatomical curve on every other scan.
