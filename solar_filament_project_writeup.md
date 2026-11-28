# Segmenting Solar Filaments in H-alpha Images — Project Write-up

---

## 0. What ML problem am I solving?

**Instance segmentation** (a computer vision problem), at the pixel level.

For every H-alpha image of the Sun, I want two things:

1. **Semantic part:** for each pixel, is it *filament* or *not filament*? (this is what the Dice score checks)
2. **Instance part:** which pixels belong to *which individual filament*? (this is what Panoptic Quality checks. If one long filament gets split into 5 pieces, or two neighbouring filaments get glued into one blob, I get penalised)

So it's not plain classification and it's not plain object detection. It's "draw the exact outline of every single filament, and give each one its own ID".

**Important honest note:** the 19 images I was given have **no ground-truth masks**. That means there are no labels to train on, so I could not train a supervised deep network. What I built is a **classical, unsupervised image-processing pipeline**. It's a baseline. Section 3 explains where it works and where it clearly doesn't.

---

## 1. What is the problem I'm solving?

The Sun has dark, thread-like structures floating above its surface called **filaments**. They are clouds of cool, dense plasma held up by magnetic fields. When they get unstable they erupt, and that can throw out **coronal mass ejections (CMEs)**, huge bursts of charged particles that can hit Earth and mess with satellites, GPS, radio communication and even power grids.

The catch: right now a lot of filament tracking is done by **humans looking at images and outlining filaments by hand**. That's slow, it's subjective (two people will draw slightly different outlines), and it doesn't scale. Observatories take images every day, for decades.

So the problem is simple to say: **nobody can study or monitor filaments properly over years of data if every outline has to be drawn by hand.** We need an algorithm that does it automatically, accurately and fast.

This challenge doesn't only want "the filament pixels". It wants:

- the **whole extent** of each filament, including the thin fine-scale bits
- **no extra non-filament regions** swallowed in
- **no fragmentation** (one filament split into pieces)
- **no over-merging** (two filaments joined into one)
- and it should be **computationally efficient**

---

## 2. What tools did I use?

| Stage | Tool | Why |
|-------|------|-----|
| Loading + basic image ops | **OpenCV** (`cv2`) | fast thresholding, Gaussian blur, CLAHE |
| Morphology + region analysis | **scikit-image** (`morphology`, `measure`) | remove small objects, closing, connected-component labelling, shape measurements (area, major/minor axis) |
| Hole filling | **SciPy** (`ndimage`) | fill holes so sunspots don't break the disk mask |
| Maths / arrays | **NumPy** | limb darkening model, thresholds, metrics |
| Plots | **Matplotlib** | 4-panel pipeline figure + colour overlays |


### The pipeline in plain words

1. **Find the solar disk.** Threshold the image to separate the Sun from the black background, fill holes, keep the largest connected blob.
2. **Fix limb darkening.** The Sun looks brighter in the middle and darker at the edge. I divide the image by a standard limb-darkening model (`I = 1 − u(1 − cosθ)`, `u = 0.6`) so brightness is more even across the disk.
3. **Boost local contrast.** CLAHE (adaptive histogram equalisation), so faint dark threads stand out more.
4. **Build a "darker than my neighbourhood" map.** Blur the image heavily (101×101 Gaussian) to estimate local background, then subtract the real image from it. Dark things become bright in this map.
5. **Threshold.** `mean + 0.8 × std` of the map inside the disk.
6. **Clean up.** Remove specks smaller than 50 px, close tiny gaps, keep objects that are elongated (major/minor axis ≥ 2) or big (≥ 500 px).
7. **Label.** Each remaining connected blob gets its own integer ID. That's the instance mask.

### Reproduce it

```bash
pip install opencv-python-headless scikit-image scipy numpy matplotlib

# one image
python filament_segmentation.py --input new_image.jpeg --output results/

# a whole folder of test images
python filament_segmentation.py --input test_images/ --output results/

# if you have ground-truth labelled masks, it also reports Dice and PQ
python filament_segmentation.py --input test_images/ --output results/ --gt gt_masks/
```

---

## 3. What insights did I find? (the honest version)

### Aha moment 1: filaments are only dark *relative to their neighbours*
My first instinct was a global threshold ("everything darker than X is a filament"). That can't work, because the disk gets darker toward the edges anyway. The thing that actually helped was the **local contrast map** in step 4. In panel 3 of the pipeline figure, the long dark filament near the bottom centre of the 12 March image lights up clearly. That part genuinely works.

### Aha moment 2: my detector is over-detecting, and the numbers prove it
This is the part I'm not going to hide. On the 19 images the pipeline reported **18,032 "filaments" in total, roughly 950 per image**, covering about **7% of the disk** on average (range 5.3% to 9.1%).

That is way too many. As far as I know, a solar disk has maybe a handful to a few dozen real filaments at a time, not nearly a thousand. When I looked at the overlay for 12 March (1235 detections), what happened is:

- the **real, long dark filaments are caught** (e.g. the thread near the lower centre)
- but so are **hundreds of tiny dark streaks that are just the normal chromospheric texture** (mottles/fibrils all over the disk)
- the **bright ring at the edge of the disk** also triggers detections, because my disk mask is loose and includes some of the dim halo outside the true limb

So right now the pipeline has good **recall** but poor **precision**, and Panoptic Quality would punish the false positives heavily. Also, I earlier said coverage went up in late Feb–March because of the Sun getting more active. **I shouldn't have said that.** Since so much of the detected area is texture noise, the coverage numbers don't tell us anything reliable about solar activity.

### Aha moment 3: I can't claim a score yet
No ground-truth masks were provided, so **I have not computed Dice or Panoptic Quality**. The functions are written and tested to run, but any number I quoted would be made up. I also didn't benchmark runtime carefully. The script prints the time per image so that can be checked on a real machine.

### What I would fix next (in order)

1. **Tighten the disk mask.** Fit a circle to the true limb (Hough circle or edge fit) and shrink it a few percent so the halo and the limb ring are excluded.
2. **Raise the bar for "filament".** Use a higher contrast threshold, a bigger minimum area, and a minimum *length*, not only an aspect ratio. Real filaments are long; the texture streaks are short.
3. **Hysteresis thresholding.** Use a high threshold to find confident filament cores and a low threshold to grow them out along the thin tails. That should help capture "fine-scale structure" without picking up random texture.
4. **Skeletonise + gap bridging** so one filament with a thin break stays one instance (fixes fragmentation), and a distance/orientation rule to stop two separate filaments from merging.
5. **Get labels.** Even 20–30 hand-outlined images would be enough to start training a **U-Net** or fine-tune something like **SAM / Mask R-CNN**, and then use this classical pipeline as a pre-labeller or a baseline to beat.
6. **Measure efficiency properly** (time per 2048×2048 image) because it's part of the score.

---

## 4. How would a business or community benefit?

Being careful here: this is a research baseline, not a finished product. But the *capability* it points to is valuable.

**Space-weather forecasters (e.g. NOAA SWPC, national space agencies)**
Filament eruptions are one source of CMEs. If filaments can be outlined automatically every day, forecasters can track which ones are growing, rotating or getting unstable, instead of someone eyeballing images. That's a faster early-warning input.

**Satellite operators, airlines, power utilities**
These are the groups that pay when a geomagnetic storm hits unannounced (satellite drag and damage, HF radio blackouts on polar flight routes, grid stress). Even a small improvement in warning time lets them re-route flights, put satellites in safe mode, or prepare grid operators. The saving is avoided downtime and avoided hardware loss.

**Solar physics researchers**
Decades of archived H-alpha images exist (often as photographic scans or old digital frames). Automatic segmentation means you can build a **filament catalogue over many years** and study questions like how filament counts change across the solar cycle. Doing that by hand isn't realistic.

**Observatories and universities (including in places with limited staff)**
A cheap, fast, open pipeline means smaller observatories can process their own images without a team of people hand-labelling. That makes participation in solar monitoring more accessible.

**What would make this real:** a version that gets a good Panoptic Quality on labelled data, runs in a second or two per image, and exports each filament's length, orientation and position as numbers. That's what a forecaster or researcher can actually use.

---

## Quick summary (for the top of the article)

| | |
|---|---|
| **ML problem** | Instance segmentation of solar filaments (pixel-level masks, one ID per filament) |
| **Approach** | Classical pipeline: disk extraction → limb-darkening correction → CLAHE → local contrast map → adaptive threshold → morphology → elongation filter → instance labelling |
| **Data** | 19 H-alpha images, 2048×2048, Jan–Mar 2011, no ground-truth masks |
| **What works** | Strong, clear dark filaments are picked up; the local contrast map is a good idea |
| **What doesn't (yet)** | Heavy over-detection (~950 instances/image), limb ring false positives |
| **Scores** | Dice and PQ **not computed** — no labels available |
| **Next step** | Tighten disk mask, hysteresis + length filtering, then a U-Net/SAM once labels exist |
