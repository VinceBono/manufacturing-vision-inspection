# Industrial surface inspection protocol

## Data and partitions

The simulation generates material texture, grooves, scratches, pits and edge nicks. Training
uses 12 lots, calibration uses five lots and both test conditions share six new lots.
At seed 42 there are 240 training parts, 100 calibration parts and 120 test parts, with two
views per part. The shifted camera changes exposure, illumination gradient, blur and sensor
noise on those same test parts. Training images use the control camera. The highest view score
determines the decision for each part in each condition.

KolektorSDD2 is the public production surface-defect dataset described by Jakob Božič, Domen
Tabernik and Danijel Skočaj in *Mixed supervision for surface-defect detection* (2021). The
loader reads paired numbered PNGs and ground-truth masks directly from the official archive.
The archive also contains an unnumbered copy pair and auxiliary split files. The numbered files
match the published counts. Masks define binary image labels and are excluded from model inputs.
Decoded image fingerprints check for exact duplicates across the official train and test sets.
[KolektorSDD2 source, citation, and CC BY-NC-SA 4.0 terms](https://www2.vicos.si/resources/kolektorsdd2/).

For the external run, 1,864 of the 2,331 official training images fit the models and 467 form a
stratified calibration split at seed 42. The official 1,004-image test stays held out.
The archive SHA-256 in the reference run was
`edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8`.
Measurements on this dataset are image-level because the public archive provides the split
and image IDs rather than the lot identity needed for part- or lot-level inference.

## Models and decision rule

- The baseline standardizes contrast, high-pass residual and edge statistics, then fits
  class-weighted logistic regression.
- A compact CNN uses local convolutions with both global maximum and mean pooling, balancing
  sensitivity to a localized mark with evidence from overall texture. The reference uses
  eight epochs on the synthetic data and four on the public dataset, with class weights from
  training labels only.
- Each cutoff is chosen independently on clean calibration units to select at most 5%.
  Scores must strictly exceed the cutoff. A strict comparison keeps tied scores at the
  boundary from consuming more than the calibration budget. The fixed cutoff is then applied
  to every test condition for that model.

## Measured trade-offs

| Test condition | Model | Defects caught | Clean units flagged | AP |
| --- | --- | ---: | ---: | ---: |
| KolektorSDD2 official | Texture logistic | 49/110 | 40/894 | 0.534 |
| KolektorSDD2 official | Surface CNN | 83/110 | 50/894 | 0.795 |
| Synthetic control | Texture logistic | 23/38 | 13/82 | 0.703 |
| Synthetic control | Surface CNN | 33/38 | 9/82 | 0.890 |
| Synthetic camera shift | Texture logistic | 0/38 | 0/82 | 0.386 |
| Synthetic camera shift | Surface CNN | 31/38 | 47/82 | 0.515 |

Both models flagged 20 of 418 clean calibration images on KolektorSDD2. In the shifted
synthetic run, the texture model flagged zero parts and caught zero defects. The CNN caught
most defects and sent more than half of the clean parts for review. Ranking quality and
the work produced by a deployed threshold are different evaluation questions.

This is a single-seed experimental benchmark. The dataset's size, resizing and imaging
conditions limit claims about defect types, physical production lots, or a new camera.
A separate plant validation would need governed images, consistent annotations, group
identifiers and a documented queue capacity. See the generated figure for the observed
false-reject rate alongside the calibration target.
