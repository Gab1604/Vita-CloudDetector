# Crop-detector integration contract

This document defines the interface between ViTA Cloud Detector and the downstream crop stage.

## Inputs

The cloud stage receives:

- georeferenced multispectral image;
- Blue, Green, Red and NIR channels when available;
- valid image footprint / no-data information.

OmniCloudMask uses Red, Green and NIR. Blue is retained for visual products and may be passed to later modules.

## Cloud-stage outputs

All raster outputs share the same CRS, transform, width and height.

### `cloud_classes.tif`

| Value | Meaning |
|---:|---|
| 0 | Clear |
| 1 | Thick cloud |
| 2 | Thin cloud |
| 3 | Cloud shadow |
| 255 | No-data |

### `unusable_mask.tif`

This is the **operational** mask, not just the raw semantic union.

| Value | Meaning |
|---:|---|
| 0 | Usable pixel |
| 1 | Operationally unusable pixel |

The mask is built in this order:

1. thick cloud + thin cloud + cloud shadow;
2. remove connected unusable regions smaller than 16 pixels;
3. dilate the remaining mask by 2 pixels;
4. include invalid input pixels as unusable.

The GeoTIFF reserves `255` as its no-data metadata value, but invalid source pixels are deliberately represented as `1` in the operational unusable mask so that scene coverage and decisions match the integrated ViTA branch.

### `clear_mask.tif`

| Value | Meaning |
|---:|---|
| 0 | Not clear |
| 1 | Clear and valid |
| 255 | No-data |

### `valid_mask.tif`

| Value | Meaning |
|---:|---|
| 0 | Invalid / outside footprint |
| 1 | Valid input pixel |

### `summary.json`

Contains:

- per-class counts and fractions over valid model pixels;
- cloud and shadow percentages;
- invalid percentage;
- operational usable and unusable percentages over the complete analysis grid;
- post-processing configuration;
- three-state scene decision;
- runtime configuration;
- sensor and source metadata;
- output paths.

## Decision logic

The standalone repository now uses the same cloud-stage policy as the reviewed integrated branch:

```text
unusable_percentage <= 30.0               -> PROCESS
30.0 < unusable_percentage < 60.0         -> PROCESS_CLEAR_AREAS
unusable_percentage >= 60.0               -> REJECT
```

`unusable_percentage` is calculated as:

```text
operational unusable pixels / all analysis-grid pixels * 100
```

Because invalid pixels are included in the operational unusable mask, they contribute to this percentage.

## Downstream requirements

Downstream processing should receive:

- the aligned source bands required by its model;
- `unusable_mask.tif`;
- `clear_mask.tif`;
- `valid_mask.tif`;
- the scene decision and percentages from `summary.json`.

Cloud, shadow and invalid pixels should be excluded through explicit masks. Replacing them with black values without also supplying validity information risks making a downstream model interpret masked pixels as ordinary image content.

Eligible clear pixels can be expressed as:

```text
eligible_pixels = valid_mask AND clear_mask
```

## Phase-1 combined outputs

The integrated onboard stage should preserve:

- categorical cloud mask;
- binary unusable mask;
- clear mask;
- valid mask;
- per-class cloud percentages;
- invalid / usable / unusable percentages;
- PROCESS / PROCESS_CLEAR_AREAS / REJECT decision;
- CRS and geotransform;
- configuration and model-version metadata.
