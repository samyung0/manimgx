---
hide:
  - navigation
---

# Changelog

The notable changes to ManimGX, release by release. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and ManimGX follows
[Semantic Versioning](https://semver.org/).

<!--
### Added
### Changed
### Fixed
### Removed
-->

## Unreleased

### Added

- The browser engine's player (Capy's fork) serves a page that draws its own face: `face()`, `slides()`, `captions()`, `rate`, `holdAt()` (the clock stops on a slide's last frame), and `theme()` (a film as on paper: its colors turned before light, its images as made); and lets its viewer hold a film's interactive objects (`objects()`, `pick()`, `bounds()`, `pose()`, `spin()`, `turn()`, `stop()`, `reset()`), turn a 3D view (`orbit()`, `zoom()`, `turnView()`, `resetView()`, `is3d()`), and map between the canvas and the scene (`toScene()`, `toCanvas()`).
- Live film objects in the browser engine's player (Capy's fork): a page draws part of an interactive object from a path it computes (`livePath()`; `liveMesh()` for surfaces, its vertices rewritten in place, its record's colormap read by its uvs; `livePoints()` for a point cloud), in its record's paint, draw order and pose, set again in place while it fits, or hides a part (`liveHide()`), restyles it (`liveStyle()`: fill and stroke colour and opacity, stroke width; an opacity alone keeps a gradient's or per-vertex colours) or colours a live path by subpath (`liveColors()`), until `reset()`; `pick()` and `bounds()` see the parts as drawn, and `pickAll()` finds every object under the pointer, topmost first.

### Fixed

- A page that plays a film from its own controls (`play()` from its click) plays the film's sound.

## 0.1.1

### Changed

- Updated package author metadata to Academa Team. The font packages have metadata-only post-releases; their font files are unchanged.

### Fixed

- Fixed GPU validation failures when meshes with materials share a scene with ordinary meshes, overlays, or point sprites, including during fades.

## 0.1.0

First release of ManimGX.
