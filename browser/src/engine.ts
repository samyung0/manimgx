/** The wasm-bindgen interface exported by rust/engine/src/web.rs. */
export interface Engine {
  default(options: { module_or_path: Uint8Array<ArrayBuffer> }): Promise<unknown>;
  init(fonts: Uint8Array<ArrayBuffer>[]): Promise<void>;
  Player: new (canvas: HTMLCanvasElement, time: number, playing: boolean, mac: boolean) => Player;
}

export interface Player {
  free(): void;
  feed(bytes: Uint8Array): void;
  key(key: string, ctrl: boolean, alt: boolean, meta: boolean): boolean;
  pointer(x: number, y: number): void;
  press(x: number, y: number, touch: boolean): boolean;
  release(): boolean;
  leave(): void;
  cancel(): void;
  wheel(dx: number, dy: number): boolean;
  resize(width: number, height: number, scale: number): void;
  hide(hidden: boolean): void;
  fullscreen(on: boolean): void;
  wake(): number;
  draw(): void;
  asks(): (["scene", string] | ["fullscreen", boolean])[];
  readonly cursor: string;
  time: number;
  readonly duration: number;
  readonly playing: boolean;
  play(): void;
  pause(): void;
  readonly scene: string | undefined;
  readonly film: Uint32Array | undefined;

  // For a page that draws its own face (`face(false)`) and lets its viewer hold the film's
  // interactive objects. Pixels are the canvas's, from its top left; points are the scene's.

  /** Shows the player's own controls (and its flashes and keys' list), or not. */
  face(show: boolean): void;
  /** Shows the film as on paper (a light ground, dark ink; images as made), or as made. */
  theme(paper: boolean): void;
  /** While playing, stops the clock at `t` seconds, paused on the last frame that begins before
   * `t` (a slide's end: its own last frame); no argument clears it. */
  holdAt(t?: number): void;
  /** How fast it plays: 1 as made. Setting a rate that is not positive and finite throws. */
  rate: number;
  /** The film's sections, if it has several: `[start, end, title]`, seconds. */
  slides(): [number, number, string][];
  /** The film's captions: `[start, end, text]`, seconds. */
  captions(): [number, number, string][];
  /** The interactive objects in the frame shown. */
  objects(): EngineObject[];
  /** The topmost interactive object at (x, y) pixels (a follower's leader). */
  pick(x: number, y: number): number | undefined;
  /** Every interactive object at (x, y) pixels, topmost first (each as `pick()` finds it). */
  pickAll(x: number, y: number): Uint32Array;
  /** Object `id`'s bounds as drawn, `[x0, y0, x1, y1]` pixels; none if not in the frame shown. */
  bounds(id: number): Float32Array | undefined;
  /** Holds object `id` moved by (dx, dy) pixels, turned by `angle` radians (clockwise) and
   * scaled by `scale` about its pivot or centre, until `reset()`; each call replaces its pose. */
  pose(id: number, dx: number, dy: number, angle: number, scale: number): boolean;
  /** Turns object `id` in 3D as a trackball, by a drag of (dx, dy) pixels since the last call. */
  spin(id: number, dx: number, dy: number): boolean;
  /** Turns object `id` by `angle` radians about the world's x, y or z axis (0, 1, 2). */
  turn(id: number, axis: number, angle: number): boolean;
  /** Turns a 3D view's whole scene by `angle` radians about the world's axis (0, 1, 2); throws
   * for another axis. */
  turnView(axis: number, angle: number): void;
  /** The viewer's turn of a 3D view's camera: `yaw` round the world's up, `pitch` round the
   * camera's right (radians). */
  orbit(yaw: number, pitch: number): void;
  /** The viewer's zoom of a 3D view: `factor` times closer than the scene's camera. */
  zoom(factor: number): void;
  /** Lets the viewer's turn and zoom of a 3D view go. */
  resetView(): void;
  /** Whether the frame shown is a 3D view's. */
  is3d(): boolean;
  /** Shows object `id`'s stop `index` instead of the film's frame; none: the film's frame. */
  stop(id: number, index?: number): boolean;
  /** Lets every pose, a stop shown, and the live parts go: the objects drawn as the film has them. */
  reset(): void;
  /** Draws part `part` (its records in order, from 0) of object `id` from cubic Béziers in scene
   * units until `reset()`: `points` is x, y, z of 4 control points per cubic; `subpaths` is
   * `[first, end, closed, 0]` per subpath (cubic indices). It keeps its record's paint, draw order
   * and pose; `pick()` and `bounds()` see it as drawn. Empty arrays: the part draws nothing.
   * Returns its cubics; throws for a broken path. */
  livePath(id: number, part: number, points: Float64Array, subpaths: Uint32Array): number;
  /** Hides or shows part `part` of object `id` (a part its live drawing doesn't use), until
   * `reset()`. */
  liveHide(id: number, part: number, hidden: boolean): void;
  /** Colours part `part` of object `id`, drawn from a live path, by subpath until `reset()`:
   * `fill` and `stroke` RGBA rows, one per subpath in order (NaN: the part's own; subpaths past
   * the rows take the part's own colours). A new `livePath()` keeps the rows and new rows keep
   * the path. Empty rows: one paint again. Throws for rows that aren't RGBA. */
  liveColors(id: number, part: number, fill: Float32Array, stroke: Float32Array): void;
  /** Restyles part `part` of object `id` until `reset()`: `values` fill RGBA, stroke RGBA and
   * stroke width in scene units (nine), each NaN its record's own; a paint given a colour is
   * one colour, its rows let go, and one given an opacity alone keeps its colours (rows too) at
   * that opacity. Empty: its own style again. The Paper theme turns these
   * colours as it does the film's. Throws for another count. */
  liveStyle(id: number, part: number, values: Float32Array): void;
  /** Draws part `part` of object `id` from a mesh in scene units until `reset()`: per vertex x, y,
   * z `points` and `normals` and u, v `uvs`; `triangles` (empty: the same mesh, its vertices
   * rewritten in place, keeping its room), `outline` and `block` as a recorded mesh's; RGBA
   * `rows` per vertex (empty: the record's own). It keeps its record's paint, texture (a
   * colormap read by `uvs`), light, draw order and pose; `pick()` and `bounds()` see it as
   * drawn. No points: the part draws nothing, its mesh kept to be rewritten in place. Returns
   * its raster count; throws for a broken mesh. */
  liveMesh(id: number, part: number, points: Float32Array, normals: Float32Array, uvs: Float32Array, triangles: Uint32Array, outline: number, block: number, rows: Float32Array): number;
  /** Draw part `part` of object `id`, a point cloud, from f32 x, y, z per point (scene units), in its record's paint and point size, written in place while the count stays, until `reset()`. Its points. */
  livePoints(id: number, part: number, points: Float32Array): number;
  /** Canvas pixels to the scene, on its plane at height `z` (0 if none): `[x, y, z]`. */
  toScene(x: number, y: number, z?: number): Float32Array | undefined;
  /** A scene point (z 0 if none) to canvas pixels: `[x, y]`. */
  toCanvas(x: number, y: number, z?: number): Float32Array | undefined;
}

/** A point of the scene: `[x, y, z]`. */
export type Point = [number, number, number];

/** An interactive object, as `objects()` lists it: what its viewer may do to it, and what its
 * director said of it (`cmv_manimgx.interactive`). */
export interface EngineObject {
  id: number;
  label: string;
  move: boolean;
  rotate: boolean;
  scale: boolean;
  /** The point it turns and scales about (the player keeps it). */
  pivot?: Point;
  /** Objects posed with it, rigidly (the player keeps them). */
  followers?: number[];
  /** The object a follower moves with. */
  follows?: number;
  /** A polyline it moves only along (the page keeps it, as each below). */
  along?: Point[];
  /** A rectangle `[x0, y0, x1, y1]` it stays within. */
  within?: [number, number, number, number];
  /** The grid step its moves snap to. */
  snap?: number;
  /** The degrees its turns snap to. */
  step?: number;
  /** Where its viewer is asked to put it, `tolerance` near. */
  target?: Point;
  tolerance?: number;
  /** A value dragged between stops: the stops' values, where each is grabbed, the frame's
   * time they stand for, and the value in the film's own frame. */
  values?: number[];
  handles?: Point[];
  at?: number;
  value?: number;
}
