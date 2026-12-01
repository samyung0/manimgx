//! The player in the browser (WebAssembly, WebGPU): ManimGX's player (see `player`) on a page's
//! canvas, the same as in a window. The page's element (`browser`) hands on what its viewer
//! does, in the web's own words, draws it when it is due (`wake`, `draw`) and does what it asks
//! (`asks`); its director's takes come from Pyodide, in a worker (`feed`).

use std::cell::RefCell;
use std::rc::Rc;

use wasm_bindgen::prelude::*;

use crate::player::{self, Ask, Cursor, Modifiers, Screen, Wake};
use crate::render::{GPU, Gpu, Orbit, after, turned, with_gpu};
use crate::text::Fonts;

thread_local! {
    // the fonts every player's face is set in
    static FONTS: RefCell<Option<Rc<Fonts>>> = const { RefCell::new(None) };
}

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

fn error(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// Bring the GPU up, and take the fonts the players' faces are set in (each a font file's
/// bytes): once, before a player is made.
#[wasm_bindgen]
pub async fn init(fonts: Vec<js_sys::Uint8Array>) -> Result<(), JsError> {
    if GPU.with_borrow(Option::is_none) {
        let gpu = Gpu::new().await.map_err(error)?;
        GPU.with_borrow_mut(|slot| *slot = Some(gpu));
    }
    if FONTS.with_borrow(Option::is_none) {
        let files = fonts.iter().map(|f| &*Box::leak(f.to_vec().into_boxed_slice()));
        let fonts = Rc::new(Fonts::new(files));
        FONTS.with_borrow_mut(|slot| *slot = Some(fonts));
    }
    Ok(())
}

/// ManimGX's player, on a canvas.
#[wasm_bindgen]
pub struct Player {
    player: player::Player,
    view: Orbit, // the viewer's hold on a 3D view's camera (`orbit`, `zoom`, `turnView`)
}

#[wasm_bindgen]
impl Player {
    /// A player on `canvas` (at its size, pixels), from `time` seconds, playing or paused; `mac`:
    /// its viewer's keys are a Mac's.
    #[wasm_bindgen(constructor)]
    pub fn new(canvas: web_sys::HtmlCanvasElement, time: f64, playing: bool, mac: bool) -> Result<Player, JsError> {
        let fonts = FONTS.with_borrow(Clone::clone).ok_or_else(|| error("init() first"))?;
        let size = (canvas.width(), canvas.height());
        let screen = with_gpu(|gpu| {
            let surface = gpu.instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(|e| e.to_string())?;
            Screen::new(gpu, surface, size)
        })
        .and_then(|s| s)
        .map_err(error)?;
        Ok(Player { player: player::Player::new(screen, fonts, player::Options { time, playing, mac }), view: Orbit::default() })
    }

    /// Take in the next bytes of its director's stream.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<(), JsError> {
        self.player.feed(bytes).map_err(error)
    }

    /// A key pressed, as `KeyboardEvent` has it. Whether the player took it.
    pub fn key(&mut self, key: &str, ctrl: bool, alt: bool, meta: bool) -> bool {
        self.player.key(key, Modifiers { ctrl, alt, meta })
    }

    /// The pointer moved to (x, y), pixels from the canvas's top left.
    pub fn pointer(&mut self, x: f64, y: f64) {
        self.player.pointer(x, y);
    }

    /// The pointer pressed (a finger, if `touch`) at (x, y), pixels from the canvas's top left.
    /// Whether the player took it.
    pub fn press(&mut self, x: f64, y: f64, touch: bool) -> bool {
        self.player.press(x, y, touch)
    }

    /// The pointer let go. Whether the player took it.
    pub fn release(&mut self) -> bool {
        self.player.release()
    }

    /// The pointer left the canvas.
    pub fn leave(&mut self) {
        self.player.leave();
    }

    /// The press was called off (`pointercancel`: a finger's pan scrolled the page).
    pub fn cancel(&mut self) {
        self.player.cancel();
    }

    /// A wheel turned by (dx, dy) points, as `WheelEvent` has it. Whether the player took it.
    pub fn wheel(&mut self, dx: f64, dy: f64) -> bool {
        self.player.wheel(dx, dy)
    }

    /// The canvas's size on the page, pixels (the screen's own), and its pixels per point.
    pub fn resize(&mut self, width: u32, height: u32, scale: f32) {
        self.player.resize(width, height, scale);
    }

    /// The canvas scrolled out of sight (or its page hidden), or into it.
    pub fn hide(&mut self, hidden: bool) {
        self.player.hide(hidden);
    }

    /// The player is full screen now, or not.
    pub fn fullscreen(&mut self, on: bool) {
        self.player.fullscreen(on);
    }

    /// When to draw it next: 0, at the next animation frame; milliseconds from now; −1, once
    /// something happens.
    pub fn wake(&mut self) -> Result<f64, JsError> {
        Ok(match self.player.wake().map_err(error)? {
            Wake::Now => 0.0,
            Wake::At(at) => at.saturating_duration_since(web_time::Instant::now()).as_secs_f64() * 1000.0,
            Wake::Idle => -1.0,
        })
    }

    /// Draw it now.
    pub fn draw(&mut self) -> Result<(), JsError> {
        self.player.draw(|| {}).map_err(error)
    }

    /// What it asks of the page since it was last asked, in turn: `["scene", name]` (its director
    /// to run the file's scene of that name), `["fullscreen", on]`.
    pub fn asks(&mut self) -> js_sys::Array {
        self.player
            .asks()
            .into_iter()
            .map(|ask| -> JsValue {
                match ask {
                    Ask::Scene(name) => js_sys::Array::of2(&"scene".into(), &name.into()).into(),
                    Ask::Fullscreen(on) => js_sys::Array::of2(&"fullscreen".into(), &on.into()).into(),
                }
            })
            .collect()
    }

    /// The cursor over it, as CSS names it.
    #[wasm_bindgen(getter)]
    pub fn cursor(&self) -> String {
        match self.player.cursor() {
            Cursor::Arrow => "default",
            Cursor::Hand => "pointer",
            Cursor::Hidden => "none",
        }
        .into()
    }

    /// The time shown, seconds.
    #[wasm_bindgen(getter)]
    pub fn time(&self) -> f64 {
        self.player.time()
    }

    #[wasm_bindgen(setter)]
    pub fn set_time(&mut self, t: f64) {
        self.player.seek(t);
    }

    /// The film's length so far, seconds.
    #[wasm_bindgen(getter)]
    pub fn duration(&self) -> f64 {
        self.player.duration()
    }

    #[wasm_bindgen(getter)]
    pub fn playing(&self) -> bool {
        self.player.playing()
    }

    /// Play from the time shown (from the start, at the end). Called from a click or a key, it
    /// lets the page sound: the film's sound plays with it.
    pub fn play(&mut self) {
        self.player.play();
    }

    pub fn pause(&mut self) {
        self.player.pause();
    }

    /// The scene it plays, as its director named it.
    #[wasm_bindgen(getter)]
    pub fn scene(&self) -> Option<String> {
        self.player.scene().map(str::to_owned)
    }

    /// The director's interactive objects in the frame shown (drawn in it, or with stops that
    /// stand for it): `{id, label, move, rotate, scale, …}`, the three what its viewer may do to
    /// it, and the rest as the director's note has it (points in scene units: see `objects` in
    /// the take's notes): `pivot` [x, y, z], `followers` [ids] and `follows` (id), which the
    /// player keeps itself, and `along`, `within`, `snap`, `step`, `target`, `tolerance`,
    /// `values`, `handles`, `at`, which its page does.
    pub fn objects(&self) -> Result<js_sys::Array, JsError> {
        let set = |o: &js_sys::Object, k: &str, v: JsValue| {
            let _ = js_sys::Reflect::set(o, &k.into(), &v);
        };
        let mut out = Vec::new();
        for object in self.player.objects() {
            let o = js_sys::Object::new();
            set(&o, "id", object.id.into());
            set(&o, "label", object.label.into());
            set(&o, "move", object.moves.into());
            set(&o, "rotate", object.rotate.into());
            set(&o, "scale", object.scale.into());
            let json = |v: String| js_sys::JSON::parse(&v).map_err(|_| error("an object's note is not JSON"));
            if let Some(p) = object.pivot {
                set(&o, "pivot", json(format!("{p:?}"))?);
            }
            if !object.followers.is_empty() {
                set(&o, "followers", json(format!("{:?}", object.followers))?);
            }
            if let Some(leader) = object.follows {
                set(&o, "follows", leader.into());
            }
            for (k, v) in &object.rest {
                set(&o, k, json(v.to_string())?);
            }
            out.push(JsValue::from(o));
        }
        Ok(out.into_iter().collect())
    }

    /// The topmost interactive object at (x, y), pixels from the canvas's top left: its id, or
    /// none. Each of its shapes as the convex hull of its control points or vertices as they
    /// show, grown by its stroke (a box, for a shape of thousands): a click in a notch of a
    /// concave shape, or just off a curve inside its control polygon, takes it too.
    pub fn pick(&self, x: f64, y: f64) -> Option<u32> {
        self.player.pick(x, y)
    }

    /// Every interactive object at (x, y), pixels from the canvas's top left, topmost first
    /// (each as `pick` finds it): a page that can't hold the topmost takes the next.
    #[wasm_bindgen(js_name = pickAll)]
    pub fn pick_all(&self, x: f64, y: f64) -> Vec<u32> {
        self.player.pick_all(x, y)
    }

    /// Object `id`'s bounds in the frame shown, as drawn (posed): [x0, y0, x1, y1], pixels from
    /// the canvas's top left; none if it isn't in that frame.
    pub fn bounds(&self, id: u32) -> Option<Vec<f32>> {
        self.player.bounds(id).map(|b| b.to_vec())
    }

    /// Hold object `id` moved by (dx, dy) canvas pixels, turned by `angle` radians (clockwise on
    /// the screen) and scaled by `scale`, about its centre in the frame shown, until `reset()`:
    /// each call replaces its pose. In 3D it moves in the picture's plane and turns about the
    /// line of sight. Whether it is in the frame shown. The page pauses the film first.
    pub fn pose(&mut self, id: u32, dx: f64, dy: f64, angle: f64, scale: f64) -> bool {
        self.player.pose(id, dx, dy, angle, scale)
    }

    /// Turn object `id` in 3D about its own centre as a trackball does, by a drag of (dx, dy)
    /// canvas pixels since the last call (a drag right turns its front right, down turns it
    /// down; across the object, about two radians): on top of its pose, until `reset()`.
    /// Whether it is in the frame shown.
    pub fn spin(&mut self, id: u32, dx: f64, dy: f64) -> bool {
        self.player.spin(id, dx, dy)
    }

    /// The viewer's turn of a 3D view's camera, on top of the scene's own in every frame drawn
    /// until `resetView()`: `yaw` radians round the world's up (z), `pitch` round the camera's
    /// own right, about the scene camera's focus. Each call replaces the last; the zoom stays.
    pub fn orbit(&mut self, yaw: f64, pitch: f64) {
        (self.view.yaw, self.view.pitch) = (yaw as f32, pitch as f32);
        self.player.orbit(Some(self.view));
    }

    /// The viewer's zoom of a 3D view: `factor` times closer than the scene's camera (1: as it
    /// is). Each call replaces the last; the turn stays.
    pub fn zoom(&mut self, factor: f64) {
        self.view.zoom = factor as f32;
        self.player.orbit(Some(self.view));
    }

    /// Turn the whole scene of a 3D view by `angle` radians about the world's axis `axis` (0, 1,
    /// 2: x, y, z) through the camera's focus, on top of the turns before it (as `turn` does an
    /// object), until `resetView()`; the orbit and zoom stay.
    #[wasm_bindgen(js_name = turnView)]
    pub fn turn_view(&mut self, axis: u32, angle: f64) -> Result<(), JsError> {
        let mut a = [0.0; 3];
        *a.get_mut(axis as usize).ok_or_else(|| error("an axis is 0, 1 or 2"))? = 1.0;
        self.view.turn = after(&turned([0.0; 3], a, angle as f32), &self.view.turn);
        self.player.orbit(Some(self.view));
        Ok(())
    }

    /// Let the viewer's turn and zoom go: the scene's own camera again.
    #[wasm_bindgen(js_name = resetView)]
    pub fn reset_view(&mut self) {
        self.view = Orbit::default();
        self.player.orbit(None);
    }

    /// Whether the frame shown is a 3D view's (`orbit` and `zoom` turn only those).
    #[wasm_bindgen(js_name = is3d)]
    pub fn is_3d(&self) -> bool {
        self.player.three_d()
    }

    /// Turn object `id` by `angle` radians about the world's axis `axis` (0, 1, 2: x, y, z)
    /// through its pivot or centre, on top of its pose and spin, its followers with it, until
    /// `reset()`. Whether it is in the frame shown (false for an axis past 2).
    pub fn turn(&mut self, id: u32, axis: u32, angle: f64) -> bool {
        self.player.turn(id, axis as usize, angle)
    }

    /// Show object `id`'s stop `index` (its frame with the object at its `values[index]`, as the
    /// director drew it) instead of the film's frame; none: the film's frame again. Until
    /// `reset()`. Whether the film has that stop.
    pub fn stop(&mut self, id: u32, index: Option<u32>) -> bool {
        self.player.stop(id, index)
    }

    /// Where (x, y), canvas pixels from its top left, is in the scene, through the camera of the
    /// frame shown: [x, y, z], scene units, on the scene's plane at height `z` (0 if none; a 2D
    /// film's plane). None: nothing shown yet, or that plane is edge on there.
    #[wasm_bindgen(js_name = toScene)]
    pub fn to_scene(&self, x: f64, y: f64, z: Option<f64>) -> Option<Vec<f32>> {
        self.player.to_scene(x, y, z.unwrap_or(0.0)).map(|p| p.to_vec())
    }

    /// Where the scene's point (x, y, z) (z: 0 if none) shows on the canvas, through the camera of
    /// the frame shown: [x, y], pixels from its top left. None: nothing shown yet, or it is
    /// behind the camera.
    #[wasm_bindgen(js_name = toCanvas)]
    pub fn to_canvas(&self, x: f64, y: f64, z: Option<f64>) -> Option<Vec<f32>> {
        self.player.to_canvas([x as f32, y as f32, z.unwrap_or(0.0) as f32]).map(|p| p.to_vec())
    }

    /// Draw part `part` (its records in order, from 0) of tagged object `id` from these cubic
    /// Béziers in scene units, until `reset()`: `points` x, y, z of four control points per
    /// cubic; `subpaths` [first, end, closed, 0] per subpath (cubic indices). It keeps its
    /// record's paint (fill and stroke), widths and place in the draw order, and its pose. Each
    /// call sets it again, in place while it fits. Empty `points` and `subpaths`: the part draws
    /// nothing. `pick`, `bounds` and `toCanvas`-based handles see it as drawn. Its cubics.
    #[wasm_bindgen(js_name = livePath)]
    pub fn live_path(&mut self, id: u32, part: u32, points: &[f64], subpaths: &[u32]) -> Result<u32, JsError> {
        self.player.live_path(id, part, bytemuck::cast_slice(points), bytemuck::cast_slice(subpaths)).map_err(error)
    }

    /// Draw part `part` of tagged object `id` from this mesh in scene units, until `reset()`:
    /// `points` and `normals` x, y, z and `uvs` u, v per vertex; `triangles` (empty: the same
    /// mesh, its vertices written in place), `outline` and `block` as a recorded mesh's; `rows`
    /// RGBA per vertex (empty: its record's own colors). It keeps its record's paint, texture
    /// (a colormap read by `uvs`), light, place in the draw order and pose. Empty `points`: the
    /// part draws nothing, its mesh kept to be written in place again. `pick`, `bounds` and
    /// `toCanvas`-based handles see it as drawn. Its raster count.
    #[wasm_bindgen(js_name = liveMesh)]
    #[allow(clippy::too_many_arguments)]
    pub fn live_mesh(&mut self, id: u32, part: u32, points: &[f32], normals: &[f32], uvs: &[f32], triangles: &[u32], outline: u32, block: u32, rows: &[f32]) -> Result<u32, JsError> {
        self.player.live_mesh(id, part, points, normals, uvs, triangles, outline, block, rows).map_err(error)
    }

    /// Draw part `part` of tagged object `id`, a point cloud, from these points in scene units,
    /// until `reset()`: `points` x, y, z per point. It keeps its record's paint, point size,
    /// place in the draw order and pose; written in place while there are as many. Empty
    /// `points`: the part draws nothing. `pick` and `bounds` see it as drawn. Its points.
    #[wasm_bindgen(js_name = livePoints)]
    pub fn live_points(&mut self, id: u32, part: u32, points: &[f32]) -> Result<u32, JsError> {
        self.player.live_points(id, part, points).map_err(error)
    }

    /// Colour part `part` of tagged object `id`, drawn from a live path, by subpath, until
    /// `reset()`: `fill` and `stroke` RGBA rows, one per subpath in order (NaN: the part's own;
    /// a subpath past the rows takes the part's own colours). Each subpath draws as a record
    /// of its own in the part's place; a new `livePath` keeps the rows, and new rows keep the
    /// path. Empty rows: one paint again. The Paper theme turns them as it does the film's.
    #[wasm_bindgen(js_name = liveColors)]
    pub fn live_colors(&mut self, id: u32, part: u32, fill: &[f32], stroke: &[f32]) -> Result<(), JsError> {
        self.player.live_colors(id, part, fill, stroke).map_err(error)
    }

    /// Restyle part `part` of tagged object `id`, until `reset()`: `values` fill RGBA, stroke
    /// RGBA and stroke width in scene units (nine), each NaN its record's own. A paint given any
    /// value is one colour, its rows (a gradient) let go. Empty: its own style again. The Paper
    /// theme turns these colours as it does the film's; `pick` and `bounds` see the width.
    #[wasm_bindgen(js_name = liveStyle)]
    pub fn live_style(&mut self, id: u32, part: u32, values: &[f32]) -> Result<(), JsError> {
        self.player.live_style(id, part, values).map_err(error)
    }

    /// Hide part `part` of tagged object `id` (one its live drawing doesn't use), or show it
    /// again, until `reset()`.
    #[wasm_bindgen(js_name = liveHide)]
    pub fn live_hide(&mut self, id: u32, part: u32, hidden: bool) {
        self.player.live_hide(id, part, hidden);
    }

    /// Let every pose go, a stop shown, and the live parts (`livePath`, `liveMesh`, `livePoints`, `liveHide`,
    /// `liveColors`, `liveStyle`):
    /// the objects drawn as the film has them.
    pub fn reset(&mut self) {
        self.player.reset();
    }

    /// The film's slides, for a page that steps through them: `[[start, end, title], …]`
    /// (seconds), its sections if it has several, else none.
    pub fn slides(&self) -> js_sys::Array {
        self.player.slide_list().into_iter().map(|(a, b, t)| -> JsValue { js_sys::Array::of3(&a.into(), &b.into(), &t.into()).into() }).collect()
    }

    /// The film's captions: `[[start, end, text], …]` (seconds), for a page showing them itself.
    pub fn captions(&self) -> js_sys::Array {
        self.player.caption_list().into_iter().map(|(a, b, t)| -> JsValue { js_sys::Array::of3(&a.into(), &b.into(), &t.into()).into() }).collect()
    }

    /// How fast it plays: 1 as made, 2 twice as fast.
    #[wasm_bindgen(getter)]
    pub fn rate(&self) -> f64 {
        self.player.rate()
    }

    #[wasm_bindgen(setter)]
    pub fn set_rate(&mut self, rate: f64) -> Result<(), JsError> {
        self.player.set_rate(rate).map_err(error)
    }

    /// Show the film as on paper (`true`: a light ground, dark ink, its hues kept) or as it was
    /// made. Its colors turn (each shape's paint, gradients, the background), before light: a lit
    /// surface's base color turns, and it is lit as made, its lit side the lighter. Images and
    /// textures keep their pixels.
    pub fn theme(&mut self, paper: bool) {
        self.player.theme(paper);
    }

    /// While playing, stop the clock at `t` seconds: paused there, at the last frame that begins
    /// before `t` (for a slide's end, its own last frame, not the next slide's first; `time` then
    /// reads that frame's start, within the slide). None (or no argument): no hold. A play from
    /// the hold, or past it, runs on; a seek back before it and a play stop there again.
    #[wasm_bindgen(js_name = holdAt)]
    pub fn hold_at(&mut self, t: Option<f64>) {
        self.player.hold_at(t);
    }

    /// Show the player's own controls (and what it flashes, and its keys' list), or not: a page
    /// drawing its own. Captions still show.
    pub fn face(&mut self, show: bool) {
        self.player.show_face(show);
    }

    /// The film's own size, its frames' (pixels): [width, height]; none before its first take.
    #[wasm_bindgen(getter)]
    pub fn film(&self) -> Option<Vec<u32>> {
        self.player.film().map(|(w, h)| vec![w, h])
    }
}
