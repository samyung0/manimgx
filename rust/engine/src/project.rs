//! The projector: takes, as their director sends them (`feed`: arrays, uploads, frames, notes),
//! the frame at any moment of them drawn on demand (`show`, then `encode`). A take is kept whole,
//! as sent — its arrays coded (see `pack`): the film, small — while its player holds only what the
//! frames drawn lately draw: a frame's shapes are made from their arrays when it is drawn, and
//! those drawn longest ago go past a budget. So a film of any length is watched in any order in
//! bounded memory. A newer take (the scene run again) replaces the one shown once it reaches the
//! moment shown, or ends: an edit never blanks the picture, nor loses the place. A take whose
//! scene failed replaces it only if it got there.
//!
//! A viewer may hold the director's interactive objects (`OWNERS`, see `take`): find one under the
//! pointer (`pick`), outline it (`bounds`) and pose it (`pose`: moved, turned, scaled, about its
//! centre or a pivot; `spin` and `turn`: in 3D), its followers posed with it, drawn so until the
//! poses are let go (`reset`); or show one of an object's stops (`stop`: a frame the director
//! drew with the object's value at one of its values, `STOP`). A viewer may also take a 3D view's
//! camera round its focus and closer (`orbit`), every frame seen so until it is let go
//! (`orbit(None)`). A page may draw an object's parts live, from shapes it makes as a viewer
//! moves a slider (`live_path`, `live_mesh`), or hide them (`live_hide`), until `reset`; the
//! pointer finds them as they are drawn. Where a pixel of the frame drawn last is in the scene,
//! and back: `to_scene`, `to_pixels`.
//!
//! It is the player's (see `player`): in a window and on a page's canvas alike.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::pack::{self, Kind};
use crate::render::{Camera, Frame, Gpu, IDENTITY, Mat34, Orbit, Player, Record, after, orbited, turned};
use crate::take::{self, Fields};

/// Bytes of shapes, brushes and textures a take's player holds: past it, what was drawn longest
/// ago goes, down to half (so the store packs what is left), made again from the take if drawn
/// again. A frame draws 1-20 MB (the example films).
const DRAWN: usize = 64 << 20;
/// Bytes of decoded arrays kept at hand: the bases the next versions are decoded against.
const DECODED: usize = 32 << 20;

/// A coded array as the projector keeps it: in the browser, in a buffer of the page's own,
/// outside the WebAssembly memory (so a take's length is bounded by the page's memory, not
/// WebAssembly's 4 GB); natively, in memory.
#[cfg(target_arch = "wasm32")]
type Blob = js_sys::Uint8Array;
#[cfg(not(target_arch = "wasm32"))]
type Blob = Box<[u8]>;

#[cfg(target_arch = "wasm32")]
fn blob(bytes: &[u8]) -> Blob {
    js_sys::Uint8Array::from(bytes)
}
#[cfg(not(target_arch = "wasm32"))]
fn blob(bytes: &[u8]) -> Blob {
    bytes.into()
}

#[cfg(target_arch = "wasm32")]
fn bytes(blob: &Blob) -> std::borrow::Cow<'_, [u8]> {
    blob.to_vec().into()
}
#[cfg(not(target_arch = "wasm32"))]
fn bytes(blob: &Blob) -> std::borrow::Cow<'_, [u8]> {
    (&blob[..]).into()
}

/// The records of a frame that make the director's interactive objects: runs of them (first
/// record, records, object id), in the order they are drawn.
type Owners = Arc<[[u32; 3]]>;

/// A frame of a take: one of its distinct frames, or a stop of an object's (`STOP`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum At {
    Line(usize),     // its distinct frames' (`shots`)
    Stop(u32, u32), // object, stop
}

/// A distinct frame of a take: shown from frame `first` until the next one's (a stop: the frame
/// it stands for); its view and
/// records array, its cameras' (key, width, height, view, records array), and its interactive
/// objects' records.
struct Shot {
    first: u32,
    view: Vec<u8>,
    records: u64,
    cameras: Vec<(u64, u32, u32, Vec<u8>, u64)>,
    owners: Owners,
}

/// A take's arrays as sent: coded, all kept (they are the take), each decoded when a frame needs
/// it, its chain's bases first, the latest kept at hand.
#[derive(Default)]
struct Pack {
    arrays: HashMap<u64, Coded>,
    decoded: HashMap<u64, (Arc<Vec<u8>>, u64)>, // immutable bytes and when last used
    held: usize,
    clock: u64,
}

struct Coded {
    kind: Kind,
    mode: u8,
    base: u64,
    depth: u8,
    blob: Blob,
}

impl Pack {
    fn add(&mut self, f: &mut Fields) -> Result<(), String> {
        let (key, base, kind, mode, data) = (f.u64()?, f.u64()?, Kind::from_u8(f.u8()?)?, f.u8()?, f.string()?);
        crate::check_key(key)?;
        if self.arrays.contains_key(&key) { return Err("an array key is immutable within a take".into()); }
        // The writer sends every base first, once, and cuts each dependency chain at DEPTH.
        // Enforcing that DAG on receipt keeps lazy decoding bounded and rules out cycles.
        let depth = match mode {
            pack::ALONE if base == 0 => 0,
            pack::ALONE => return Err("an independent array cannot have a base".into()),
            pack::FIRST | pack::SECOND | pack::TAIL => {
                let parent = self.arrays.get(&base).ok_or("an array's base must precede it")?;
                if parent.kind != kind { return Err("an array and its base have different kinds".into()); }
                if mode == pack::SECOND && parent.base == 0 { return Err("an array's second base is missing".into()); }
                if parent.depth >= pack::DEPTH { return Err("an array's dependency chain is too deep".into()); }
                parent.depth + 1
            }
            _ => return Err(format!("unknown array coding {mode}")),
        };
        self.arrays.insert(key, Coded { kind, mode, base, depth, blob: blob(data) });
        Ok(())
    }

    /// An array's bytes (as the take carries it).
    fn get(&mut self, key: u64) -> Result<Arc<Vec<u8>>, String> {
        self.clock += 1;
        if let Some((data, used)) = self.decoded.get_mut(&key) {
            *used = self.clock;
            return Ok(data.clone());
        }
        let c = self.arrays.get(&key).ok_or("the take names an array it never sent")?;
        let (kind, mode, base_key, coded) = (c.kind, c.mode, c.base, bytes(&c.blob).into_owned());
        let base = if base_key != 0 { Some(self.get(base_key)?) } else { None };
        let older = match mode {
            pack::SECOND => Some(self.get(self.arrays.get(&base_key).map_or(0, |b| b.base))?),
            _ => None,
        };
        let data = Arc::new(pack::decode(kind, mode, &coded, base.as_deref().map(|b| &b[..]), older.as_deref().map(|o| &o[..]))?);
        self.held += data.len();
        self.decoded.insert(key, (data.clone(), self.clock));
        if self.held > DECODED {
            // the least recently used, down to half
            let mut by_use: Vec<(u64, u64)> = self.decoded.iter().map(|(&k, (_, used))| (*used, k)).collect();
            by_use.sort_unstable();
            for (_, k) in by_use {
                if self.held <= DECODED / 2 {
                    break;
                }
                if let Some((d, _)) = self.decoded.remove(&k) {
                    self.held -= d.len();
                }
            }
        }
        Ok(data)
    }
}

/// How an upload is made from its arrays.
enum Recipe {
    Path { centroid_area: [f32; 6], points: u64, subpaths: u64, grown: Vec<(u32, u64, bool)>, applied: usize },
    Points(u64),
    Mesh { outline: u32, block: u32, arrays: [u64; 4] },
    Rows(u64),
    Texture { width: u32, height: u32, rgba: u64 },
}

impl Recipe {
    /// Put the shape (brush, texture) `key` into the player.
    fn make(&mut self, key: u64, frame: u32, pack: &mut Pack, player: &mut Player) -> Result<(), String> {
        if !matches!(self, Recipe::Path { .. }) && player.has(key) {
            return Ok(());
        }
        match self {
            Recipe::Path { centroid_area, points, subpaths, grown, applied } => {
                // A shot sees only growth that had arrived when it was recorded. The
                // path's bounds, joints and closure belong to that version too: cropping
                // a fully grown path's curve window cannot recover its earlier picture.
                let wanted = grown.partition_point(|&(first, _, _)| first <= frame);
                if !player.has(key) || *applied > wanted {
                    player.evict(&[key]);
                    player.add_path(key, &pack.get(*points)?, &pack.get(*subpaths)?, *centroid_area)?;
                    *applied = 0;
                }
                for &(_, tail, closed) in &grown[*applied..wanted] {
                    player.grow_path(key, &pack.get(tail)?, closed)?;
                    *applied += 1;
                }
            }
            Recipe::Points(data) => player.add_points(key, &pack.get(*data)?)?,
            Recipe::Mesh { outline, block, arrays: [points, uvs, normals, triangles] } => {
                // the take's float32s, as the player takes them (which rounds them back: exactly)
                let mut wide = |key: u64| -> Result<Vec<u8>, String> {
                    let f: Vec<f32> = bytemuck::pod_collect_to_vec(&pack.get(key)?);
                    Ok(bytemuck::cast_slice(&f.iter().map(|&x| x as f64).collect::<Vec<f64>>()).to_vec())
                };
                let (p, uv, n) = (wide(*points)?, wide(*uvs)?, wide(*normals)?);
                player.add_mesh(key, &p, &uv, &n, &pack.get(*triangles)?, *outline, *block)?;
            }
            Recipe::Rows(data) => player.add_rows(key, &pack.get(*data)?)?,
            Recipe::Texture { width, height, rgba } => player.add_texture(key, *width, *height, &pack.get(*rgba)?)?,
        }
        Ok(())
    }
}

/// A take as the projector holds it: its arrays, how its uploads are made of them, its distinct
/// frames, its player (what the frames drawn lately draw, on the GPU), and whether its director
/// has finished it (or its scene failed).
pub(crate) struct Take {
    pub(crate) number: u32,
    pub(crate) size: (u32, u32), // its frames' own size (from START)
    pub(crate) player: Player,
    pack: Pack,
    recipes: HashMap<u64, Recipe>,
    shots: Vec<Shot>,
    stops: HashMap<(u32, u32), Shot>, // by object and stop
    owners: Owners, // the interactive objects' records in the frames now coming (OWNERS)
    used: HashMap<u64, u64>, // a key the player holds → the draw that last drew it
    draws: u64,
    pub(crate) frames: u32,
    pub(crate) fps: f64,
    pub(crate) ended: bool,
    failed: bool,
}

impl Take {
    /// One complete, successful recording, decoded by the same projector as a window or page.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn read(stream: &[u8]) -> Result<Self, String> {
        let mut projector = Projector::default();
        projector.feed(stream)?;
        if !projector.pending.is_empty() { return Err("a message of the take ends early".into()); }
        if projector.takes != 1 { return Err("a recording must contain exactly one take".into()); }
        let take = projector.shown.unwrap();
        if !take.ended || take.failed { return Err("the take did not end successfully".into()); }
        if take.frames == 0 || take.size.0 == 0 || take.size.1 == 0 || !take.fps.is_finite() || take.fps <= 0.0 {
            return Err("a take needs frames, positive dimensions, and a finite positive frame rate".into());
        }
        Ok(take)
    }

    /// A recording's exact integer frame, including holds; every upload uses the projector's
    /// existing recipes and bounded decoded-array cache.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn frame_views(&mut self, frame: u32) -> Result<Vec<Frame>, String> {
        if frame >= self.frames { return Err(format!("frame {frame} is outside the take's {} frames", self.frames)); }
        self.views(At::Line(self.shot(frame).ok_or("the take has no recorded frames")?))
    }

    /// Each recorded shot's first frame and repeat count, without expanding its held frames.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn timeline(&self) -> Vec<(u32, u32)> {
        self.shots.iter().enumerate().map(|(i, shot)| (shot.first, self.shots.get(i + 1).map_or(self.frames, |next| next.first) - shot.first)).collect()
    }

    /// Its frame at `time` seconds (the last, past its end).
    pub(crate) fn frame(&self, time: f64) -> u32 {
        ((time * self.fps + 1e-6).floor().max(0.0) as u32).min(self.frames.saturating_sub(1))
    }

    /// Whether it has the frame at `time`.
    fn has(&self, time: f64) -> bool {
        f64::from(self.frames) > (time * self.fps + 1e-6).floor()
    }

    /// Its shot showing `frame` (the last, past its end).
    fn shot(&self, frame: u32) -> Option<usize> {
        let last = self.shots.len().checked_sub(1)?;
        Some(self.shots.partition_point(|s| s.first <= frame).saturating_sub(1).min(last))
    }

    /// The frame `at` (a shot, or a stop).
    fn at(&self, at: At) -> Option<&Shot> {
        match at {
            At::Line(i) => self.shots.get(i),
            At::Stop(id, k) => self.stops.get(&(id, k)),
        }
    }

    /// Frame `at`'s views (its cameras', then the frame), everything they draw in the player.
    fn views(&mut self, at: At) -> Result<Vec<Frame>, String> {
        let Take { shots, stops, pack, player, recipes, used, .. } = self;
        let shot = match at {
            At::Line(i) => &shots[i],
            At::Stop(id, k) => stops.get(&(id, k)).ok_or("the take has no such stop")?,
        };
        let mut cameras = Vec::with_capacity(shot.cameras.len());
        for (key, width, height, view, records) in &shot.cameras {
            cameras.push((*key, *width, *height, view.clone(), pack.get(*records)?.to_vec()));
        }
        let frames = player.views(&shot.view, &pack.get(shot.records)?, cameras)?;
        self.draws += 1;
        for frame in &frames {
            for keys in take::slots(bytemuck::cast_slice(&frame.records)) {
                for key in keys.into_iter().filter(|&k| k != 0) {
                    if let Some(recipe) = recipes.get_mut(&key) {
                        recipe.make(key, shot.first, pack, player)?;
                    }
                    used.insert(key, self.draws);
                }
            }
        }
        if player.held() > DRAWN {
            // what was drawn longest ago goes, down to half: the store then packs itself
            let mut by_use: Vec<(u64, u64)> = used.iter().filter(|&(_, &d)| d != self.draws).map(|(&k, &d)| (d, k)).collect();
            by_use.sort_unstable();
            for chunk in by_use.chunks(64) {
                if player.held() <= DRAWN / 2 {
                    break;
                }
                let keys: Vec<u64> = chunk.iter().map(|&(_, k)| k).collect();
                player.evict(&keys);
                for k in &keys {
                    used.remove(k);
                }
            }
        }
        Ok(frames)
    }
}

/// A note, as the projector hands it on with the number of the take it belongs to (0: none yet):
/// the director's JSON, or a take's sound (an audio file).
pub(crate) enum Note {
    Json(String),
    Sound(Vec<u8>),
}

/// How many see-through fragments a frame drawn through the lists appended, read back after the
/// frame (asynchronously: a frame never waits for it): more than they had room for, and the
/// lists grow, and the frame shown is drawn again (`settle`).
#[derive(Default)]
struct Count {
    buffer: Option<wgpu::Buffer>,
    read: std::sync::Arc<std::sync::atomic::AtomicBool>, // mapped: the count can be read
    of: Option<(u32, u64)>,                              // being read: of this take, its lists' room then
    copied: bool,                                        // the last frame encoded copies it
}

/// What reading back a frame's see-through count says (`Projector::settle`).
#[derive(PartialEq, Eq)]
pub(crate) enum Settled {
    Nothing,
    Waiting, // the count is on its way: settle again
    Redraw,  // the lists grew: draw the frame shown again
}

/// Takes: the one shown, and a newer one coming in beside it.
#[derive(Default)]
pub(crate) struct Projector {
    pub(crate) shown: Option<Take>,
    pub(crate) coming: Option<Take>, // until it reaches the moment shown, or ends
    drawn: Option<(u32, At, (u32, u32))>, // the take, frame and size last drawn
    takes: u32,                      // takes begun
    pending: Vec<u8>,                // the start of a message still arriving
    count: Count,
    poses: HashMap<u32, Mat34>,      // the viewer's, by object: placements of the world
    held: Option<(Frame, Owners)>,   // the frame last drawn, unposed, if it has interactive objects
    turn: Option<Orbit>,             // the viewer's on a 3D view's camera
    stop: Option<(u32, u32)>,        // the object's stop shown instead of the film's frame
    seen: Option<(Vec<f32>, u32)>,   // the view last drawn (as drawn), and the film's frame then
    pub(crate) three_d: bool,        // the frame last drawn is a 3D view's
    paper: bool,                     // its colors shown as on paper (`theme`)
    live: Live,                      // the page's, by object part, until `reset`
}

/// Objects' parts (an object's records in a frame, in order, from 0) as the page draws them,
/// until `reset`: each from a shape of its own, or hidden; restyled; a live path's subpaths
/// each in a colour of its own.
#[derive(Default)]
struct Live {
    shapes: HashMap<(u32, u32), LiveShape>,
    hidden: HashSet<(u32, u32)>,
    keys: u64,                                               // live keys made
    paths: HashMap<(u32, u32), (Vec<[f64; 3]>, Vec<[u32; 4]>)>, // a live path's points and subpaths, for its pieces
    styles: HashMap<(u32, u32), Style>,
    colors: HashMap<(u32, u32), Colors>,
}

/// A part's style as the page sets it (`live_style`): fill and stroke RGBA, stroke width in
/// scene units; NaN: the record's own.
#[derive(Clone, Copy)]
struct Style {
    fill: [f32; 4],
    stroke: [f32; 4],
    width: f32,
}

/// The values `live_style` takes: fill RGBA, stroke RGBA, stroke width.
pub(crate) const STYLE: usize = 9;

/// A live path's colours by subpath (`live_colors`): RGBA rows (NaN: the part's own), and its
/// pieces, a path for each subpath (`keys` the shapes made, the first `counts.len()` drawn,
/// each of its count of curves).
#[derive(Default)]
struct Colors {
    fill: Vec<[f32; 4]>,
    stroke: Vec<[f32; 4]>,
    keys: Vec<u64>,
    counts: Vec<u32>,
}

/// A live part's shape in the take's player: `key` (its rows', if it has its own, `key + 1`),
/// `count` curves or raster items (0: it draws nothing), `rows` (0: its record's own).
#[derive(Clone, Copy)]
struct LiveShape {
    key: u64,
    count: u32,
    rows: u64,
}

/// Live shapes' keys: this bit and an even count (the next odd key for its rows). A take's keys
/// are content digests, never made so but by a 2^-62 chance, and are never live.
const LIVE: u64 = 1 << 62;

impl Live {
    fn is_empty(&self) -> bool {
        self.shapes.is_empty() && self.hidden.is_empty() && self.styles.is_empty() && self.colors.is_empty()
    }

    /// Whether object `id`'s part `part` is drawn.
    fn shows(&self, id: u32, part: u32) -> bool {
        !self.hidden.contains(&(id, part)) && self.shapes.get(&(id, part)).is_none_or(|s| s.count > 0)
    }

    /// Record `r`, object `id`'s part `part`, as the page draws it, onto `out`: none (hidden),
    /// itself or its live shape, restyled, or a record per subpath of its live path in that
    /// subpath's colours.
    fn records(&self, r: &Record, id: u32, part: u32, out: &mut Vec<Record>) {
        if !self.shows(id, part) {
            return;
        }
        let shape = self.shapes.get(&(id, part));
        let style = self.styles.get(&(id, part));
        let styled = |r: Record| style.map_or(r, |s| r.restyled(s.fill, s.stroke, s.width));
        match self.colors.get(&(id, part)).filter(|c| !c.counts.is_empty()) {
            Some(c) => {
                for (k, (&key, &count)) in c.keys.iter().zip(&c.counts).enumerate() {
                    let row = |rows: &[[f32; 4]]| rows.get(k).copied().unwrap_or([f32::NAN; 4]);
                    out.push(styled(r.live(key, count, 0)).restyled(row(&c.fill), row(&c.stroke), f32::NAN));
                }
            }
            None => out.push(styled(shape.map_or(*r, |s| r.live(s.key, s.count, s.rows)))),
        }
    }

    /// A new live key.
    fn new_key(&mut self) -> u64 {
        self.keys += 2;
        LIVE | self.keys
    }

    /// The live key of object `id`'s part `part`: its own, or a new one.
    fn key(&mut self, id: u32, part: u32) -> u64 {
        match self.shapes.get(&(id, part)) {
            Some(s) => s.key,
            None => self.new_key(),
        }
    }

    /// Every live key made that a shape may hold.
    fn all_keys(&self) -> Vec<u64> {
        let shapes = self.shapes.values().flat_map(|s| [s.key, s.key + 1]);
        shapes.chain(self.colors.values().flat_map(|c| c.keys.iter().copied())).collect()
    }
}

/// The fields of a FRAME after its repeat count (and of a STOP after its frame): a shot from
/// frame `first`.
fn shot(f: &mut Fields, first: u32, owners: Owners) -> Result<Shot, String> {
    let (view, records) = (f.string()?.to_vec(), f.u64()?);
    let mut cameras = Vec::new();
    for _ in 0..f.u32()? {
        cameras.push((f.u64()?, f.u32()?, f.u32()?, f.string()?.to_vec(), f.u64()?));
    }
    Ok(Shot { first, view, records, cameras, owners })
}

impl Projector {
    /// Take in the next bytes of the stream: the notes among them, each with its take's number.
    pub(crate) fn feed(&mut self, chunk: &[u8]) -> Result<Vec<(u32, Note)>, String> {
        let mut notes = Vec::new();
        if self.pending.is_empty() {
            // read in place; keep what a message cut off
            let (messages, used) = take::messages(chunk);
            let result = messages.iter().try_for_each(|m| self.message(m, &mut notes));
            self.pending.extend_from_slice(&chunk[used..]);
            return result.map(|()| notes);
        }
        // a message arriving in pieces (an image, the sound) is read once it is whole: each piece
        // is only appended until then
        self.pending.extend_from_slice(chunk);
        let whole = self.pending.get(..4).is_some_and(|n| self.pending.len() >= 4 + u32::from_le_bytes(n.try_into().unwrap()) as usize);
        if !whole {
            return Ok(notes);
        }
        let pending = std::mem::take(&mut self.pending);
        let (messages, used) = take::messages(&pending);
        let result = messages.iter().try_for_each(|m| self.message(m, &mut notes));
        self.pending = pending[used..].to_vec();
        result.map(|()| notes)
    }

    fn message(&mut self, message: &[u8], notes: &mut Vec<(u32, Note)>) -> Result<(), String> {
        let mut f = Fields(message);
        let op = f.u8()?;
        if op == 0 {
            return Err("unversioned takes are unsupported; record the scene again with this version of ManimGX".into());
        }
        if op == take::START {
            let format = f.u32()?;
            if format != take::VERSION { return Err(format!("unsupported take format {format}; this engine reads format {}", take::VERSION)); }
            let (width, height, fps) = (f.u32()?, f.u32()?, f.f64()?);
            if width == 0 || height == 0 || !fps.is_finite() || fps <= 0.0 { return Err("a take needs positive dimensions and a finite positive frame rate".into()); }
            self.takes += 1;
            let fresh = Take { number: self.takes, size: (width, height), player: Player::new(width, height, 4), pack: Pack::default(), recipes: HashMap::new(), shots: Vec::new(), stops: HashMap::new(), owners: Owners::default(), used: HashMap::new(), draws: 0, frames: 0, fps, ended: false, failed: false };
            // the first take is shown at once; a later one comes in beside it
            match self.shown {
                None => self.shown = Some(fresh),
                Some(_) => self.coming = Some(fresh),
            }
            return Ok(());
        }
        let newest = self.coming.as_mut().or(self.shown.as_mut());
        if op == take::NOTE || op == take::SOUND {
            // a note belongs to the newest take (0: none yet)
            let bytes = f.string()?;
            notes.push((newest.map_or(0, |t| t.number), if op == take::NOTE { Note::Json(String::from_utf8_lossy(bytes).into_owned()) } else { Note::Sound(bytes.to_vec()) }));
            return Ok(());
        }
        let Some(t) = newest else { return Err("a take begins with START".into()) };
        if t.ended { return Err("a take cannot change after END".into()); }
        // filed, not made: a frame makes what it draws when it is drawn
        let recipe = match op {
            take::ARRAY => return t.pack.add(&mut f),
            take::END => {
                (t.ended, t.failed) = (true, f.u8()? != 0);
                return Ok(());
            }
            take::PATH => (f.u64()?, Recipe::Path { centroid_area: f.f32s()?, points: f.u64()?, subpaths: f.u64()?, grown: Vec::new(), applied: 0 }),
            take::POINTS => (f.u64()?, Recipe::Points(f.u64()?)),
            take::MESH => (f.u64()?, Recipe::Mesh { outline: f.u32()?, block: f.u32()?, arrays: [f.u64()?, f.u64()?, f.u64()?, f.u64()?] }),
            take::ROWS => (f.u64()?, Recipe::Rows(f.u64()?)),
            take::TEXTURE => (f.u64()?, Recipe::Texture { width: f.u32()?, height: f.u32()?, rgba: f.u64()? }),
            take::ENVIRONMENT => {
                // made at once: the player keeps its environments (the views that show one name it)
                let (id, width, height, rgbe) = (f.u32()?, f.u32()?, f.u32()?, f.u64()?);
                return t.player.add_environment(id, width, height, &t.pack.get(rgbe)?);
            }
            take::GROW => {
                let (key, closed, tail) = (f.u64()?, f.u8()? != 0, f.u64()?);
                if let Some(Recipe::Path { grown, .. }) = t.recipes.get_mut(&key) {
                    grown.push((t.frames, tail, closed));
                }
                return Ok(());
            }
            take::OWNERS => {
                let runs: Vec<[u32; 3]> = (0..f.u32()?).map(|_| Ok([f.u32()?, f.u32()?, f.u32()?])).collect::<Result<_, String>>()?;
                t.owners = runs.into();
                return Ok(());
            }
            take::FRAME => {
                let repeat = f.u32()?;
                if repeat == 0 { return Err("a recorded frame needs a positive repeat count".into()); }
                let frames = t.frames.checked_add(repeat).ok_or("the take has too many frames")?;
                t.shots.push(shot(&mut f, t.frames, t.owners.clone())?);
                t.frames = frames;
                return Ok(());
            }
            take::STOP => {
                let (id, index, frame) = (f.u32()?, f.u32()?, f.u32()?);
                t.stops.insert((id, index), shot(&mut f, frame, t.owners.clone())?);
                return Ok(());
            }
            op => return Err(format!("unknown message {op} in the take")),
        };
        t.recipes.insert(recipe.0, recipe.1);
        Ok(())
    }

    /// What is drawn of take `t` at `time`: the stop shown, if it has it, or the shot then.
    fn at(stop: Option<(u32, u32)>, t: &Take, time: f64) -> Option<At> {
        let line = t.shot(t.frame(time))?;
        Some(match stop {
            Some((id, k)) if t.stops.contains_key(&(id, k)) => At::Stop(id, k),
            _ => At::Line(line),
        })
    }

    /// The take shown at `time` seconds: the coming one replaces it once it has that moment, or
    /// has ended short of it — unless its scene failed, and then it is dropped (the shown one
    /// stays, and so the place). Returns its number (0: none yet).
    pub(crate) fn show(&mut self, time: f64) -> u32 {
        if let Some(coming) = &self.coming {
            if coming.has(time) || (coming.ended && !coming.failed) {
                self.shown = self.coming.take();
                self.live = Live::default(); // its shapes were the old take's player's
            } else if coming.failed {
                self.coming = None;
            }
        }
        self.shown.as_ref().map_or(0, |t| t.number)
    }

    /// Whether the frame at `time`, at `size`, is what was drawn last (nothing to draw again).
    pub(crate) fn drawn(&self, time: f64, size: (u32, u32)) -> bool {
        let Some(t) = self.shown.as_ref() else { return true };
        Self::at(self.stop, t, time).is_none_or(|at| self.drawn == Some((t.number, at, size)))
    }

    /// Draw the frame at `time` of the shown take at `size` (its proportions; a view is
    /// resolution-free but for its size in pixels) into its player's frame: the commands (None:
    /// no frame to draw yet). Its see-through count is read back once they are submitted
    /// (`submitted`, then `settle`).
    pub(crate) fn encode(&mut self, gpu: &mut Gpu, time: f64, size: (u32, u32)) -> Result<Option<wgpu::CommandEncoder>, String> {
        let Some(t) = self.shown.as_mut() else { return Ok(None) };
        let Some(at) = Self::at(self.stop, t, time) else { return Ok(None) };
        if (t.player.width, t.player.height) != size {
            (t.player.width, t.player.height, t.player.targets) = (size.0, size.1, None);
        }
        t.player.paper(self.paper);
        let views = t.views(at)?;
        let owners = t.at(at).expect("drawn").owners.clone();
        let mut views = resized(&views, t.size, size);
        if let Some(turn) = &self.turn {
            orbited(&mut views.to_mut().last_mut().expect("a shot's frame").view, turn);
        }
        self.three_d = views.last().is_some_and(|f| f.view.get(39).is_some_and(|&x| x > 0.5));
        self.seen = views.last().map(|f| (f.view.clone(), t.frame(time)));
        let views = hold(&mut self.held, &self.poses, &self.live, views, owners);
        let (mut encoder, _, composited) = t.player.encode(gpu, &views)?;
        self.drawn = Some((t.number, at, size));
        // the count is read for one frame at a time: the next is checked once it is in
        let count = &mut self.count;
        count.copied = false;
        if let Some(lists) = t.player.lists.as_ref().filter(|_| composited && count.of.is_none()) {
            let buffer = count.buffer.get_or_insert_with(|| {
                let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
                gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("count"), size: crate::render::COUNT_BYTES, usage, mapped_at_creation: false })
            });
            encoder.copy_buffer_to_buffer(&lists.appended, 0, buffer, 0, Some(crate::render::COUNT_BYTES));
            (count.of, count.copied) = (Some((t.number, lists.capacity)), true);
        }
        Ok(Some(encoder))
    }

    /// The commands of the last `encode` were submitted: its count, if it copied one, is read.
    pub(crate) fn submitted(&mut self) {
        let count = &mut self.count;
        if let Some(buffer) = count.buffer.as_ref().filter(|_| std::mem::take(&mut count.copied)) {
            let read = count.read.clone();
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| read.store(result.is_ok(), std::sync::atomic::Ordering::Release));
        }
    }

    /// Read the see-through count of the frame last drawn through the lists, once it is back:
    /// if the lists overflowed they grow, and the frame shown is to be drawn again.
    pub(crate) fn settle(&mut self, gpu: &Gpu) -> Result<Settled, String> {
        let Some((take, capacity)) = self.count.of else { return Ok(Settled::Nothing) };
        if !self.count.read.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(Settled::Waiting);
        }
        let buffer = self.count.buffer.as_ref().expect("counted");
        let appended = crate::render::count(&buffer.slice(..).get_mapped_range().map_err(|e| e.to_string())?);
        buffer.unmap();
        self.count.of = None;
        self.count.read.store(false, std::sync::atomic::Ordering::Release);
        let Some(t) = self.shown.as_mut().filter(|t| t.number == take) else { return Ok(Settled::Nothing) };
        if t.player.overflowed(gpu, appended, capacity) {
            self.drawn = None;
            return Ok(Settled::Redraw);
        }
        Ok(Settled::Nothing)
    }
}

/// A shot's views as drawn: its interactive objects' records as the page and the viewer have
/// them (drawn live or hidden, then posed), the frame kept as the film has it (`held`) for the
/// viewer's pointer, which sees them the same way (`Projector::object`).
fn hold<'a>(held: &mut Option<(Frame, Owners)>, poses: &HashMap<u32, Mat34>, live: &Live, mut views: std::borrow::Cow<'a, [Frame]>, owners: Owners) -> std::borrow::Cow<'a, [Frame]> {
    *held = None;
    if owners.is_empty() {
        return views;
    }
    let frame = views.last().expect("a shot's frame").clone();
    if !poses.is_empty() || !live.is_empty() {
        let records = &mut views.to_mut().last_mut().expect("a shot's frame").records;
        let mut owned = vec![None; records.len()];
        for (k, id, part) in parts(&owners, records.len()) {
            owned[k] = Some((id, part));
        }
        let mut drawn = Vec::with_capacity(records.len());
        for (r, owner) in records.iter().zip(owned) {
            let Some((id, part)) = owner else {
                drawn.push(*r);
                continue;
            };
            let from = drawn.len();
            live.records(r, id, part, &mut drawn);
            if let Some(t) = poses.get(&id) {
                drawn[from..].iter_mut().for_each(|r| *r = r.posed(t));
            }
        }
        *records = drawn;
    }
    *held = Some((frame, owners));
    views
}

/// Each record of `owners`' runs that a frame of `n` records has, with its object and its part
/// (its place among that object's records).
fn parts(owners: &[[u32; 3]], n: usize) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
    let mut seen: HashMap<u32, u32> = HashMap::new();
    owners.iter().flat_map(move |&[first, count, id]| (first as usize..(first as usize + count as usize).min(n)).map(move |k| (k, id))).map(move |(k, id)| {
        let part = seen.entry(id).or_insert(0);
        *part += 1;
        (k, id, *part - 1)
    })
}

impl Projector {
    /// The interactive objects in the frame last drawn, in the order they are drawn (those with
    /// a part shown).
    pub(crate) fn objects(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        let Some((frame, owners)) = self.held.as_ref() else { return ids };
        for (_, id, part) in parts(owners, frame.records.len()) {
            if !ids.contains(&id) && self.live.shows(id, part) {
                ids.push(id);
            }
        }
        ids
    }

    /// Object `id`'s records in the frame last drawn, as drawn (live, posed), and its camera.
    fn object(&self, id: u32) -> Option<(Vec<Record>, Camera, &Player)> {
        let (records, camera, player) = self.unposed(id)?;
        let records = match self.poses.get(&id) {
            Some(t) => records.iter().map(|r| r.posed(t)).collect(),
            None => records,
        };
        Some((records, camera, player))
    }

    /// Object `id`'s bounds in the frame last drawn, as drawn: [x0, y0, x1, y1], pixels of the
    /// frame (rows down): its shapes as they show, with their strokes' reach.
    pub(crate) fn bounds(&self, id: u32) -> Option<[f32; 4]> {
        let (records, camera, player) = self.object(id)?;
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for r in &records {
            let (corners, reach) = player.store.outline(&camera, r)?;
            for [x, y] in corners {
                b = [b[0].min(x - reach), b[1].min(y - reach), b[2].max(x + reach), b[3].max(y + reach)];
            }
        }
        Some(b)
    }

    /// The topmost interactive object at (x, y), pixels of the frame last drawn (rows down): the
    /// last drawn whose shapes, as they show, hold the point (within their hull).
    pub(crate) fn pick(&self, x: f32, y: f32) -> Option<u32> {
        self.objects().into_iter().rev().find(|&id| self.holds(id, x, y))
    }

    /// Every interactive object at (x, y), topmost first (`pick`'s, each).
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn pick_all(&self, x: f32, y: f32) -> Vec<u32> {
        self.objects().into_iter().rev().filter(|&id| self.holds(id, x, y)).collect()
    }

    /// Whether object `id`'s shapes, as they show, hold (x, y) (within their hull).
    fn holds(&self, id: u32, x: f32, y: f32) -> bool {
        self.object(id).is_some_and(|(records, camera, player)| records.iter().any(|r| player.store.outline(&camera, r).is_some_and(|(corners, reach)| within(&corners, reach, [x, y]))))
    }

    /// Object `id`'s records in the frame last drawn, as drawn but unposed (live, its hidden
    /// parts left out), and that frame's camera and player.
    fn unposed(&self, id: u32) -> Option<(Vec<Record>, Camera, &Player)> {
        let (frame, owners) = self.held.as_ref()?;
        let player = &self.shown.as_ref()?.player;
        let mut records = Vec::new();
        for (k, _, part) in parts(owners, frame.records.len()).filter(|&(_, o, _)| o == id) {
            self.live.records(&frame.records[k], id, part, &mut records);
        }
        (!records.is_empty()).then(|| (records, Camera::new(&frame.view), player))
    }

    /// What object `id` turns about, unposed: `pivot` (a point of the scene), or else its centre.
    fn centre(&self, id: u32, pivot: Option<[f32; 3]>) -> Option<[f32; 3]> {
        if pivot.is_some() {
            return self.unposed(id).and(pivot);
        }
        let (records, _, player) = self.unposed(id)?;
        let [lo, hi] = player.store.world_bounds(&records)?;
        Some([0, 1, 2].map(|i| (lo[i] + hi[i]) / 2.0))
    }

    /// Hold object `id` and its `followers` placed by `t`.
    fn hold_pose(&mut self, id: u32, t: Mat34, followers: &[u32]) {
        for &o in std::iter::once(&id).chain(followers) {
            self.poses.insert(o, t);
        }
        self.drawn = None;
    }

    /// Pose object `id` as the viewer holds it: moved by (dx, dy) pixels of the frame last drawn,
    /// turned by `angle` radians (clockwise) and scaled by `scale` about `pivot` (a point of the
    /// scene) or else its centre, as it is without a pose; its `followers` placed the same.
    /// Whether it is in that frame.
    pub(crate) fn pose(&mut self, id: u32, by: [f32; 2], angle: f32, scale: f32, pivot: Option<[f32; 3]>, followers: &[u32]) -> bool {
        let Some(centre) = self.centre(id, pivot) else { return false };
        let Some((records, camera, _)) = self.unposed(id) else { return false };
        let Some(t) = camera.pose(records[0].overlay(), centre, by, angle, scale) else { return false };
        self.hold_pose(id, t, followers);
        true
    }

    /// Object `id`'s pose now, and what it turns about as posed.
    fn posed_centre(&self, id: u32, pivot: Option<[f32; 3]>) -> Option<(Mat34, [f32; 3])> {
        let c = self.centre(id, pivot)?;
        let now = self.poses.get(&id).copied().unwrap_or(IDENTITY);
        Some((now, now.map(|r| r[0] * c[0] + r[1] * c[1] + r[2] * c[2] + r[3])))
    }

    /// Turn object `id` in 3D about its pivot or centre as a trackball turns: by a drag of `by`
    /// pixels of the frame last drawn (rows down), on top of its pose, its followers with it. A
    /// drag across it turns it about two radians. Whether it is in that frame.
    pub(crate) fn spin(&mut self, id: u32, by: [f32; 2], pivot: Option<[f32; 3]>, followers: &[u32]) -> bool {
        let (Some(b), Some((now, centre))) = (self.bounds(id), self.posed_centre(id, pivot)) else { return false };
        let Some((frame, _)) = self.held.as_ref() else { return false };
        // a drag right turns its front right (about the screen's up), a drag down turns it down
        let [right, up, _] = Camera::new(&frame.view).axes();
        let axis = [0, 1, 2].map(|i| up[i] * by[0] + right[i] * by[1]);
        let length = axis.iter().map(|x| x * x).sum::<f32>().sqrt();
        if length < 1e-6 {
            return true;
        }
        let radius = ((b[2] - b[0]).max(b[3] - b[1]) / 2.0).max(40.0);
        let angle = by[0].hypot(by[1]) / radius;
        self.hold_pose(id, after(&turned(centre, axis.map(|x| x / length), angle), &now), followers);
        true
    }

    /// Turn object `id` by `angle` radians about the world's `axis` (a unit vector) through its
    /// pivot or centre, on top of its pose, its followers with it. Whether it is in the frame
    /// last drawn.
    pub(crate) fn turn(&mut self, id: u32, axis: [f32; 3], angle: f32, pivot: Option<[f32; 3]>, followers: &[u32]) -> bool {
        let Some((now, centre)) = self.posed_centre(id, pivot) else { return false };
        self.hold_pose(id, after(&turned(centre, axis, angle), &now), followers);
        true
    }

    /// Show the takes' colors as on paper, or as made (see `render::Player::paper`).
    #[cfg(feature = "web")]
    pub(crate) fn theme(&mut self, paper: bool) {
        if self.paper != paper {
            self.paper = paper;
            self.drawn = None;
        }
    }

    /// Take a 3D view's camera round its focus, closer, and the scene turned (see `Orbit`), on
    /// top of the scene's camera, in every frame drawn from now; None lets it go.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn orbit(&mut self, turn: Option<Orbit>) {
        if self.turn != turn {
            self.turn = turn;
            self.drawn = None;
        }
    }

    /// Show object `id`'s stop `index` instead of the film's frame (None: the film's frame
    /// again), until `reset`. Whether the take has it.
    pub(crate) fn stop(&mut self, stop: Option<(u32, u32)>) -> bool {
        let has = stop.is_none_or(|k| self.shown.as_ref().is_some_and(|t| t.stops.contains_key(&k)));
        if has && self.stop != stop {
            self.stop = stop;
            self.drawn = None;
        }
        has
    }

    /// The objects whose stops stand for the frame last drawn: in the same shot.
    pub(crate) fn stopped(&self) -> Vec<u32> {
        let (Some(t), Some((_, frame))) = (self.shown.as_ref(), self.seen.as_ref()) else { return Vec::new() };
        let mut ids: Vec<u32> = t.stops.iter().filter(|(_, s)| t.shot(s.first) == t.shot(*frame)).map(|(&(id, _), _)| id).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Where pixel (x, y) of the frame last drawn (rows down) is on the scene's plane at height
    /// `z`, through its camera. None: nothing drawn yet, or the plane is edge on or behind.
    pub(crate) fn to_scene(&self, x: f32, y: f32, z: f32) -> Option<[f32; 3]> {
        Camera::new(&self.seen.as_ref()?.0).to_scene([x, y], z)
    }

    /// Where point `p` of the scene shows on the frame last drawn: pixels (rows down). None:
    /// nothing drawn yet, or it is behind the camera.
    pub(crate) fn to_pixels(&self, p: [f32; 3]) -> Option<[f32; 2]> {
        Camera::new(&self.seen.as_ref()?.0).to_pixels(p)
    }

    /// Draw object `id`'s part `part` from a live path in scene units, with its record's paint,
    /// widths and place in the order (and its pose), until `reset`: control points (float64 x,
    /// y, z; four per curve) and subpaths (u32 first curve, end curve, closed, 0). Each call
    /// sets it again, in place while it fits. No curves and no subpaths: the part draws nothing.
    /// Its curves.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn live_path(&mut self, id: u32, part: u32, points: &[u8], subpaths: &[u8]) -> Result<u32, String> {
        let t = self.shown.as_mut().ok_or("no take yet")?;
        let key = self.live.key(id, part);
        let count = if points.is_empty() && subpaths.is_empty() { 0 } else { t.player.set_path(key, points, subpaths)? };
        self.live.shapes.insert((id, part), LiveShape { key, count, rows: 0 });
        if count == 0 {
            self.live.paths.remove(&(id, part));
        } else {
            self.live.paths.insert((id, part), (bytemuck::pod_collect_to_vec(points), bytemuck::pod_collect_to_vec(subpaths)));
        }
        self.pieces(id, part);
        self.drawn = None;
        Ok(count)
    }

    /// Object `id`'s part `part` (a live path) coloured by subpath, until `reset`: RGBA `fill`
    /// and `stroke` rows, one per subpath in order (NaN: the part's own; a subpath past the
    /// rows takes the part's own colours), each subpath drawn as a record of its own in the
    /// part's place, so that only the colours change, never its path. No rows: one paint again.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn live_colors(&mut self, id: u32, part: u32, fill: &[f32], stroke: &[f32]) -> Result<(), String> {
        if !fill.len().is_multiple_of(4) || !stroke.len().is_multiple_of(4) {
            return Err("rows are RGBA".into());
        }
        self.shown.as_ref().ok_or("no take yet")?;
        if fill.is_empty() && stroke.is_empty() {
            if let Some(c) = self.live.colors.remove(&(id, part)) {
                self.shown.as_mut().expect("a take").player.evict(&c.keys);
            }
        } else {
            let fresh = !self.live.colors.contains_key(&(id, part));
            let c = self.live.colors.entry((id, part)).or_default();
            (c.fill, c.stroke) = (fill.as_chunks::<4>().0.to_vec(), stroke.as_chunks::<4>().0.to_vec());
            if fresh {
                self.pieces(id, part);
            }
        }
        self.drawn = None;
        Ok(())
    }

    /// Object `id`'s part `part`'s pieces made again from its live path, if it is coloured by
    /// subpath: a path for each subpath, its keys kept from before.
    fn pieces(&mut self, id: u32, part: u32) {
        let Some(t) = self.shown.as_mut() else { return };
        let Some(mut c) = self.live.colors.remove(&(id, part)) else { return };
        c.counts.clear();
        if let Some((points, ranges)) = self.live.paths.get(&(id, part)) {
            for (k, r) in ranges.iter().enumerate() {
                if k == c.keys.len() {
                    self.live.keys += 2;
                    c.keys.push(LIVE | self.live.keys);
                }
                let curves = &points[4 * r[0] as usize..4 * r[1] as usize];
                c.counts.push(t.player.set_points(c.keys[k], curves, &[[0, r[1] - r[0], r[2], 0]]));
            }
        }
        self.live.colors.insert((id, part), c);
    }

    /// Object `id`'s part `part` restyled, until `reset`: `values` fill RGBA, stroke RGBA and
    /// stroke width in scene units (`STYLE` of them), each NaN its record's own; a paint given
    /// any value is one colour (its rows let go). No values: its own style again. The Paper
    /// theme turns these colours as it does the film's.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn live_style(&mut self, id: u32, part: u32, values: &[f32]) -> Result<(), String> {
        match values.len() {
            0 => {
                self.live.styles.remove(&(id, part));
            }
            STYLE => {
                let v = |i: usize| [values[i], values[i + 1], values[i + 2], values[i + 3]];
                self.live.styles.insert((id, part), Style { fill: v(0), stroke: v(4), width: values[8] });
            }
            _ => return Err(format!("a style is {STYLE} values: fill and stroke RGBA, stroke width")),
        }
        self.drawn = None;
        Ok(())
    }

    /// Draw object `id`'s part `part` from a live mesh in scene units, with its record's paint,
    /// texture, light and place in the order (and its pose), until `reset`: f32 points (x, y,
    /// z), normals (x, y, z) and uvs (u, v); its triangles (none: the same mesh, its vertices
    /// written in place), `outline` and `block` as a recorded mesh's; RGBA rows, one per
    /// vertex (none: its record's own). No points: the part draws nothing (its mesh kept, to
    /// be written in place again). Its raster count.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn live_mesh(&mut self, id: u32, part: u32, points: &[f32], normals: &[f32], uvs: &[f32], triangles: &[u32], outline: u32, block: u32, rows: &[f32]) -> Result<u32, String> {
        let t = self.shown.as_mut().ok_or("no take yet")?;
        let key = self.live.key(id, part);
        if points.is_empty() {
            self.live.shapes.insert((id, part), LiveShape { key, count: 0, rows: 0 });
            self.drawn = None;
            return Ok(0);
        }
        let count = t.player.set_mesh(key, points, normals, uvs, triangles, outline, block)?;
        let rows = if rows.is_empty() {
            0
        } else {
            t.player.set_rows(key + 1, rows)?;
            key + 1
        };
        self.live.shapes.insert((id, part), LiveShape { key, count, rows });
        self.drawn = None;
        Ok(count)
    }

    /// Draw object `id`'s part `part` (a point cloud) from live points in scene units, with its
    /// record's paint and point size and place in the order (and its pose), until `reset`: f32
    /// x, y, z per point, written in place while there are as many. No points: the part draws
    /// nothing. Its points.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn live_points(&mut self, id: u32, part: u32, points: &[f32]) -> Result<u32, String> {
        let t = self.shown.as_mut().ok_or("no take yet")?;
        let key = self.live.key(id, part);
        let count = if points.is_empty() { 0 } else { t.player.set_cloud(key, points)? };
        self.live.shapes.insert((id, part), LiveShape { key, count, rows: 0 });
        self.drawn = None;
        Ok(count)
    }

    /// Hide object `id`'s part `part` (one its live drawing doesn't use), or show it again,
    /// until `reset`.
    #[cfg_attr(not(feature = "web"), allow(dead_code))] // the page's (`web`)
    pub(crate) fn live_hide(&mut self, id: u32, part: u32, hidden: bool) {
        let changed = if hidden { self.live.hidden.insert((id, part)) } else { self.live.hidden.remove(&(id, part)) };
        if changed {
            self.drawn = None;
        }
    }

    /// Let every pose go, the stop shown, and the live parts: the objects drawn as the film has
    /// them.
    pub(crate) fn reset(&mut self) {
        if !self.live.is_empty() {
            let keys = self.live.all_keys();
            if let Some(t) = self.shown.as_mut() {
                t.player.evict(&keys);
            }
            self.live = Live::default();
            self.drawn = None;
        }
        if !self.poses.is_empty() || self.stop.is_some() {
            self.poses.clear();
            self.stop = None;
            self.drawn = None;
        }
    }
}

/// Whether `p` is within `reach` of the convex hull of `corners`.
fn within(corners: &[[f32; 2]], reach: f32, p: [f32; 2]) -> bool {
    // the hull, counter-clockwise (rows down: as the screen shows it, clockwise), by Andrew's walk
    let mut points = corners.to_vec();
    points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let turn = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut hull: Vec<[f32; 2]> = Vec::new();
    for pass in [points.clone(), points.into_iter().rev().collect()] {
        let start = hull.len();
        for q in pass {
            while hull.len() >= start + 2 && turn(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0 {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    if hull.len() < 3 {
        // a point or a line: within reach of its segment
        let (a, b) = (hull.first().copied().unwrap_or(p), hull.last().copied().unwrap_or(p));
        let (d, w) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
        let t = ((w[0] * d[0] + w[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-12)).clamp(0.0, 1.0);
        return (w[0] - t * d[0]).hypot(w[1] - t * d[1]) <= reach;
    }
    // inside every edge, or past none by more than reach
    hull.iter().zip(hull.iter().cycle().skip(1)).all(|(&a, &b)| turn(a, b, p) / (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-12) >= -reach)
}

/// The largest size of a take's proportions (`own`) that fits `into` (a texture's most, 8192).
pub(crate) fn fit(own: (u32, u32), into: (u32, u32)) -> (u32, u32) {
    let scale = (into.0 as f32 / own.0 as f32).min(into.1 as f32 / own.1 as f32).min(8192.0 / own.0.max(own.1) as f32);
    ((own.0 as f32 * scale).round().max(1.0) as u32, (own.1 as f32 * scale).round().max(1.0) as u32)
}

/// A shot's views, the frame drawn at `size` rather than its own (`own`): its size in pixels,
/// and its pixels per scene unit, which strokes' widths are in (the cameras' views keep theirs).
fn resized(views: &[Frame], own: (u32, u32), size: (u32, u32)) -> std::borrow::Cow<'_, [Frame]> {
    if own == size {
        return std::borrow::Cow::Borrowed(views);
    }
    let mut views = views.to_vec();
    if let Some(frame) = views.last_mut() {
        let v = &mut frame.view;
        (v[32], v[33], v[34]) = (size.0 as f32, size.1 as f32, v[34] * size.1 as f32 / own.1 as f32);
        (frame.width, frame.height) = size;
    }
    std::borrow::Cow::Owned(views)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::take::Writer;

    /// A take of `frames` frames at 30 a second, a frame a hold; ended (failed or not), or still
    /// being recorded (None).
    fn take(frames: u32, end: Option<bool>) -> Vec<u8> {
        let mut w = Writer::default();
        w.start(64, 36, 30.0);
        for _ in 0..frames {
            w.frame(&[0; 4 * crate::render::VIEW_FLOATS + 16], &[], 1, &[]);
        }
        if let Some(failed) = end {
            w.close(failed);
        }
        w.drain()
    }

    fn shown(p: &Projector) -> Option<(u32, u32, bool)> {
        p.shown.as_ref().map(|t| (t.number, t.frames, t.ended))
    }

    #[test]
    fn a_recording_is_exactly_one_complete_successful_take() {
        let stream = take(2, Some(false));
        let recording = Take::read(&stream).unwrap();
        assert_eq!((recording.size, recording.frames, recording.fps), ((64, 36), 2, 30.0));
        for end in 0..stream.len() { assert!(Take::read(&stream[..end]).is_err(), "cut at {end}"); }
        for bad in [take(0, Some(false)), take(2, None), take(2, Some(true)), [stream.clone(), stream].concat()] {
            assert!(Take::read(&bad).is_err());
        }
    }

    #[test]
    fn an_unsupported_take_is_rejected_before_its_resources_are_read() {
        let stream = take(2, Some(false));
        for version in [0, take::VERSION + 1, u32::MAX] {
            let mut unsupported = stream.clone();
            unsupported[5..9].copy_from_slice(&version.to_le_bytes());
            // Split even the length and version fields, as native and browser streams can be.
            for chunk in [1, 3, unsupported.len()] {
                let mut projector = Projector::default();
                let result = unsupported.chunks(chunk).try_for_each(|bytes| projector.feed(bytes).map(|_| ()));
                assert_eq!(result.unwrap_err(), format!("unsupported take format {version}; this engine reads format {}", take::VERSION));
                assert!(projector.shown.is_none());
            }
        }
        // The former START had no version, only width, height and fps (17 payload bytes).
        let legacy = [17u32.to_le_bytes().as_slice(), &[0], &64u32.to_le_bytes(), &36u32.to_le_bytes(), &30f64.to_le_bytes()].concat();
        let mut projector = Projector::default();
        assert!(projector.feed(&legacy).err().unwrap().contains("unversioned takes are unsupported"));
        assert!(projector.shown.is_none());
    }

    #[test]
    fn a_recording_seeks_exact_integer_frames_including_holds() {
        let mut w = Writer::default();
        w.start(64, 36, 29.97);
        let mut view = vec![0.0_f32; crate::render::VIEW_LENGTH];
        view[44] = 0.25;
        let cameras = vec![(7, 16, 12, bytemuck::cast_slice(&view).to_vec(), Vec::new())];
        w.frame(bytemuck::cast_slice(&view), &[], 3, &cameras);
        view[44] = 0.75;
        w.frame(bytemuck::cast_slice(&view), &[], 2, &cameras);
        w.close(false);
        let mut recording = Take::read(&w.drain()).unwrap();
        assert_eq!(recording.timeline(), [(0, 3), (3, 2)]);
        for frame in [4, 0, 3, 2, 1, 4] {
            let views = recording.frame_views(frame).unwrap();
            assert_eq!(views.len(), 2);
            assert_eq!((views[0].key, views[0].width, views[0].height), (7, 16, 12));
            assert_eq!(views[0].view[44], 0.25);
            assert_eq!(views[1].view[44], if frame < 3 { 0.25 } else { 0.75 });
        }
        assert!(recording.frame_views(5).is_err());
        assert!(recording.frame_views(u32::MAX).is_err());
    }

    /// The first take is shown at once; a newer one comes in beside it and replaces it once it
    /// has the moment shown — or has ended, shorter.
    #[test]
    fn a_newer_take_replaces_the_shown_one_at_the_moment_shown() {
        let mut p = Projector::default();
        p.feed(&take(10, Some(false))).unwrap();
        assert_eq!(shown(&p), Some((1, 10, true)));
        let coming = take(8, None);
        let (head, tail) = coming.split_at(coming.len() / 2);
        p.feed(head).unwrap();
        assert_eq!(p.show(7.0 / 30.0), 1, "the newer take has no frame 7 yet");
        p.feed(tail).unwrap();
        assert_eq!(p.show(7.0 / 30.0), 2);
        assert_eq!(shown(&p), Some((2, 8, false)));
        p.feed(&take(3, Some(false))).unwrap();
        assert_eq!(p.show(7.0 / 30.0), 3, "a newer take that ended shorter replaces it all the same");
    }

    /// A take whose scene failed replaces the shown one only if it got to the moment shown;
    /// else it is dropped, and the shown one stays.
    #[test]
    fn a_failed_take_replaces_the_shown_one_only_if_it_got_there() {
        let mut p = Projector::default();
        p.feed(&take(10, Some(false))).unwrap();
        p.feed(&take(4, Some(true))).unwrap();
        assert_eq!(p.show(0.5), 1);
        assert!(p.coming.is_none());
        p.feed(&take(20, Some(true))).unwrap();
        assert_eq!(p.show(0.5), 3);
        assert_eq!(shown(&p), Some((3, 20, true)));
    }

    /// A record of points (key) placed by `m1`, as the take carries it.
    fn placed(key: u64, m1: [f32; 12]) -> Vec<u8> {
        let mut r = vec![0u8; take::RECORD];
        r[..8].copy_from_slice(&key.to_le_bytes());
        r[64..112].copy_from_slice(bytemuck::cast_slice(&m1));
        r
    }

    fn t_owners(p: &Projector) -> Owners {
        p.shown.as_ref().unwrap().shots[0].owners.clone()
    }

    /// OWNERS name the records of the frames after them; the viewer finds an object by its
    /// shapes as they show, outlines it, and poses it: its records, and only its, placed again.
    #[test]
    fn interactive_objects_are_picked_outlined_and_posed() {
        const I: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut w = Writer::default();
        w.start(64, 64, 30.0);
        // a 2D view of 64 × 64 pixels, the world's [-1, 1] across it, 32 pixels a unit
        let mut view = vec![0.0_f32; crate::render::VIEW_LENGTH];
        for at in [0, 16] {
            for i in 0..4 {
                view[at + i * 5] = 1.0;
            }
        }
        view[32..36].copy_from_slice(&[64.0, 64.0, 32.0, 1.0]);
        view[42] = 1.0;
        let corners = |x: f32, y: f32| -> Vec<u8> { bytemuck::cast_slice(&[[-x, -y, 0.0, 0.0], [x, -y, 0.0, 0.0], [x, y, 0.0, 0.0], [-x, y, 0.0, 0.0]]).to_vec() };
        w.points(1, &corners(0.25, 0.125)); // object 7: pixels 24..40 across, 28..36 down
        w.points(2, &corners(0.9, 0.9));
        w.owners(&[[1, 1, 7]]);
        w.frame(bytemuck::cast_slice(&view), &[placed(2, I), placed(1, I)].concat(), 1, &[]);
        w.close(false);
        let mut p = Projector::default();
        p.feed(&w.drain()).unwrap();
        let t = p.shown.as_mut().unwrap();
        assert_eq!(&t.shots[0].owners[..], [[1, 1, 7]]);
        let views = t.views(At::Line(0)).unwrap();
        let owners = t.shots[0].owners.clone();
        hold(&mut p.held, &p.poses, &p.live, (&views[..]).into(), owners.clone());
        assert_eq!(p.objects(), [7]);
        assert_eq!(p.bounds(7), Some([22.0, 26.0, 42.0, 38.0]), "its box, and 2 pixels of reach");
        assert_eq!((p.pick(32.0, 32.0), p.pick(32.0, 20.0), p.pick(3.0, 3.0)), (Some(7), None, None));
        // moved 10 right and 5 up; then turned a quarter clockwise and doubled
        assert!(p.pose(7, [10.0, -5.0], 0.0, 1.0, None, &[]));
        assert_eq!(p.bounds(7), Some([32.0, 21.0, 52.0, 33.0]));
        assert!(p.pose(7, [0.0, 0.0], std::f32::consts::FRAC_PI_2, 2.0, None, &[]));
        let b = p.bounds(7).unwrap();
        assert!([b[0] - 22.0, b[1] - 14.0, b[2] - 42.0, b[3] - 50.0].iter().all(|d| d.abs() < 1e-3), "{b:?}");
        assert_eq!(p.pick(32.0, 18.0), Some(7));
        let drawn = hold(&mut p.held, &p.poses, &p.live, (&views[..]).into(), owners);
        let m1 = |k: usize| -> [f32; 12] { bytemuck::pod_read_unaligned(&bytemuck::bytes_of(&drawn[0].records[k])[64..112]) };
        assert_eq!(m1(0), I, "the other record is as it was");
        // clockwise on the screen (rows down) is clockwise in the world: x goes to -y, doubled
        let m = m1(1);
        assert!([m[0], m[1] - 2.0, m[4] + 2.0, m[5]].iter().all(|d| d.abs() < 1e-5), "{m:?}");
        // spun in 3D: a drag right turns its front (toward the viewer) to the right
        p.reset();
        assert!(p.spin(7, [40.0 * std::f32::consts::FRAC_PI_2, 0.0], None, &[]));
        let owners = t_owners(&p);
        let drawn = hold(&mut p.held, &p.poses, &p.live, (&views[..]).into(), owners);
        let m: [f32; 12] = bytemuck::pod_read_unaligned(&bytemuck::bytes_of(&drawn[0].records[1])[64..112]);
        assert!([m[8] + 1.0, m[2] - 1.0, m[5] - 1.0].iter().all(|d| d.abs() < 1e-5), "x goes to -z, z to x: {m:?}");
        p.reset();
        assert_eq!(p.bounds(7), Some([22.0, 26.0, 42.0, 38.0]));
    }

    /// A 2D view of 64 × 64 pixels, the world's [-1, 1] across it, 32 pixels a unit.
    fn flat_view() -> Vec<f32> {
        let mut view = vec![0.0_f32; crate::render::VIEW_LENGTH];
        for at in [0, 16] {
            for i in 0..4 {
                view[at + i * 5] = 1.0;
            }
        }
        view[32..36].copy_from_slice(&[64.0, 64.0, 32.0, 1.0]);
        view[42] = 1.0;
        view
    }

    const I: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    /// A box of points half `x` by `y` units across, as a points upload's vertices.
    fn corners(x: f32, y: f32) -> Vec<u8> {
        bytemuck::cast_slice(&[[-x, -y, 0.0, 0.0], [x, -y, 0.0, 0.0], [x, y, 0.0, 0.0], [-x, y, 0.0, 0.0]]).to_vec()
    }

    /// A projector holding the frame of `w`'s take (objects posed, nothing drawn on a GPU).
    fn holding(w: &mut Writer) -> Projector {
        w.close(false);
        let mut p = Projector::default();
        p.feed(&w.drain()).unwrap();
        let t = p.shown.as_mut().unwrap();
        let views = t.views(At::Line(0)).unwrap();
        p.seen = Some((views[0].view.clone(), 0));
        let owners = t.shots[0].owners.clone();
        hold(&mut p.held, &p.poses, &p.live, (&views[..]).into(), owners);
        p
    }

    /// A pivot is what the object turns and scales about; its followers take its pose; a turn
    /// about a world axis goes on top of the pose.
    #[test]
    fn objects_turn_about_a_pivot_with_their_followers() {
        let mut w = Writer::default();
        w.start(64, 64, 30.0);
        w.points(1, &corners(0.25, 0.125)); // object 7: pixels 24..40 across, 28..36 down
        w.points(2, &corners(0.0625, 0.0625)); // object 8, its follower: 30..34 both ways
        w.owners(&[[0, 1, 7], [1, 1, 8]]);
        w.frame(bytemuck::cast_slice(&flat_view()), &[placed(1, I), placed(2, I)].concat(), 1, &[]);
        let mut p = holding(&mut w);
        let near = |b: Option<[f32; 4]>, want: [f32; 4]| b.is_some_and(|b| b.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-3));
        // a quarter clockwise about its left edge's middle: it hangs down from (24, 32)
        assert!(p.pose(7, [0.0, 0.0], std::f32::consts::FRAC_PI_2, 1.0, Some([-0.25, 0.0, 0.0]), &[8]));
        assert!(near(p.bounds(7), [18.0, 30.0, 30.0, 50.0]), "{:?}", p.bounds(7));
        // the follower went round the same pivot: from (32, 32) to (24, 40)
        assert!(near(p.bounds(8), [20.0, 36.0, 28.0, 44.0]), "{:?}", p.bounds(8));
        // a quarter about the world's z (counterclockwise) through the pivot, as posed: level again
        assert!(p.turn(7, [0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2, Some([-0.25, 0.0, 0.0]), &[8]));
        assert!(near(p.bounds(7), [22.0, 26.0, 42.0, 38.0]), "{:?}", p.bounds(7));
        assert!(near(p.bounds(8), [28.0, 28.0, 36.0, 36.0]), "{:?}", p.bounds(8));
        p.reset();
        assert!(p.turn(7, [0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2, None, &[]));
        assert!(near(p.bounds(7), [26.0, 22.0, 38.0, 42.0]), "about its centre: {:?}", p.bounds(7));
    }

    /// A stop is a frame outside the film's time: shown instead of the film's frame once asked
    /// for, its object listed while the shot it stands for is drawn; a pixel maps to the scene
    /// and back.
    #[test]
    fn stops_stand_for_their_frame_and_pixels_map_to_the_scene() {
        let mut w = Writer::default();
        w.start(64, 64, 30.0);
        let view = flat_view();
        w.points(1, &corners(0.25, 0.125));
        w.points(2, &corners(0.5, 0.125));
        w.frame(bytemuck::cast_slice(&view), &placed(1, I), 1, &[]);
        w.frame(bytemuck::cast_slice(&view), &[], 1, &[]);
        w.stop(9, 0, 0, bytemuck::cast_slice(&view), &placed(1, I));
        w.stop(9, 1, 0, bytemuck::cast_slice(&view), &placed(2, I));
        let mut p = holding(&mut w);
        assert_eq!(p.stopped(), [9]);
        let t = p.shown.as_mut().unwrap();
        let wide = t.views(At::Stop(9, 1)).unwrap();
        assert_eq!(bytemuck::bytes_of(&wide[0].records[0])[..8], 2u64.to_le_bytes());
        assert!(!p.stop(Some((9, 2))), "no such stop");
        assert!(p.stop(Some((9, 1))));
        assert_eq!(Projector::at(p.stop, p.shown.as_ref().unwrap(), 0.0), Some(At::Stop(9, 1)));
        p.reset();
        assert_eq!(Projector::at(p.stop, p.shown.as_ref().unwrap(), 0.0), Some(At::Line(0)));
        p.seen = Some((view, 1));
        assert!(p.stopped().is_empty(), "the second shot has none");
        let s = p.to_scene(40.0, 24.0, 0.0).unwrap();
        assert!((s[0] - 0.25).abs() < 1e-5 && (s[1] - 0.25).abs() < 1e-5 && s[2] == 0.0, "{s:?}");
        assert_eq!(p.to_pixels([0.25, 0.25, 0.0]), Some([40.0, 24.0]));
    }

    /// A rectangle about (cx, cy), half `x` by `y` units across, as a path's control points (four
    /// straight curves) and its one closed subpath.
    fn rectangle(cx: f64, cy: f64, x: f64, y: f64) -> (Vec<u8>, Vec<u8>) {
        let c = [[cx - x, cy - y], [cx + x, cy - y], [cx + x, cy + y], [cx - x, cy + y]];
        let points: Vec<[f64; 3]> = (0..4).flat_map(|i| [0.0, 1.0, 2.0, 3.0].map(|t| [0, 1].map(|k| c[i][k] + t / 3.0 * (c[(i + 1) % 4][k] - c[i][k])))).map(|[x, y]| [x, y, 0.0]).collect();
        (bytemuck::cast_slice(&points).to_vec(), bytemuck::cast_slice(&[[0u32, 4, 1, 0]]).to_vec())
    }

    /// A filled path's record (key) placed by `m1`, as the take carries it.
    fn filled(key: u64, m1: [f32; 12]) -> Vec<u8> {
        let mut r = placed(key, m1);
        r[160..176].copy_from_slice(bytemuck::cast_slice(&[0.2f32, 0.4, 0.6, 1.0]));
        r
    }

    /// A page draws an object's part from a live path: in its record's paint and place in the
    /// order, posed with the object, found by the pointer as drawn; a part may be hidden; a reset
    /// brings back the film's drawing and lets the live shapes go.
    #[test]
    fn live_parts_are_drawn_found_hidden_and_reset() {
        let mut w = Writer::default();
        w.start(64, 64, 30.0);
        let (small, closed) = rectangle(0.0, 0.0, 0.25, 0.125); // part 0, placed at half: pixels 28..36 across, 30..34 down
        let (corner, _) = rectangle(0.75, -0.75, 0.125, 0.125); // part 1: 52..60 across, 52..60 down
        w.path(1, &small, &closed, [0.0; 6]);
        w.path(2, &corner, &closed, [0.0; 6]);
        w.points(3, &corners(0.9, 0.9));
        w.owners(&[[1, 2, 7]]);
        let half = [0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        w.frame(bytemuck::cast_slice(&flat_view()), &[placed(3, I), filled(1, half), filled(2, I)].concat(), 1, &[]);
        let mut p = holding(&mut w);
        let film = p.shown.as_mut().unwrap().views(At::Line(0)).unwrap();
        let owners = t_owners(&p);
        let near = |b: Option<[f32; 4]>, want: [f32; 4]| b.is_some_and(|b| b.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-3));
        assert!(near(p.bounds(7), [26.0, 28.0, 62.0, 62.0]), "{:?}", p.bounds(7));
        // part 0 drawn as a square a unit across (16..48 both ways): the pointer finds it at once
        let (square, _) = rectangle(0.0, 0.0, 0.5, 0.5);
        assert_eq!(p.live_path(7, 0, &square, &closed), Ok(4));
        assert!(near(p.bounds(7), [14.0, 14.0, 62.0, 62.0]), "{:?}", p.bounds(7));
        assert_eq!((p.pick(18.0, 18.0), p.pick(10.0, 10.0)), (Some(7), None));
        let drawn = hold(&mut p.held, &p.poses, &p.live, (&film[..]).into(), owners.clone());
        let bytes = |r: &Record| bytemuck::bytes_of(r).to_vec();
        let (live, was) = (bytes(&drawn[0].records[1]), bytes(&film[0].records[1]));
        assert_eq!(drawn[0].records.len(), 3);
        assert_eq!(live[..8], (LIVE | 2).to_le_bytes(), "its own shape, in the record's place");
        assert_eq!(live[64..112], *bytemuck::cast_slice::<f32, u8>(&I), "in scene units, not placed as the record was");
        assert_eq!(live[160..256], was[160..256], "with the record's paint");
        assert_eq!(live[260..264], 4f32.to_le_bytes(), "whole");
        assert_eq!(bytes(&drawn[0].records[0]), bytes(&film[0].records[0]));
        // set again, it changes in place; posed, it moves
        let (wide, _) = rectangle(0.0, 0.0, 0.5, 0.25);
        assert_eq!(p.live_path(7, 0, &wide, &closed), Ok(4));
        assert!(p.pose(7, [10.0, 0.0], 0.0, 1.0, None, &[]));
        assert!(near(p.bounds(7), [24.0, 22.0, 72.0, 62.0]), "{:?}", p.bounds(7));
        // hidden parts are neither drawn nor found
        p.live_hide(7, 1, true);
        assert!(near(p.bounds(7), [24.0, 22.0, 60.0, 42.0]), "{:?}", p.bounds(7));
        let drawn = hold(&mut p.held, &p.poses, &p.live, (&film[..]).into(), owners.clone());
        assert_eq!(drawn[0].records.len(), 2);
        assert_eq!(bytemuck::bytes_of(&drawn[0].records[1])[..8], (LIVE | 2).to_le_bytes());
        assert_eq!(p.live_path(7, 0, &[], &[]), Ok(0), "no curves: nothing drawn");
        assert_eq!((p.objects(), p.pick(32.0, 32.0), p.bounds(7)), (vec![], None, None));
        p.live_hide(7, 1, false);
        assert_eq!(p.objects(), [7]);
        assert_eq!(p.live_path(7, 0, &wide, &closed), Ok(4), "the same key, its room kept");
        // a reset lets it all go
        p.reset();
        assert!(!p.shown.as_ref().unwrap().player.has(LIVE | 2));
        assert!(near(p.bounds(7), [26.0, 28.0, 62.0, 62.0]), "{:?}", p.bounds(7));
        let drawn = hold(&mut p.held, &p.poses, &p.live, (&film[..]).into(), owners);
        assert!(drawn[0].records.iter().zip(&film[0].records).all(|(a, b)| bytes(a) == bytes(b)));
    }

    /// A unit square about (cx, cy), half `h` across, as a live mesh: f32 points, normals and uvs
    /// of its four corners, and its two triangles.
    fn square(cx: f32, cy: f32, h: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>) {
        let points = vec![cx - h, cy - h, 0.0, cx + h, cy - h, 0.0, cx + h, cy + h, 0.0, cx - h, cy + h, 0.0];
        (points, [0.0, 0.0, 1.0].repeat(4), vec![0.0; 8], vec![0, 1, 2, 0, 2, 3])
    }

    /// A page draws an object's part from a live mesh as it does from a live path: in its
    /// record's place, found by the pointer as drawn; written again in place (no triangles), it
    /// keeps its room; no points draws nothing; a reset lets it go.
    #[test]
    fn live_meshes_are_drawn_in_place_found_and_reset() {
        let mut w = Writer::default();
        w.start(64, 64, 30.0);
        let (small, closed) = rectangle(0.0, 0.0, 0.25, 0.125);
        let (corner, _) = rectangle(0.75, -0.75, 0.125, 0.125); // part 1: 52..60 across, 52..60 down
        w.path(1, &small, &closed, [0.0; 6]);
        w.path(2, &corner, &closed, [0.0; 6]);
        w.owners(&[[0, 2, 7]]);
        w.frame(bytemuck::cast_slice(&flat_view()), &[filled(1, I), filled(2, I)].concat(), 1, &[]);
        let mut p = holding(&mut w);
        let near = |b: Option<[f32; 4]>, want: [f32; 4]| b.is_some_and(|b| b.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-3));
        p.live_hide(7, 1, true);
        // part 0 a square a unit across (16..48 both ways), then moved right in place
        let (points, normals, uvs, triangles) = square(0.0, 0.0, 0.5);
        assert_eq!(p.live_mesh(7, 0, &points, &normals, &uvs, &triangles, 0, 0, &[]), Ok(2));
        assert!(near(p.bounds(7), [14.0, 14.0, 50.0, 50.0]), "{:?}", p.bounds(7));
        assert_eq!((p.pick(18.0, 18.0), p.pick(10.0, 10.0)), (Some(7), None));
        let (moved, ..) = square(0.25, 0.0, 0.5);
        assert_eq!(p.live_mesh(7, 0, &moved, &normals, &uvs, &[], 0, 0, &[]), Ok(2));
        assert!(near(p.bounds(7), [22.0, 14.0, 58.0, 50.0]), "{:?}", p.bounds(7));
        assert!(p.live_mesh(7, 0, &moved[..9], &normals[..9], &uvs[..6], &[], 0, 0, &[]).is_err(), "in place keeps its count");
        // no points: nothing drawn, the mesh kept to be written in place again
        assert_eq!(p.live_mesh(7, 0, &[], &[], &[], &[], 0, 0, &[]), Ok(0));
        assert_eq!((p.objects(), p.bounds(7)), (vec![], None));
        assert_eq!(p.live_mesh(7, 0, &points, &normals, &uvs, &[], 0, 0, &[]), Ok(2));
        assert!(near(p.bounds(7), [14.0, 14.0, 50.0, 50.0]), "{:?}", p.bounds(7));
        p.reset();
        assert!(!p.shown.as_ref().unwrap().player.has(LIVE | 2));
        assert_eq!(p.objects(), [7]);
    }

    /// A page restyles a part (fill, stroke, width; NaN keeps the record's), colours a live
    /// path by subpath (a record each, in the part's place; new rows keep the path, a new path
    /// keeps the rows), and finds every object under the pointer, topmost first.
    #[test]
    fn live_parts_are_restyled_coloured_by_subpath_and_picked_through() {
        let mut w = Writer::default();
        w.start(64, 64, 30.0);
        let (square, closed) = rectangle(0.0, 0.0, 0.25, 0.25); // 24..40 both ways
        w.path(1, &square, &closed, [0.0; 6]);
        w.path(2, &square, &closed, [0.0; 6]);
        w.owners(&[[0, 1, 8], [1, 1, 7]]);
        w.frame(bytemuck::cast_slice(&flat_view()), &[filled(1, I), filled(2, I)].concat(), 1, &[]);
        let mut p = holding(&mut w);
        let film = p.shown.as_mut().unwrap().views(At::Line(0)).unwrap();
        let owners = t_owners(&p);
        assert_eq!((p.pick(32.0, 32.0), p.pick_all(32.0, 32.0), p.pick_all(4.0, 4.0)), (Some(7), vec![7, 8], vec![]));
        let f32s = |b: &[u8]| bytemuck::cast_slice::<u8, f32>(b).to_vec();
        let drawn = |p: &mut Projector| hold(&mut p.held, &p.poses, &p.live, (&film[..]).into(), owners.clone())[0].records.iter().map(|r| bytemuck::bytes_of(r).to_vec()).collect::<Vec<_>>();
        // restyled: red at the record's own opacity, a stroke 0.05 units wide
        let n = f32::NAN;
        assert!(p.live_style(7, 0, &[1.0, 0.0]).is_err());
        assert_eq!(p.live_style(7, 0, &[1.0, 0.0, 0.0, n, n, n, n, n, 0.05]), Ok(()));
        let r = drawn(&mut p);
        assert_eq!((f32s(&r[1][160..176]), f32s(&r[1][208..224])), (vec![1.0, 0.0, 0.0, 1.0], vec![1.0, 0.0, 0.0, 1.0]));
        assert_eq!((f32s(&r[1][176..192]), f32s(&r[1][256..272])[2]), (vec![0.0; 4], 0.05));
        assert_eq!(r[0], bytemuck::bytes_of(&film[0].records[0]), "the other object as the film has it");
        // two squares coloured by subpath: the first green, the second the part's (red)
        let (right, _) = rectangle(0.5, 0.0, 0.125, 0.125); // 44..52 across
        let points = [square.clone(), right].concat();
        let two = bytemuck::cast_slice(&[[0u32, 4, 1, 0], [4, 8, 1, 0]]).to_vec();
        assert_eq!(p.live_colors(7, 0, &[0.0, 1.0, 0.0, n], &[]), Ok(()));
        assert_eq!(p.live_path(7, 0, &points, &two), Ok(8));
        let r = drawn(&mut p);
        assert_eq!(r.len(), 3);
        assert_eq!((f32s(&r[1][160..176]), f32s(&r[2][160..176])), (vec![0.0, 1.0, 0.0, 1.0], vec![1.0, 0.0, 0.0, 1.0]));
        assert_eq!((f32s(&r[1][256..264]), f32s(&r[2][256..264])), (vec![0.0, 4.0], vec![0.0, 4.0]), "each its own path, whole");
        let keys = (r[1][..8].to_vec(), r[2][..8].to_vec());
        assert_eq!(p.pick_all(48.0, 32.0), [7]);
        // new rows keep the pieces; a new path keeps the rows
        assert_eq!(p.live_colors(7, 0, &[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0], &[]), Ok(()));
        let r = drawn(&mut p);
        assert_eq!((r[1][..8].to_vec(), r[2][..8].to_vec()), keys);
        assert_eq!(f32s(&r[2][160..176]), [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(p.live_path(7, 0, &square, &closed), Ok(4));
        let r = drawn(&mut p);
        assert_eq!((r.len(), r[1][..8].to_vec(), f32s(&r[1][160..176])), (2, keys.0.clone(), vec![0.0, 0.0, 1.0, 1.0]));
        // no rows: one paint again, the part's own record restyled
        assert_eq!(p.live_colors(7, 0, &[], &[]), Ok(()));
        assert!(!p.shown.as_ref().unwrap().player.has(u64::from_le_bytes(keys.0.clone().try_into().unwrap())));
        assert_eq!(f32s(&drawn(&mut p)[1][160..176]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(p.live_style(7, 0, &[]), Ok(()));
        assert_eq!(f32s(&drawn(&mut p)[1][160..176]), [0.2, 0.4, 0.6, 1.0]);
        // a reset lets the pieces go
        assert_eq!(p.live_colors(7, 0, &[0.0, 1.0, 0.0, 1.0], &[]), Ok(()));
        let key = u64::from_le_bytes(drawn(&mut p)[1][..8].try_into().unwrap());
        assert!(p.shown.as_ref().unwrap().player.has(key));
        p.reset();
        assert!(!p.shown.as_ref().unwrap().player.has(key));
        assert!(drawn(&mut p).iter().zip(&film[0].records).all(|(a, b)| a[..] == *bytemuck::bytes_of(b)));
    }

    /// The stream is read whole however it is cut: notes come with the number of the take they
    /// belong to, the director's between takes with the newest one's.
    #[test]
    fn notes_come_with_their_take_however_the_stream_is_cut() {
        let mut w = Writer::default();
        w.note(r#"{"scenes": ["A"], "scene": "A"}"#);
        let between = w.drain();
        let mut stream = take(2, None);
        stream.extend(&between);
        stream.extend(take(1, Some(false)));
        stream.extend(&between);
        let read = |cut: usize| {
            let mut p = Projector::default();
            let notes: Vec<u32> = stream.chunks(cut).flat_map(|c| p.feed(c).unwrap()).map(|(n, _)| n).collect();
            (notes, shown(&p), p.coming.as_ref().map(|t| (t.number, t.frames, t.ended)))
        };
        let whole = read(stream.len());
        assert_eq!(whole, (vec![1, 2], Some((1, 2, false)), Some((2, 1, true))));
        for cut in [1, 7, 100] {
            assert_eq!(read(cut), whole);
        }
    }
}

#[cfg(test)]
mod decoder_contract {
    use super::*;

    fn message(op: u8, fields: &[u8]) -> Vec<u8> {
        [(fields.len() as u32 + 1).to_le_bytes().as_slice(), &[op], fields].concat()
    }
    fn start(width: u32, height: u32, fps: f64) -> Vec<u8> {
        message(take::START, &[take::VERSION.to_le_bytes().as_slice(), &width.to_le_bytes(), &height.to_le_bytes(), &fps.to_le_bytes()].concat())
    }
    fn array(key: u64, base: u64, kind: Kind, mode: u8) -> Vec<u8> {
        [key.to_le_bytes().as_slice(), &base.to_le_bytes(), &[kind as u8, mode], &0u32.to_le_bytes()].concat()
    }
    fn frame(repeat: u32) -> Vec<u8> {
        message(take::FRAME, &[repeat.to_le_bytes().as_slice(), &0u32.to_le_bytes(), &1u64.to_le_bytes(), &0u32.to_le_bytes()].concat())
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn arrays_have_immutable_preceding_bases_of_the_same_kind() {
        let mut p = Projector::default();
        p.feed(&start(64, 36, 30.0)).unwrap();
        p.feed(&message(take::ARRAY, &array(1, 0, Kind::Points, pack::ALONE))).unwrap();
        for bad in [
            array(0, 0, Kind::Points, pack::ALONE),
            array(1, 0, Kind::Points, pack::ALONE),
            array(2, 2, Kind::Points, pack::FIRST), // self-cycle
            array(2, 3, Kind::Points, pack::FIRST), // forward reference
            array(2, 1, Kind::Texture, pack::FIRST),
            array(2, 1, Kind::Points, pack::ALONE),
            array(2, 0, Kind::Points, pack::FIRST),
            array(2, 1, Kind::Points, pack::SECOND), // no grandparent
            array(2, 1, Kind::Points, 255),
        ] {
            assert!(p.feed(&message(take::ARRAY, &bad)).is_err());
            assert_eq!(p.shown.as_ref().unwrap().pack.arrays.len(), 1);
        }
        p.feed(&message(take::ARRAY, &array(2, 1, Kind::Points, pack::FIRST))).unwrap();
        p.feed(&message(take::ARRAY, &array(3, 2, Kind::Points, pack::SECOND))).unwrap();
        p.feed(&message(take::END, &[0])).unwrap();
        p.feed(&message(take::NOTE, &[2u32.to_le_bytes().as_slice(), b"{}"].concat())).unwrap();
        p.feed(&start(64, 36, 30.0)).unwrap();
        p.feed(&message(take::ARRAY, &array(1, 0, Kind::Texture, pack::ALONE))).unwrap();
        assert_eq!(p.shown.as_ref().unwrap().pack.arrays[&1].kind, Kind::Points);
        assert_eq!(p.coming.as_ref().unwrap().pack.arrays[&1].kind, Kind::Texture);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn array_dependencies_stop_at_the_writers_keyframe_bound() {
        let mut pack = Pack::default();
        for depth in 0..=pack::DEPTH {
            let mode = if depth == 0 { pack::ALONE } else { pack::FIRST };
            pack.add(&mut Fields(&array(depth as u64 + 1, depth as u64, Kind::Points, mode))).unwrap();
        }
        let deepest = pack::DEPTH as u64 + 1;
        assert!(pack.add(&mut Fields(&array(deepest + 1, deepest, Kind::Points, pack::FIRST))).is_err());
        assert_eq!(pack.arrays.len(), deepest as usize);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn frame_holds_are_positive_checked_and_end_with_the_take() {
        let mut p = Projector::default();
        p.feed(&start(64, 36, 30.0)).unwrap();
        assert!(p.feed(&frame(0)).is_err());
        assert!(p.shown.as_ref().unwrap().shots.is_empty());
        p.feed(&frame(u32::MAX)).unwrap();
        assert!(p.feed(&frame(1)).is_err());
        let t = p.shown.as_ref().unwrap();
        assert_eq!((t.frames, t.shots.len()), (u32::MAX, 1));
        p.feed(&message(take::END, &[0])).unwrap();
        assert!(p.feed(&frame(1)).is_err());
        assert!(p.feed(&message(take::ARRAY, &array(1, 0, Kind::Points, pack::ALONE))).is_err());
        assert_eq!(p.shown.as_ref().unwrap().frames, u32::MAX);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn invalid_start_does_not_replace_the_live_take() {
        let mut p = Projector::default();
        p.feed(&start(64, 36, 30.0)).unwrap();
        for (width, height, fps) in [(0, 36, 30.0), (64, 0, 30.0), (64, 36, 0.0), (64, 36, -1.0), (64, 36, f64::INFINITY), (64, 36, f64::NAN)] {
            assert!(p.feed(&start(width, height, fps)).is_err());
            assert!(p.coming.is_none());
            assert_eq!((p.takes, p.shown.as_ref().unwrap().size), (1, (64, 36)));
        }
    }
}
