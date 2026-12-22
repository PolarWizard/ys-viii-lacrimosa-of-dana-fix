//! The map channel: the world map's pan, zoom and tilt, and the area map's
//! zoom and turn.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use super::{Channel, game_main, lerp};
use crate::fixes::commands::{CGAME, MAP_MODE};
use crate::utils::{read, write};

// GameMain fields.
const MENU_TYPE: usize = 0x1e08; // i32, 1 for the world map
const MENU: usize = 0x1e10;
const AREA_ZOOM: usize = 0x1857cc; // f32

/// CGame+0x2c6a44, the area map's turn against the camera's yaw: i32 tenths
/// of a degree, kept in -1800..=1800.
const AREA_TURN: usize = 0x2c6a44;

// World map menu fields.
const MODE: usize = 0x10; // i32, 1 in the world view, 0 on an area's page
const PAGE: usize = 0x9c; // the page's map id and floor, two i32
const WORLD_FADE: usize = 0x1ac; // f32, the world view is drawn above 0, the page at 0
const TILT: usize = 0x50;
const ZOOM: usize = 0x54;
const PAGE_CURSOR: usize = 0xe4; // x and y
const PAGE_TARGET: usize = 0xec; // x and y, the camera's look point
const WORLD_CURSOR: usize = 0x1f8; // x and y
const WORLD_MATRICES: usize = 0x3a8; // five: two worlds, view, billboard, projection
const WORLD_FLOATS: usize = 5 * 16;
const PAGE_VIEW: usize = 0x568;

/// A cursor that moves further than this (map units) in one step is drawn
/// where the step left it: a mouse click put it there. The stick moves it 2.7.
const CURSOR_MAX_MOVE: f32 = 12.0;

/// Interpolation on, and not switched off by the developer key F3; set
/// before each frame.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// The draws since the last summary that showed a map between two steps.
static BLENDED: AtomicU32 = AtomicU32::new(0);

/// The world map's camera and cursor.
struct World {
    menu: usize,
    world_view: bool,
    page: [i32; 2],
    cursor: [f32; 2],
    /// The world view's matrices, or the page's target, zoom and tilt.
    view: Vec<f32>,
}

impl World {
    /// `None` without the world map open, and while the view it switches to
    /// is not drawn yet.
    ///
    /// # Safety
    ///
    /// `gm` is GameMain.
    unsafe fn read(gm: usize) -> Option<Self> {
        unsafe {
            let menu = read::<usize>(gm + MENU);
            if read::<i32>(gm + MENU_TYPE) != 1 || menu == 0 {
                return None;
            }
            let world_view = read::<i32>(menu + MODE) == 1;
            if world_view != (read::<f32>(menu + WORLD_FADE) > 0.0) {
                return None;
            }
            Some(Self {
                menu,
                world_view,
                page: read(menu + PAGE),
                cursor: read(menu + Self::cursor_at(world_view)),
                view: Self::view_at(world_view).into_iter().map(|at| read(menu + at)).collect(),
            })
        }
    }

    fn cursor_at(world_view: bool) -> usize {
        if world_view { WORLD_CURSOR } else { PAGE_CURSOR }
    }

    fn view_at(world_view: bool) -> Vec<usize> {
        if world_view {
            (0..WORLD_FLOATS).map(|i| WORLD_MATRICES + i * 4).collect()
        } else {
            vec![PAGE_TARGET, PAGE_TARGET + 4, ZOOM, TILT]
        }
    }

    /// Whether `self` is the view `prev` moved on, not another page or view.
    fn follows(&self, prev: &Self) -> bool {
        (self.menu, self.world_view, self.page) == (prev.menu, prev.world_view, prev.page)
    }

    /// Shows the view `t` of the way from `prev`.
    ///
    /// # Safety
    ///
    /// `self` is the open menu's.
    unsafe fn blend(&self, prev: &Self, t: f32) {
        for (i, at) in Self::view_at(self.world_view).into_iter().enumerate() {
            unsafe { write(self.menu + at, lerp(prev.view[i], self.view[i], t)) };
        }
        if (self.cursor[0] - prev.cursor[0]).hypot(self.cursor[1] - prev.cursor[1]) <= CURSOR_MAX_MOVE {
            let at = self.menu + Self::cursor_at(self.world_view);
            unsafe { write(at, super::mix(prev.cursor, self.cursor, t)) };
        }
    }

    /// Writes the step's values back, and the view matrix that the page's
    /// draw makes of them.
    ///
    /// # Safety
    ///
    /// `self` is the open menu's.
    unsafe fn restore(&self) {
        for (i, at) in Self::view_at(self.world_view).into_iter().enumerate() {
            unsafe { write(self.menu + at, self.view[i]) };
        }
        unsafe { write(self.menu + Self::cursor_at(self.world_view), self.cursor) };
        if let [x, y, zoom, tilt] = self.view[..] {
            unsafe { write(self.menu + PAGE_VIEW, page_view(x, y, zoom, tilt)) };
        }
    }
}

/// The view matrix `WarpMenu_DrawMapBody` builds for an area's page (row
/// vectors): the camera 300 / zoom from the target (x, y, 0), tilted about
/// the x axis.
fn page_view(x: f32, y: f32, zoom: f32, tilt: f32) -> [f32; 16] {
    let (s, c) = tilt.sin_cos();
    [1.0, 0.0, 0.0, 0.0, 0.0, -s, -c, 0.0, 0.0, -c, s, 0.0, -x, y * s, 300.0 / zoom + y * c, 1.0]
}

/// The area map's zoom and turn.
#[derive(Clone, Copy, PartialEq)]
struct Area {
    zoom: f32,
    turn: i32,
}

impl Area {
    /// `None` without the area map open.
    ///
    /// # Safety
    ///
    /// `gm` is GameMain, and `cgame` CGame.
    unsafe fn read(gm: usize, cgame: usize) -> Option<Self> {
        unsafe {
            (read::<i32>(cgame + MAP_MODE) == 1)
                .then(|| Self { zoom: read(gm + AREA_ZOOM), turn: read(cgame + AREA_TURN) })
        }
    }

    /// # Safety
    ///
    /// As `read`.
    unsafe fn write(&self, gm: usize, cgame: usize) {
        unsafe {
            write(gm + AREA_ZOOM, self.zoom);
            write(cgame + AREA_TURN, self.turn);
        }
    }

    /// `t` of the way to `cur`, turned the short way round.
    fn blend(&self, cur: &Self, t: f32) -> Self {
        let turned = (cur.turn - self.turn + 5400).rem_euclid(3600) - 1800;
        Self { zoom: lerp(self.zoom, cur.zoom, t), turn: self.turn + (turned as f32 * t).round() as i32 }
    }
}

#[derive(Default)]
pub(super) struct Maps {
    /// Both maps before the last step.
    prev_world: Option<World>,
    prev_area: Option<Area>,
    /// What A wrote over.
    open_world: Option<World>,
    open_area: Option<Area>,
}

/// Called before every frame with whether the channel runs.
pub(super) fn enable(on: bool) {
    ENABLED.store(on, Relaxed);
}

/// The counts since the last call, for the fixed step's summary.
pub(super) fn take_summary() -> String {
    format!("{} map views", BLENDED.swap(0, Relaxed))
}

/// GameMain and CGame, once there is a GameMain and while the channel runs.
fn game(cglobal: usize) -> Option<(usize, usize)> {
    let gm = game_main(cglobal);
    (gm != 0 && ENABLED.load(Relaxed)).then(|| (gm, unsafe { read(cglobal + CGAME) }))
}

impl Channel for Maps {
    fn snapshot(&mut self, cglobal: usize) {
        let game = game(cglobal);
        self.prev_world = game.and_then(|(gm, _)| unsafe { World::read(gm) });
        self.prev_area = game.and_then(|(gm, cgame)| unsafe { Area::read(gm, cgame) });
    }

    fn open(&mut self, cglobal: usize, alpha: f32, snap: bool) {
        if snap {
            self.forget();
        }
        let Some((gm, cgame)) = game(cglobal) else {
            return;
        };
        if let Some(prev) = &self.prev_world
            && let Some(cur) = unsafe { World::read(gm) }
            && cur.follows(prev)
            && (cur.cursor != prev.cursor || cur.view != prev.view)
        {
            unsafe { cur.blend(prev, alpha) };
            self.open_world = Some(cur);
            BLENDED.fetch_add(1, Relaxed);
        }
        if let Some(prev) = self.prev_area
            && let Some(cur) = unsafe { Area::read(gm, cgame) }
            && cur != prev
        {
            unsafe { prev.blend(&cur, alpha).write(gm, cgame) };
            self.open_area = Some(cur);
            BLENDED.fetch_add(1, Relaxed);
        }
    }

    fn close(&mut self, cglobal: usize) {
        if let Some(cur) = self.open_world.take() {
            unsafe { cur.restore() };
        }
        if let Some(cur) = self.open_area.take() {
            unsafe { cur.write(game_main(cglobal), read(cglobal + CGAME)) };
        }
    }

    fn forget(&mut self) {
        self.prev_world = None;
        self.prev_area = None;
    }
}

/// Shows the world map's camera and cursor, and the area map's zoom and
/// turn, between the last two steps, so both maps move at the display rate.
/// In builds with developer keys, F3 switches it with the HUD's channel. The
/// fades between the world view and an area's page keep the last step's
/// value.
///
/// # How it was found
///
/// - The world map menu is the object at GameMain+0x1e10 while the menu type
///   GameMain+0x1e08 is 1 (`WarpMenu_Open` 0x140321780). `WarpMenu_Update`
///   0x14030bf40 runs in the step and, by the mode +0x10, calls
///   `WarpMenu_UpdateInput` 0x14030d930 on an area's page or
///   `WarpMenu_UpdateWorldMode` 0x14030f290 in the world view. Both add the
///   stick's velocity to the cursor (+0xe4, or +0x1f8), move the camera's
///   target (+0xec, or +0x208) half the way to it (0x14030ed3c, 0x14031061a),
///   and step the zoom +0x54 and the tilt +0x50. At full tilt the cursor
///   moves 2.67 map units a step, where the screen is 62 units high at the
///   page's first zoom.
/// - World view: the step builds five matrices from the target, zoom and tilt
///   it starts with: world +0x3a8, the area model's world +0x3e8, view
///   +0x428, billboard +0x468 and projection +0x4a8.
///   `WarpMenu_DrawWorldView` 0x14031b850 draws with these and the cursor
///   while the fade +0x1ac is above 0.
/// - Page: `WarpMenu_DrawMapBody` 0x1403169d0 builds its matrices in the draw
///   while +0x1ac is 0 or less, from target, zoom and tilt, and stores them
///   at +0x4e8..+0x627. `WarpMenu_UnprojectCanvasPoint` 0x14031c810 reads two
///   of them back: the view +0x568 and the projection +0x5e8, which depends
///   on nothing the step moves.
/// - The mouse: both input functions put the cursor at the unprojected
///   pointer only in a step that sees a left click. They test mouse event
///   bit 1 (0x14030dc6b, 0x14030fa24), which `PcMouse_Update` 0x14002ae30
///   sets only when the button goes down (0x14002b2e5); a held button is
///   bit 2, which neither tests.
/// - The page's view: `Mtx44_LookAt` 0x140404340 from the eye, the target
///   plus (0, 300 / zoom, 0) turned about x by the tilt, to the target, with
///   (0, -1, 0) turned back by the tilt as up. The three axes come out as (1,
///   0, 0), (0, -sin, -cos) and (0, -cos, sin), and the translation as (-x, y
///   sin, 300 / zoom + y cos).
/// - A page changes with its map id or floor (+0x9c, +0xa0): `WarpMenu_Update`
///   copies the next page's slot over the shown one once it has faded out,
///   and `WarpMenu_SelectPage` 0x14031dde0 fills it when a page opens from
///   the world view. Each places the camera anew. Nothing else moves the
///   target but the easing and the script scroll at +0x74..+0x88.
/// - Area map: while CGame+0x2c7100 is 1, `FUN_140279c40` in the step changes
///   the zoom GameMain+0x1857cc (0x14027aca3) by up to 0.05 with a key or
///   stick and 0.4 with a wheel notch, and the turn CGame+0x2c6a44
///   (0x14027ab8c), by 1.6 degrees a step with a key; facing north eases the
///   turn over many steps. The draw reads both in
///   `Pass_MinimapRender` 0x140285840, `Minimap_DrawHUD` 0x1402b2a60 and
///   `Camera_SelectActive` 0x140208e20. The map's centre is the camera's
///   target, which the camera channel blends.
///
/// # Why it works
///
/// - D copies the fields of an open map, and A writes the blend over them.
///   On a page, the draw then builds every matrix from the blended target,
///   zoom and tilt. In the world view, the blend of the finished matrices is
///   a view between the two: a pan moves only translations, a zoom scales
///   the view's depth, and a tilt turns the view by about a degree a step at
///   most, too little for the component-wise blend to shorten an axis
///   visibly.
/// - B writes the step's values back, and over the page's view the one the
///   draw would have built from them, so the mouse picks the point the step
///   would have found, whatever part of a step the draw showed.
/// - Another menu, page or view than D saw, and a view that was not drawn at
///   D, are shown as the step left them: nothing slides in from the page
///   before. A cursor that a click puts more than 12 units away appears
///   there at once and stays, and the camera then eases to it: the
///   crosshair only ever closes in on the screen's centre.
/// - The area map blends only when it was open at D and still is, so the zoom
///   that its opening sets and the turn that its closing clears are shown at
///   once, and turns the short way across the wrap
///   at 180 degrees.
pub(super) fn channel() -> Maps {
    Maps::default()
}
