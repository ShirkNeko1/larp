//! The menu's World page (`larp_game::settings::Target::World`): the
//! game's weather and clock, a vehicle spawn, and actions on the player
//! and their vehicle, by the title's own code (`larp_game::hooks::WorldNatives`).
//!
//! The menu only queues a request ([`from_menu`]); the title's update
//! thread takes the queue at the start of its next in-game tick ([`tick`],
//! from `apps/larp` `hooks.rs` `ingame_ticking`) and calls the title there,
//! the thread its scripts and cheats run on. With nothing asked a tick
//! costs one atomic load. The asks of the clock wait until its object is
//! there: it is not at the first in-game tick, and a clock native called
//! then crashed (2026-12-09), while the weather, the speed and the entities
//! are asked all the same. The game's weather, clock and speed,
//! and the switches that hold while on, are kept in the settings file
//! (`larp_hle::settings`) and put back at a start; a switch is put on the
//! player, and on their last vehicle, again when either is another one (a
//! new or other player after a death or a switch of character, another
//! vehicle), so a saved choice outlives the game undoing it. An action (a
//! spawn, a repair, a heal, a wanted level) acts once and is never written.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::hooks::{Function, Native, WorldNatives};
use larp_game::settings::{CLOCK_TIMES, TIME_SCALES, WEATHERS, World};

/// How long a weather change takes, in seconds (as the title's scripts ask).
const TRANSITION_SECONDS: f32 = 5.0;

/// One thing asked of the game.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Ask {
    /// A weather type's hash, or `None` for the title's own weather back.
    Weather(Option<u32>),
    WeatherFrozen(bool),
    ClockAt(i32, i32),
    ClockShift(i32),
    ClockPaused(bool),
    /// A model's key.
    Spawn(u64),
    Repair,
    Clean,
    Upright,
    Fuel,
    Nitro,
    Boost,
    VehicleInvincible(bool),
    BulletproofTyres(bool),
    Seatbelt(bool),
    Heal,
    RefillAmmo,
    Invincible(bool),
    NoRagdoll(bool),
    InfiniteAmmo(bool),
    InfiniteStamina(bool),
    /// A wanted level, 0 cleared.
    Wanted(i32),
    NeverWanted(bool),
    TimeScale(f32),
}

impl Ask {
    /// Whether the ask reads or writes the title's clock object: only there
    /// once the world is made, and only reachable from a script context.
    fn needs_clock(self) -> bool {
        matches!(self, Ask::ClockAt(..) | Ask::ClockShift(..) | Ask::ClockPaused(..))
    }
}

/// The game's own most wanted level, kept while "never wanted" holds it
/// at 0 (-1: not held).
static MAX_WANTED: AtomicI32 = AtomicI32::new(-1);

/// The switches that hold while on, a bit each in [`KEPT`]: the menu's
/// choice, and at a start the file's value, say which are wanted.
const KEEP_INVINCIBLE: u32 = 1 << 0;
const KEEP_NO_RAGDOLL: u32 = 1 << 1;
const KEEP_INFINITE_AMMO: u32 = 1 << 2;
const KEEP_INFINITE_STAMINA: u32 = 1 << 3;
const KEEP_SEATBELT: u32 = 1 << 4;
const KEEP_NEVER_WANTED: u32 = 1 << 5;
const KEEP_VEHICLE_INVINCIBLE: u32 = 1 << 6;
const KEEP_BULLETPROOF_TYRES: u32 = 1 << 7;
/// The switches of the player's, and of their last vehicle's.
const PED_KEEPS: u32 = KEEP_INVINCIBLE | KEEP_NO_RAGDOLL | KEEP_INFINITE_AMMO | KEEP_INFINITE_STAMINA | KEEP_SEATBELT | KEEP_NEVER_WANTED;
const VEHICLE_KEEPS: u32 = KEEP_VEHICLE_INVINCIBLE | KEEP_BULLETPROOF_TYRES;
/// Each of them, in the order they are put back and logged.
const PED_SWITCHES: [u32; 6] = [KEEP_INVINCIBLE, KEEP_NO_RAGDOLL, KEEP_INFINITE_AMMO, KEEP_INFINITE_STAMINA, KEEP_SEATBELT, KEEP_NEVER_WANTED];
const VEHICLE_SWITCHES: [u32; 2] = [KEEP_VEHICLE_INVINCIBLE, KEEP_BULLETPROOF_TYRES];

/// What the switches want kept, from the menu's thread; the update thread
/// reads it every tick while any of them is on.
static KEPT: AtomicU32 = AtomicU32::new(0);
/// The player and the last vehicle the switches were put on last (their
/// handle, 0 none). Update thread only.
static KEPT_ON_PED: AtomicU64 = AtomicU64::new(0);
static KEPT_ON_VEHICLE: AtomicU64 = AtomicU64::new(0);

/// The push forward's speed, in m/s (about 110 km/h).
const BOOST_SPEED: f32 = 30.0;

static QUEUE: Mutex<VecDeque<Ask>> = Mutex::new(VecDeque::new());
/// The queue has something, or a spawn's clean-up is due: the one thing a
/// tick reads while neither.
static PENDING: AtomicBool = AtomicBool::new(false);
/// Ticks the asks of the clock have waited for its object (0: none waiting).
/// Update thread only.
static CLOCK_WAITED: AtomicU32 = AtomicU32::new(0);
/// After this many ticks (about ten seconds at 60) the clock is taken to
/// never come in this session, and its asks are said so rather than kept.
const CLOCK_WAIT: u32 = 600;
/// Ticks until a spawned vehicle's clean-up (0: none due). Read only on the
/// update thread.
static CLEAN_IN: AtomicU32 = AtomicU32::new(0);
/// A spawn makes its vehicle once the model streams in: the clean-up waits
/// about a second and a half (as CptnTrainer's).
const CLEAN_AFTER: u32 = 90;
/// Looks again this many ticks later while the vehicle is not there yet
/// (a model streamed in slowly), up to [`CLEAN_TRIES`] times.
const CLEAN_AGAIN: u32 = 60;
const CLEAN_TRIES: u32 = 4;
/// The looks left for the current spawn's clean-up. Update thread only.
static CLEAN_LEFT: AtomicU32 = AtomicU32::new(0);
/// How far from the player the spawned vehicle is looked for, in metres
/// (the spawn puts it about 10 m ahead; the player may have moved).
const CLEAN_RADIUS: f32 = 40.0;

/// What was found in the image: each handler's address, 0 where this build
/// has none or its code is not the table's.
#[derive(Default)]
struct Found {
    set_weather_type: usize,
    clear_override_weather: usize,
    clear_weather_type_persist: usize,
    set_weather_type_frozen: usize,
    set_clock_time: usize,
    get_clock_hours: usize,
    get_clock_minutes: usize,
    pause_clock: usize,
    player_ped_id: usize,
    get_players_last_vehicle: usize,
    set_vehicle_fixed: usize,
    set_vehicle_dirt_level: usize,
    place_entity_on_ground_properly: usize,
    set_entity_invincible: usize,
    set_ped_can_ragdoll: usize,
    set_ped_infinite_ammo_clip: usize,
    clear_player_wanted_level: usize,
    get_entity_coords: usize,
    get_closest_vehicle: usize,
    set_vehicle_doors_locked: usize,
    set_vehicle_doors_locked_for_ped: usize,
    set_vehicle_influences_wanted_level: usize,
    set_vehicle_is_stolen: usize,
    set_vehicle_tyres_can_burst: usize,
    set_petrol_level_fraction: usize,
    set_nitrous_level: usize,
    set_vehicle_forward_speed: usize,
    set_ped_can_be_knocked_off_vehicle: usize,
    refill_ammo_in_current_ped_weapon: usize,
    set_stamina_depletion_multiplier: usize,
    set_player_wanted_level: usize,
    set_time_scale: usize,
    get_max_wanted_level: usize,
    set_max_wanted_level: usize,
    set_police_ignore_player: usize,
    set_wanted_suppressed: usize,
    vehicle_spawn: usize,
    health_cheat: usize,
    /// The state lookup the clock natives read the game state by: the
    /// script context's id (`WorldNatives::world_state_id`, title+0x4F61F00)
    /// and the state for it (`WorldNatives::world_state`, title+0x4F61F30),
    /// 0 where this build has neither.
    world_state_id: usize,
    world_state: usize,
}

static FOUND: OnceLock<Found> = OnceLock::new();

/// The title's hash of a name (Jenkins one-at-a-time, lower case): weather
/// types.
pub const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        h = h.wrapping_add(bytes[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// A model's key: the low 64 bits (h1) of MurmurHash3_x64_128, seed 0, of
/// its lower-case name.
pub fn model_key(name: &str) -> u64 {
    const C1: u64 = 0x87C3_7B91_1142_53D5;
    const C2: u64 = 0x4CF5_AD43_2745_937F;
    fn fmix(mut k: u64) -> u64 {
        k ^= k >> 33;
        k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        k ^= k >> 33;
        k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        k ^ (k >> 33)
    }
    let data = name.to_ascii_lowercase().into_bytes();
    let (mut h1, mut h2) = (0u64, 0u64);
    let blocks = data.chunks_exact(16);
    let tail = blocks.remainder();
    for block in blocks {
        let k1 = u64::from_le_bytes(block[..8].try_into().unwrap());
        let k2 = u64::from_le_bytes(block[8..].try_into().unwrap());
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52DC_E729);
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x3849_5AB5);
    }
    let mut k1 = 0u64;
    let mut k2 = 0u64;
    for (i, &b) in tail.iter().enumerate() {
        if i < 8 {
            k1 |= u64::from(b) << (8 * i);
        } else {
            k2 |= u64::from(b) << (8 * (i - 8));
        }
    }
    if tail.len() > 8 {
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    }
    if !tail.is_empty() {
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    let len = data.len() as u64;
    h1 ^= len;
    h2 ^= len;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1.wrapping_add(h2)
}

/// The handler of `n` in the image at `base`, if its first bytes write the
/// native's hash (`mov rcx, imm64`, its error path).
///
/// # Safety
/// The image is mapped at `base` and `n` lies in it.
unsafe fn native_at(base: usize, name: &str, n: &Native) -> usize {
    let at = base + n.rva;
    // SAFETY: by the contract, readable code of the image.
    let code = unsafe { std::slice::from_raw_parts(at as *const u8, 0x100) };
    let mut pattern = [0x48, 0xB9, 0, 0, 0, 0, 0, 0, 0, 0];
    pattern[2..].copy_from_slice(&n.hash.to_le_bytes());
    if code.windows(pattern.len()).any(|w| w == pattern) {
        at
    } else {
        tracing::warn!("world: {name} at title+{:#x} is not the expected handler; what needs it does nothing", n.rva);
        0
    }
}

/// The function `f` in the image at `base`, if its first bytes are the
/// table's.
///
/// # Safety
/// As [`native_at`].
unsafe fn function_at(base: usize, name: &str, f: &Function) -> usize {
    let at = base + f.rva;
    // SAFETY: by the contract, readable code of the image.
    let code = unsafe { std::slice::from_raw_parts(at as *const u8, f.entry.len()) };
    if code == f.entry {
        at
    } else {
        tracing::warn!("world: {name} at title+{:#x} is not the expected code; what needs it does nothing", f.rva);
        0
    }
}

/// Finds what the World page calls in the image at `base` (`apps/larp`
/// `hooks.rs`).
///
/// # Safety
/// The table is for this exact image (its hash), mapped at `base`.
pub unsafe fn install(base: usize, w: &WorldNatives) {
    macro_rules! found {
        ($($native:ident),* ; $($function:ident),*) => {
            // SAFETY: the caller's image.
            Found {
                $($native: unsafe { native_at(base, stringify!($native), &w.$native) },)*
                $($function: unsafe { function_at(base, stringify!($function), &w.$function) },)*
            }
        };
    }
    let found = found!(
        set_weather_type, clear_override_weather, clear_weather_type_persist, set_weather_type_frozen,
        set_clock_time, get_clock_hours, get_clock_minutes, pause_clock, player_ped_id,
        get_players_last_vehicle, set_vehicle_fixed, set_vehicle_dirt_level, place_entity_on_ground_properly,
        set_entity_invincible, set_ped_can_ragdoll, set_ped_infinite_ammo_clip, clear_player_wanted_level,
        get_entity_coords, get_closest_vehicle, set_vehicle_doors_locked, set_vehicle_doors_locked_for_ped,
        set_vehicle_influences_wanted_level, set_vehicle_is_stolen, set_vehicle_tyres_can_burst,
        set_petrol_level_fraction, set_nitrous_level, set_vehicle_forward_speed, set_ped_can_be_knocked_off_vehicle,
        refill_ammo_in_current_ped_weapon, set_stamina_depletion_multiplier, set_player_wanted_level, set_time_scale,
        get_max_wanted_level, set_max_wanted_level, set_police_ignore_player, set_wanted_suppressed;
        vehicle_spawn, health_cheat, world_state_id, world_state
    );
    let _ = FOUND.set(found);
}

/// Whether the World page is wanted: `LARP_WORLD_MENU=1` (off by default).
/// Off, the menu has no World page and nothing of the title is looked up.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_WORLD_MENU"))
}

/// Whether this build has the World page's calls.
pub fn available() -> bool {
    FOUND.get().is_some_and(|f| f.set_weather_type != 0)
}

/// A line for the menu: empty, or why the page does nothing.
pub fn status() -> String {
    if available() { String::new() } else { "not available in this game build".to_owned() }
}

/// The bit in [`KEPT`] of a switch that holds while on; none for a state
/// the game keeps itself (the weather, the clock, its speed) and for an
/// action.
fn keep_bit(what: World) -> Option<u32> {
    Some(match what {
        World::Invincible => KEEP_INVINCIBLE,
        World::NoRagdoll => KEEP_NO_RAGDOLL,
        World::InfiniteAmmo => KEEP_INFINITE_AMMO,
        World::InfiniteStamina => KEEP_INFINITE_STAMINA,
        World::Seatbelt => KEEP_SEATBELT,
        World::NeverWanted => KEEP_NEVER_WANTED,
        World::VehicleInvincible => KEEP_VEHICLE_INVINCIBLE,
        World::BulletproofTyres => KEEP_BULLETPROOF_TYRES,
        World::Weather | World::WeatherFrozen | World::Clock | World::ClockPaused | World::TimeScale | World::Spawn | World::Vehicle | World::Player | World::Wanted => return None,
    })
}

/// A choice of a World option (`None`: its default), from the menu or, at a
/// start, from the settings file: queued for the next in-game tick. A switch
/// is also recorded as what the game is kept at, and put on the player or
/// their vehicle again whenever either is another one.
pub fn from_menu(what: World, value: Option<f64>) {
    let index = value.map(|v| v as usize);
    let on = value == Some(1.0);
    if let Some(bit) = keep_bit(what) {
        let was = KEPT.load(Ordering::Relaxed);
        let to = if on { was | bit } else { was & !bit };
        if to != was {
            KEPT.store(to, Ordering::Relaxed);
            PENDING.store(true, Ordering::Release);
        }
    }
    
    let ask = match what {
        World::Weather => Ask::Weather(index.and_then(|i| WEATHERS.get(i)).map(|name| joaat(name))),
        World::WeatherFrozen => Ask::WeatherFrozen(on),
        World::Clock => match index {
            Some(i) if i < CLOCK_TIMES.len() => Ask::ClockAt(CLOCK_TIMES[i].0, CLOCK_TIMES[i].1),
            Some(i) if i == CLOCK_TIMES.len() => Ask::ClockShift(1),
            Some(_) => Ask::ClockShift(-1),
            None => return,
        },
        World::ClockPaused => Ask::ClockPaused(on),
        World::Spawn => match index.and_then(|i| larp_game::vehicles::VEHICLES.get(i)) {
            Some(v) => Ask::Spawn(model_key(v.model)),
            None => return,
        },
        World::Vehicle => match index {
            Some(0) => Ask::Repair,
            Some(1) => Ask::Clean,
            Some(2) => Ask::Upright,
            Some(3) => Ask::Fuel,
            Some(4) => Ask::Nitro,
            Some(5) => Ask::Boost,
            _ => return,
        },
        World::VehicleInvincible => Ask::VehicleInvincible(on),
        World::BulletproofTyres => Ask::BulletproofTyres(on),
        World::Seatbelt => Ask::Seatbelt(on),
        World::Player => match index {
            Some(0) => Ask::Heal,
            Some(1) => Ask::RefillAmmo,
            _ => return,
        },
        World::InfiniteStamina => Ask::InfiniteStamina(on),
        World::Wanted => match index {
            Some(level) => Ask::Wanted(level.min(5) as i32),
            None => return,
        },
        World::NeverWanted => Ask::NeverWanted(on),
        World::TimeScale => Ask::TimeScale(index.and_then(|i| TIME_SCALES.get(i)).copied().unwrap_or(1.0)),
        World::Invincible => Ask::Invincible(on),
        World::NoRagdoll => Ask::NoRagdoll(on),
        World::InfiniteAmmo => Ask::InfiniteAmmo(on),
    };
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back(ask);
    PENDING.store(true, Ordering::Release);
}

/// A native's call context, as its handler reads it.
#[repr(C)]
struct Context {
    args: *mut u64,
    result: *mut u64,
    count: i32,
    /// Room for what other handlers keep after the count.
    rest: [u32; 23],
}

/// Argument or result cells, 16-byte aligned (an entity's two cells are
/// moved as one 16-byte value).
#[repr(C, align(16))]
struct Cells([u64; 8]);

/// Calls the handler at `at` with `args`; its first four result cells.
/// Nothing for a handler this build lacks (0).
///
/// # Safety
/// `at` is a native's handler that takes `args`, on the title's update
/// thread.
unsafe fn call(at: usize, args: &[u64]) -> [u64; 4] {
    if at == 0 {
        return [0; 4];
    }
    let mut cells = Cells([0; 8]);
    let n = args.len().min(8);
    cells.0[..n].copy_from_slice(&args[..n]);
    let mut result = Cells([0; 8]);
    let mut context = Context { args: cells.0.as_mut_ptr(), result: result.0.as_mut_ptr(), count: n as i32, rest: [0; 23] };
    // SAFETY: by the contract, a handler of this type.
    let handler: extern "system" fn(*mut Context) = unsafe { std::mem::transmute(at) };
    handler(&mut context);
    [result.0[0], result.0[1], result.0[2], result.0[3]]
}

/// An entity's two cells, `None` for no entity.
fn entity(r: [u64; 4]) -> Option<[u64; 2]> {
    (r[0] != 0).then_some([r[0], r[1]])
}

/// The game state the title's clock natives read, or 0: the script
/// context's id ([`Found::world_state_id`]) looked up
/// ([`Found::world_state`], which takes the natives' lock itself). The id is
/// per thread and only there while its script context is: called from the
/// update thread outside one, both the id and the state are 0, and so is the
/// clock the title's own getter (title+0xA54D90) gives then.
///
/// # Safety
/// As [`call`]: the image is mapped at the base `install` found it at, and
/// this is the title's update thread.
unsafe fn game_state(f: &Found) -> usize {
    if f.world_state_id == 0 || f.world_state == 0 {
        return 0;
    }
    let mut id = 0u32;
    // SAFETY: by the contract; the function writes the context's id to the
    // cell it is given (0 outside a script context) and touches nothing else.
    let read_id: unsafe extern "system" fn(*mut u32) = unsafe { std::mem::transmute(f.world_state_id) };
    unsafe { read_id(&mut id) };
    if id == 0 {
        return 0;
    }
    // SAFETY: as above; 0 for an id it has no state for.
    let lookup: unsafe extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(f.world_state) };
    unsafe { lookup(id) }
}

/// Whether the title's clock object is there: the game state's +0x378, what
/// its clock natives write. The first in-game tick comes before it (and
/// before the state is reachable), and a clock native called then read it at
/// null: PAUSE_CLOCK at the first tick, title+0x29974E8 `mov al, [rcx+0x123]`
/// with rcx 0, 0xC0000005.
///
/// # Safety
/// As [`game_state`].
unsafe fn clock_up(f: &Found) -> bool {
    if f.world_state_id == 0 || f.world_state == 0 {
        // The lookup is not found in this build: nothing says the clock is
        // not there, and the page does as it always did.
        return true;
    }
    let state = unsafe { game_state(f) };
    if state == 0 {
        // No script context, or no state yet: a clock native would read the
        // clock of nothing.
        return false;
    }
    // SAFETY: by the contract, a state the title keeps mapped while its
    // update thread runs; the clock is made once and never freed.
    unsafe { (state as *const u8).add(0x378).cast::<usize>().read_unaligned() != 0 }
}

/// At the start of an in-game tick, on the title's update thread: what was
/// asked, if anything.
pub fn tick() {
    if !PENDING.load(Ordering::Relaxed) {
        return;
    }
    let Some(found) = FOUND.get() else { return };
    // SAFETY: as `run`'s contract: the image is the one `install` found the
    // natives in, and this is the title's update thread.
    let clock = unsafe { clock_up(found) };
    tick_when(found, clock);
}

/// [`tick`], with the title's clock told: `clock` is its object being there.
/// Kept apart from the probe to be tested with no image at all. Only the asks
/// that read or write the clock wait for it: the weather, the speed and the
/// entities are there before it and are asked at once.
fn tick_when(found: &Found, clock: bool) {
    let clean_in = CLEAN_IN.load(Ordering::Relaxed);
    if clean_in > 0 {
        CLEAN_IN.store(clean_in - 1, Ordering::Relaxed);
        if clean_in == 1 {
            // SAFETY: as below.
            match unsafe { clean_spawned(found) } {
                Ok(what) => tracing::info!("world: {what}"),
                Err(why) => {
                    let left = CLEAN_LEFT.load(Ordering::Relaxed);
                    if left > 0 {
                        CLEAN_LEFT.store(left - 1, Ordering::Relaxed);
                        CLEAN_IN.store(CLEAN_AGAIN, Ordering::Relaxed);
                    } else {
                        tracing::info!("world: spawn clean-up not done: {why}");
                    }
                }
            }
        }
    }
    // Never waits for the menu's thread: a queue it holds now is taken next tick.
    let Ok(mut queue) = QUEUE.try_lock() else { return };
    // The asks of the clock wait for its object, and run on the tick it is
    // there; what needs no clock is asked at once, as the first in-game tick
    // comes before the clock is made.
    let waited = CLOCK_WAITED.load(Ordering::Relaxed);
    let mut asks = Vec::new();
    let mut held = VecDeque::new();
    while let Some(ask) = queue.pop_front() {
        if !ask.needs_clock() || clock {
            asks.push(ask);
        } else if waited >= CLOCK_WAIT {
            // A clock that is not there after this long is taken to never
            // come in this session: said so once, not looked for every tick.
            tracing::info!("world: {ask:?} not done: the world's clock is not there");
        } else {
            held.push_back(ask);
        }
    }
    let holding = !held.is_empty();
    // The asks that wait go back in front, in their order.
    for ask in held.into_iter().rev() {
        queue.push_front(ask);
    }
    CLOCK_WAITED.store(if holding { waited.saturating_add(1) } else { 0 }, Ordering::Relaxed);
    PENDING.store(CLEAN_IN.load(Ordering::Relaxed) > 0 || !queue.is_empty(), Ordering::Release);
    drop(queue);
    for ask in asks {
        // SAFETY: the handlers `install` found, on the update thread, with
        // the arguments each takes (`larp_game::hooks::WorldNatives`).
        match unsafe { run(found, ask, clock) } {
            Ok(what) => tracing::info!("world: {what}"),
            Err(why) => tracing::info!("world: {ask:?} not done: {why}"),
        }
    }
    // SAFETY: as above.
    unsafe { reconcile(found) };
    // A switch that holds is looked at every tick: the player and their
    // vehicle may be another one (a death, another character, another car).
    if KEPT.load(Ordering::Relaxed) & (PED_KEEPS | VEHICLE_KEEPS) != 0 || CLEAN_IN.load(Ordering::Relaxed) > 0 {
        PENDING.store(true, Ordering::Release);
    }
}

/// Puts the switches that hold on the player and on their last vehicle,
/// when either is not the one they were put on last, and keeps looking
/// while there is none. On the update thread, after the asks.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn reconcile(f: &Found) {
    let kept = KEPT.load(Ordering::Relaxed);
    let ped_bits = kept & PED_KEEPS;
    if ped_bits == 0 {
        KEPT_ON_PED.store(0, Ordering::Relaxed);
    } else {
        // SAFETY: as this function's contract; it takes no arguments.
        let ped = entity(unsafe { call(f.player_ped_id, &[]) });
        match ped {
            Some(p) if p[0] != KEPT_ON_PED.load(Ordering::Relaxed) => {
                // SAFETY: as this function's contract.
                unsafe { keep_ped(f, p, ped_bits) };
                KEPT_ON_PED.store(p[0], Ordering::Relaxed);
            }
            Some(_) => {}
            None => KEPT_ON_PED.store(0, Ordering::Relaxed),
        }
    }
    let vehicle_bits = kept & VEHICLE_KEEPS;
    if vehicle_bits == 0 {
        KEPT_ON_VEHICLE.store(0, Ordering::Relaxed);
    } else {
        // SAFETY: as this function's contract; it takes no arguments.
        let near = entity(unsafe { call(f.get_players_last_vehicle, &[]) });
        match near {
            Some(v) if v[0] != KEPT_ON_VEHICLE.load(Ordering::Relaxed) => {
                // SAFETY: as this function's contract.
                unsafe { keep_vehicle(f, v, vehicle_bits) };
                KEPT_ON_VEHICLE.store(v[0], Ordering::Relaxed);
            }
            Some(_) => {}
            // No vehicle now: the next one is kept when it comes.
            None => KEPT_ON_VEHICLE.store(0, Ordering::Relaxed),
        }
    }
}

/// Puts the player's switches in `bits` on ped `p`, and says so.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn keep_ped(f: &Found, p: [u64; 2], bits: u32) {
    for bit in PED_SWITCHES {
        if bits & bit != 0 {
            // SAFETY: as this function's contract.
            unsafe { ped_switch(f, p, bit, true) };
        }
    }
    tracing::info!("world: kept on the player: {}", switch_names(bits & PED_KEEPS));
}

/// Puts the vehicle's switches in `bits` on vehicle `v`, and says so.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn keep_vehicle(f: &Found, v: [u64; 2], bits: u32) {
    for bit in VEHICLE_SWITCHES {
        if bits & bit != 0 {
            // SAFETY: as this function's contract.
            unsafe { vehicle_switch(f, v, bit, true) };
        }
    }
    tracing::info!("world: kept on the player's last vehicle: {}", switch_names(bits & VEHICLE_KEEPS));
}

/// One of the player's switches, on or off.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn ped_switch(f: &Found, p: [u64; 2], bit: u32, on: bool) {
    let flag = u64::from(on);
    // SAFETY: as this function's contract, each call with its native's
    // arguments.
    unsafe {
        match bit {
            KEEP_INVINCIBLE => {
                call(f.set_entity_invincible, &[p[0], p[1], flag]);
            }
            KEEP_NO_RAGDOLL => {
                // The native's "can ragdoll": the opposite.
                call(f.set_ped_can_ragdoll, &[p[0], p[1], u64::from(!on)]);
            }
            KEEP_INFINITE_AMMO => {
                call(f.set_ped_infinite_ammo_clip, &[p[0], p[1], flag]);
            }
            KEEP_INFINITE_STAMINA => {
                // The depletion multiplier: 0 never tires, 1 the game's own.
                let by: f32 = if on { 0.0 } else { 1.0 };
                call(f.set_stamina_depletion_multiplier, &[p[0], p[1], u64::from(by.to_bits())]);
            }
            KEEP_SEATBELT => {
                // The knock-off state: 1 never, 0 the game's own.
                call(f.set_ped_can_be_knocked_off_vehicle, &[p[0], p[1], flag]);
            }
            KEEP_NEVER_WANTED => {
                never_wanted(f, p, on);
            }
            _ => {}
        }
    }
}

/// One of the last vehicle's switches, on or off.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn vehicle_switch(f: &Found, v: [u64; 2], bit: u32, on: bool) {
    let flag = u64::from(on);
    // SAFETY: as this function's contract, each call with its native's
    // arguments.
    unsafe {
        match bit {
            KEEP_VEHICLE_INVINCIBLE => {
                call(f.set_entity_invincible, &[v[0], v[1], flag]);
            }
            KEEP_BULLETPROOF_TYRES => {
                // The native's "can burst": the opposite.
                call(f.set_vehicle_tyres_can_burst, &[v[0], v[1], u64::from(!on)]);
            }
            _ => {}
        }
    }
}

/// The most wanted level 0 (the game's own put back after), the police
/// ignoring the player and wanted levels suppressed, or all of that as the
/// game has it. Gives the most wanted level left (for the log).
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn never_wanted(f: &Found, p: [u64; 2], on: bool) -> i32 {
    let max = if on {
        // SAFETY: as this function's contract; it takes no arguments.
        let was = unsafe { call(f.get_max_wanted_level, &[]) }[0] as i32;
        if MAX_WANTED.load(Ordering::Relaxed) < 0 {
            MAX_WANTED.store(was.clamp(1, 6), Ordering::Relaxed);
        }
        0
    } else {
        match MAX_WANTED.swap(-1, Ordering::Relaxed) {
            -1 => 5,
            was => was,
        }
    };
    // SAFETY: as this function's contract, each call with its native's
    // arguments (all three are held by the game, nothing per frame).
    unsafe {
        call(f.set_max_wanted_level, &[max as u64]);
        call(f.set_police_ignore_player, &[p[0], p[1], u64::from(on)]);
        call(f.set_wanted_suppressed, &[u64::from(on)]);
        if on {
            call(f.set_player_wanted_level, &[p[0], p[1], 0]);
            call(f.clear_player_wanted_level, &p);
        }
    }
    max
}

/// The names of the switches in `bits`, for the log.
fn switch_names(bits: u32) -> String {
    const NAMES: [(u32, &str); 8] = [
        (KEEP_INVINCIBLE, "invincible"),
        (KEEP_NO_RAGDOLL, "never fall over"),
        (KEEP_INFINITE_AMMO, "infinite ammo"),
        (KEEP_INFINITE_STAMINA, "infinite stamina"),
        (KEEP_SEATBELT, "seatbelt"),
        (KEEP_NEVER_WANTED, "never wanted"),
        (KEEP_VEHICLE_INVINCIBLE, "invincible vehicle"),
        (KEEP_BULLETPROOF_TYRES, "bulletproof tyres"),
    ];
    NAMES
        .iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|&(_, name)| name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Does `ask`.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn run(f: &Found, ask: Ask, clock: bool) -> Result<String, &'static str> {
    const TRUE: u64 = 1;
    if ask.needs_clock() && !clock {
        // The clock natives read it at null and crash (PAUSE_CLOCK,
        // title+0x29974E8 `mov al, [rcx+0x123]`).
        return Err("the world's clock is not there");
    }
    // SAFETY: as this function's contract; both take no arguments.
    let ped = || entity(unsafe { call(f.player_ped_id, &[]) }).ok_or("no player");
    let vehicle = || entity(unsafe { call(f.get_players_last_vehicle, &[]) }).ok_or("no vehicle of the player's");
    // SAFETY: as this function's contract, each call with its native's
    // arguments.
    unsafe {
        Ok(match ask {
            Ask::Weather(Some(hash)) => {
                // hash, at once, persist, transition, seconds, two flags off
                // (as the title's scripts pass them for a timed change).
                call(f.set_weather_type, &[u64::from(hash), 0, 1, 1, u64::from(TRANSITION_SECONDS.to_bits()), 0, 0]);
                format!("weather {hash:#010x} ({TRANSITION_SECONDS} s)")
            }
            Ask::Weather(None) => {
                call(f.clear_override_weather, &[]);
                call(f.clear_weather_type_persist, &[]);
                call(f.set_weather_type_frozen, &[0]);
                "the game's own weather back".to_owned()
            }
            Ask::WeatherFrozen(on) => {
                call(f.set_weather_type_frozen, &[u64::from(on)]);
                format!("weather frozen: {on}")
            }
            Ask::ClockAt(h, m) => {
                call(f.set_clock_time, &[h as u64, m as u64, 0, TRUE]);
                format!("clock {h:02}:{m:02}")
            }
            Ask::ClockShift(by) => {
                if f.get_clock_hours == 0 || f.get_clock_minutes == 0 {
                    return Err("the clock's natives are missing");
                }
                let h = call(f.get_clock_hours, &[])[0] as i32;
                let m = call(f.get_clock_minutes, &[])[0] as i32;
                let to = (h + by).rem_euclid(24);
                call(f.set_clock_time, &[to as u64, m as u64, 0, TRUE]);
                format!("clock {h:02}:{m:02} -> {to:02}:{m:02}")
            }
            Ask::ClockPaused(on) => {
                call(f.pause_clock, &[u64::from(on)]);
                format!("clock stopped: {on}")
            }
            Ask::Spawn(key) => {
                if f.vehicle_spawn == 0 {
                    return Err("the vehicle spawn is missing");
                }
                ped()?;
                let spawn: extern "system" fn(u64) = std::mem::transmute(f.vehicle_spawn);
                spawn(key);
                CLEAN_IN.store(CLEAN_AFTER, Ordering::Relaxed);
                CLEAN_LEFT.store(CLEAN_TRIES, Ordering::Relaxed);
                PENDING.store(true, Ordering::Release);
                format!("vehicle {key:#018x} asked of the game's spawn")
            }
            Ask::Repair => {
                let v = vehicle()?;
                call(f.set_vehicle_fixed, &v);
                call(f.set_vehicle_dirt_level, &[v[0], v[1], 0]);
                "vehicle repaired".to_owned()
            }
            Ask::Clean => {
                let v = vehicle()?;
                call(f.set_vehicle_dirt_level, &[v[0], v[1], 0]);
                "vehicle cleaned".to_owned()
            }
            Ask::Upright => {
                let v = vehicle()?;
                call(f.place_entity_on_ground_properly, &[v[0], v[1], TRUE]);
                "vehicle set upright".to_owned()
            }
            Ask::Heal => {
                if f.health_cheat == 0 {
                    return Err("the health cheat is missing");
                }
                ped()?;
                let cheat: extern "system" fn() = std::mem::transmute(f.health_cheat);
                cheat();
                "health and armour".to_owned()
            }
            Ask::Fuel => {
                let v = vehicle()?;
                call(f.set_petrol_level_fraction, &[v[0], v[1], u64::from(1.0f32.to_bits())]);
                "vehicle's tank filled".to_owned()
            }
            Ask::Nitro => {
                let v = vehicle()?;
                call(f.set_nitrous_level, &[v[0], v[1], u64::from(1.0f32.to_bits())]);
                "vehicle's nitro filled".to_owned()
            }
            Ask::Boost => {
                let v = vehicle()?;
                call(f.set_vehicle_forward_speed, &[v[0], v[1], u64::from(BOOST_SPEED.to_bits()), 0]);
                format!("vehicle pushed to {BOOST_SPEED} m/s")
            }
            Ask::VehicleInvincible(on) => {
                let v = vehicle()?;
                vehicle_switch(f, v, KEEP_VEHICLE_INVINCIBLE, on);
                format!("vehicle invincible: {on}")
            }
            Ask::BulletproofTyres(on) => {
                let v = vehicle()?;
                vehicle_switch(f, v, KEEP_BULLETPROOF_TYRES, on);
                format!("bulletproof tyres: {on}")
            }
            Ask::Seatbelt(on) => {
                let p = ped()?;
                ped_switch(f, p, KEEP_SEATBELT, on);
                format!("seatbelt: {on}")
            }
            Ask::RefillAmmo => {
                let p = ped()?;
                let done = call(f.refill_ammo_in_current_ped_weapon, &p)[0] & 0xFF != 0;
                format!("current weapon's ammunition refilled: {done}")
            }
            Ask::InfiniteStamina(on) => {
                let p = ped()?;
                ped_switch(f, p, KEEP_INFINITE_STAMINA, on);
                format!("infinite stamina: {on}")
            }
            Ask::Wanted(level) => {
                let p = ped()?;
                call(f.set_player_wanted_level, &[p[0], p[1], level as u64]);
                if level == 0 {
                    // Cleared, the wanted state too (else the HUD may keep
                    // its stars, as CptnTrainer saw).
                    call(f.clear_player_wanted_level, &p);
                }
                format!("wanted level {level}")
            }
            Ask::NeverWanted(on) => {
                let p = ped()?;
                let max = never_wanted(f, p, on);
                format!("never wanted: {on} (most wanted level {max})")
            }
            Ask::TimeScale(scale) => {
                call(f.set_time_scale, &[u64::from(scale.to_bits())]);
                format!("game speed {scale}")
            }
            Ask::Invincible(on) => {
                let p = ped()?;
                ped_switch(f, p, KEEP_INVINCIBLE, on);
                format!("invincible: {on}")
            }
            Ask::NoRagdoll(on) => {
                let p = ped()?;
                ped_switch(f, p, KEEP_NO_RAGDOLL, on);
                format!("never falls over: {on}")
            }
            Ask::InfiniteAmmo(on) => {
                let p = ped()?;
                ped_switch(f, p, KEEP_INFINITE_AMMO, on);
                format!("infinite ammo: {on}")
            }
        })
    }
}

/// The vehicle a spawn made, the closest to the player: as the player's
/// own, not a cheat's: doors unlocked (for the player too), not stolen,
/// and no wanted level for taking it.
///
/// # Safety
/// As [`call`], with the handlers of `f`.
unsafe fn clean_spawned(f: &Found) -> Result<String, &'static str> {
    if f.get_entity_coords == 0 || f.get_closest_vehicle == 0 {
        return Err("the natives that find it are missing");
    }
    // SAFETY: as this function's contract, each call with its native's
    // arguments.
    unsafe {
        let p = entity(call(f.player_ped_id, &[])).ok_or("no player")?;
        let here = call(f.get_entity_coords, &[p[0], p[1], 1]);
        let near = call(f.get_closest_vehicle, &[here[0], here[1], u64::from(CLEAN_RADIUS.to_bits()), 0, 0]);
        let v = entity(near).ok_or("no vehicle near the player")?;
        call(f.set_vehicle_doors_locked, &[v[0], v[1], 1]);
        call(f.set_vehicle_doors_locked_for_ped, &[v[0], v[1], p[0], p[1], 0]);
        call(f.set_vehicle_is_stolen, &[v[0], v[1], 0]);
        call(f.set_vehicle_influences_wanted_level, &[v[0], v[1], 0]);
    }
    Ok("spawned vehicle unlocked, not stolen, no wanted level".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_hash_as_the_title_does() {
        assert_eq!(joaat("extrasunny"), 0x97AA_0A79);
        assert_eq!(joaat("clear"), 0x36A8_3D84);
        assert_eq!(joaat("RAIN"), joaat("rain"));
    }

    /// Keys the title's spawn takes, from VISE's list of verified ones.
    #[test]
    fn model_keys_are_the_titles() {
        assert_eq!(model_key("banshee"), 0x4892_BE1F_9E76_DE37);
        assert_eq!(model_key("cheetah2"), 0xA7F6_AF9F_0637_077C);
        assert_eq!(model_key("sandking_4dr"), 0x5414_B212_485D_F7C9);
        assert_eq!(model_key("trailergooseneck"), 0x524E_E43F_2896_3650);
        assert_eq!(model_key("Rhino"), 0x833F_7939_ECB6_A4E3);
    }

    /// One test at a time: the queue and the kept switches are processes
    /// wide.
    static ONE: Mutex<()> = Mutex::new(());

    #[test]
    fn a_menu_choice_is_queued_as_its_ask() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).clear();
        from_menu(World::Clock, Some(4.0));
        from_menu(World::Clock, None);
        from_menu(World::NoRagdoll, Some(1.0));
        from_menu(World::Weather, None);
        let asks: Vec<Ask> = QUEUE.lock().unwrap().drain(..).collect();
        assert_eq!(asks, [Ask::ClockShift(1), Ask::NoRagdoll(true), Ask::Weather(None)]);
        KEPT.store(0, Ordering::Relaxed);
        PENDING.store(false, Ordering::Relaxed);
    }

    /// A switch that holds is a bit of [`KEPT`] while on, and nothing else:
    /// its ask still runs at once.
    #[test]
    fn a_switch_that_holds_is_recorded() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        KEPT.store(0, Ordering::Relaxed);
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).clear();
        from_menu(World::Invincible, Some(1.0));
        from_menu(World::NeverWanted, Some(1.0));
        from_menu(World::WeatherFrozen, Some(1.0));
        from_menu(World::BulletproofTyres, Some(1.0));
        assert_eq!(KEPT.load(Ordering::Relaxed), KEEP_INVINCIBLE | KEEP_NEVER_WANTED | KEEP_BULLETPROOF_TYRES);
        assert!(PENDING.load(Ordering::Relaxed));
        from_menu(World::Invincible, None);
        from_menu(World::BulletproofTyres, Some(0.0));
        assert_eq!(KEPT.load(Ordering::Relaxed), KEEP_NEVER_WANTED);
        // The game's own weather, clock and speed and every action are no
        // bit: a state the game holds itself, or a thing taken once.
        for what in [
            World::Weather,
            World::WeatherFrozen,
            World::Clock,
            World::ClockPaused,
            World::TimeScale,
            World::Spawn,
            World::Vehicle,
            World::Player,
            World::Wanted,
        ] {
            assert_eq!(keep_bit(what), None, "{what:?}");
        }
        for what in [
            World::Invincible,
            World::NoRagdoll,
            World::InfiniteAmmo,
            World::InfiniteStamina,
            World::Seatbelt,
            World::NeverWanted,
            World::VehicleInvincible,
            World::BulletproofTyres,
        ] {
            assert!(keep_bit(what).is_some_and(|bit| bit.count_ones() == 1), "{what:?}");
        }
        let _: Vec<Ask> = QUEUE.lock().unwrap().drain(..).collect();
        KEPT.store(0, Ordering::Relaxed);
        PENDING.store(false, Ordering::Relaxed);
    }

    /// The bits each entity's switches are put back by cover just their own
    /// group, and the names of the log cover them all.
    #[test]
    fn the_switch_bits_cover_their_groups() {
        let or = |bits: &[u32]| bits.iter().fold(0, |all, bit| all | bit);
        assert_eq!(or(&PED_SWITCHES), PED_KEEPS);
        assert_eq!(or(&VEHICLE_SWITCHES), VEHICLE_KEEPS);
        assert_eq!(PED_KEEPS & VEHICLE_KEEPS, 0);
        assert_eq!(switch_names(PED_KEEPS | VEHICLE_KEEPS), "invincible, never fall over, infinite ammo, infinite stamina, seatbelt, never wanted, invincible vehicle, bulletproof tyres");
    }

    /// Only the asks of the clock wait for it: the first in-game tick comes
    /// before its object is made, and PAUSE_CLOCK called then read it at null
    /// (`[0+0x123]`, 0xC0000005). The weather and the entities are asked then
    /// all the same.
    #[test]
    fn only_the_clock_waits_for_the_world() {
        use std::sync::atomic::AtomicUsize;

        static ASKED: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn counting(_: *mut Context) {
            ASKED.fetch_add(1, Ordering::Relaxed);
        }

        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).clear();
        KEPT.store(0, Ordering::Relaxed);
        CLOCK_WAITED.store(0, Ordering::Relaxed);
        ASKED.store(0, Ordering::Relaxed);
        from_menu(World::ClockPaused, Some(1.0));
        from_menu(World::WeatherFrozen, Some(1.0));
        let counting: extern "system" fn(*mut Context) = counting;
        let found = Found { pause_clock: counting as usize, set_weather_type_frozen: counting as usize, ..Default::default() };
        tick_when(&found, false);
        assert_eq!(ASKED.load(Ordering::Relaxed), 1, "only the weather is asked before the clock is made");
        assert_eq!(QUEUE.lock().unwrap_or_else(|e| e.into_inner()).len(), 1, "the clock's ask waits");
        assert!(PENDING.load(Ordering::Relaxed), "and is looked at again");
        tick_when(&found, true);
        assert_eq!(ASKED.load(Ordering::Relaxed), 2, "the clock's ask runs once it is there");
        assert!(QUEUE.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        assert!(!PENDING.load(Ordering::Relaxed), "nothing is left to look at");
        KEPT.store(0, Ordering::Relaxed);
        CLOCK_WAITED.store(0, Ordering::Relaxed);
        PENDING.store(false, Ordering::Relaxed);
    }
}
