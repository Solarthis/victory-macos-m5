//! Host views made once and copied after (`VICTORY_VIEW_CACHE`).
//!
//! The title writes the same view again and again: boot dc-3 made 20-28
//! thousand host views a world frame (36-45 thousand in heavy periods) out
//! of 57-70 thousand mirror calls, at 540-1,040 ms a frame summed over the
//! recording threads. A host view is fixed by what it is made from: the host
//! resource and the final description (after the host's own fixes of format,
//! first element and so on). So the first make of such a view also goes into
//! a CPU-only heap of the cache's, and a later make of the same view, in any
//! slot of any heap, is a `CopyDescriptorsSimple` from there instead of a
//! D3DMetal `Create*View`.
//!
//! A cached view names its resource by address. The resource's owner (the
//! buffer's host copy, its widened copy, the texture's host texture) is held
//! weakly beside it: while the owner lives the resource does, so no other
//! resource can have that address and a hit names the same live resource
//! the caller holds; once it is gone the entry is stale and is made again.
//! The cache keeps nothing alive.
//!
//! Only the staged mirror path takes it ([`super::host`], `staged_make`):
//! its views are made in a CPU-only slot, which can be the source of a copy
//! into the cache. (A shader-visible heap may not be read by a copy.)

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether mirrors take made views from the cache (`VICTORY_VIEW_CACHE`:
/// `1`, or `abK` with the draw cost profile's A/B schedule; off by
/// default). On, mirrors are staged (`VICTORY_MIRROR_STAGED`) as well.
pub(crate) fn on() -> bool {
    static ON: OnceLock<crate::drawcost::Experiment> = OnceLock::new();
    ON.get_or_init(|| crate::drawcost::Experiment::parse(std::env::var("VICTORY_VIEW_CACHE").ok().as_deref(), false))
        .on()
}

/// Slots of the view cache (`VICTORY_VIEW_CACHE_SLOTS`, 65,536 by default,
/// at least one a shard): two to three world frames of views made, ~12 MB
/// of keys. Samplers have [`SAMPLER_SLOTS`].
fn view_slots() -> u32 {
    static SLOTS: OnceLock<u32> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        std::env::var("VICTORY_VIEW_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(65_536)
            .clamp(SHARDS as u32, 1 << 20)
    })
}

/// As large as a shader-visible sampler heap may be, so any host takes it.
const SAMPLER_SLOTS: u32 = 2048;

/// Shards of each cache, each with its own lock and its own run of slots.
const SHARDS: usize = 64;

/// What a cached view's resource belongs to, held weakly (see the module).
pub(crate) enum Owner {
    Shadow(Weak<crate::shadow::Shadow>),
    Widened(Weak<crate::shadow::Widened>),
    Texture(Weak<crate::resource::HostTexture>),
    /// Samplers view no resource.
    Nothing,
    /// Anything else (tests).
    #[cfg(test)]
    Test(Weak<()>),
}

impl Owner {
    pub(crate) fn shadow(shadow: &std::sync::Arc<crate::shadow::Shadow>) -> Self {
        Self::Shadow(std::sync::Arc::downgrade(shadow))
    }

    pub(crate) fn widened(widened: &std::sync::Arc<crate::shadow::Widened>) -> Self {
        Self::Widened(std::sync::Arc::downgrade(widened))
    }

    pub(crate) fn texture(texture: &std::sync::Arc<crate::resource::HostTexture>) -> Self {
        Self::Texture(std::sync::Arc::downgrade(texture))
    }

    /// Whether the owner (and so the resource) still lives. The caller holds
    /// the resource of its key alive, so a live owner of the same address
    /// owns that very resource.
    fn alive(&self) -> bool {
        match self {
            Self::Shadow(w) => w.strong_count() > 0,
            Self::Widened(w) => w.strong_count() > 0,
            Self::Texture(w) => w.strong_count() > 0,
            Self::Nothing => true,
            #[cfg(test)]
            Self::Test(w) => w.strong_count() > 0,
        }
    }
}

/// What a host view is made from: its kind (shader, unordered, sampler),
/// its resource's address, and its description's fields that the host
/// reads (those of the member its dimension names), zero elsewhere.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Key {
    kind: u8,
    resource: usize,
    words: [u32; 13],
}

const SHADER: u8 = 0;
const UNORDERED: u8 = 1;
const SAMPLER: u8 = 2;

/// No description: the resource's default view.
const DEFAULT_VIEW: u32 = u32::MAX;

/// The key of a shader resource view of `resource`, or None for a dimension
/// it does not know (made, never cached).
pub(crate) fn shader_key(resource: &ID3D12Resource, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<Key> {
    let mut w = [0u32; 13];
    match desc {
        None => w[0] = DEFAULT_VIEW,
        Some(d) => {
            w[0] = d.Format.0 as u32;
            w[1] = d.ViewDimension.0 as u32;
            w[2] = d.Shader4ComponentMapping;
            let rest = &mut w[3..];
            // SAFETY: each arm reads the union member its dimension names,
            // the one the description was made with.
            unsafe {
                match d.ViewDimension {
                    D3D12_SRV_DIMENSION_BUFFER => {
                        let b = d.Anonymous.Buffer;
                        rest[..5].copy_from_slice(&[
                            b.FirstElement as u32,
                            (b.FirstElement >> 32) as u32,
                            b.NumElements,
                            b.StructureByteStride,
                            b.Flags.0 as u32,
                        ]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURE1D => {
                        let t = d.Anonymous.Texture1D;
                        rest[..3].copy_from_slice(&[t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp.to_bits()]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                        let t = d.Anonymous.Texture1DArray;
                        rest[..5].copy_from_slice(&[
                            t.MostDetailedMip,
                            t.MipLevels,
                            t.FirstArraySlice,
                            t.ArraySize,
                            t.ResourceMinLODClamp.to_bits(),
                        ]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURE2D => {
                        let t = d.Anonymous.Texture2D;
                        rest[..4].copy_from_slice(&[
                            t.MostDetailedMip,
                            t.MipLevels,
                            t.PlaneSlice,
                            t.ResourceMinLODClamp.to_bits(),
                        ]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                        let t = d.Anonymous.Texture2DArray;
                        rest[..6].copy_from_slice(&[
                            t.MostDetailedMip,
                            t.MipLevels,
                            t.FirstArraySlice,
                            t.ArraySize,
                            t.PlaneSlice,
                            t.ResourceMinLODClamp.to_bits(),
                        ]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURE2DMS => {}
                    D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                        let t = d.Anonymous.Texture2DMSArray;
                        rest[..2].copy_from_slice(&[t.FirstArraySlice, t.ArraySize]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURE3D => {
                        let t = d.Anonymous.Texture3D;
                        rest[..3].copy_from_slice(&[t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp.to_bits()]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURECUBE => {
                        let t = d.Anonymous.TextureCube;
                        rest[..3].copy_from_slice(&[t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp.to_bits()]);
                    }
                    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                        let t = d.Anonymous.TextureCubeArray;
                        rest[..5].copy_from_slice(&[
                            t.MostDetailedMip,
                            t.MipLevels,
                            t.First2DArrayFace,
                            t.NumCubes,
                            t.ResourceMinLODClamp.to_bits(),
                        ]);
                    }
                    _ => return None,
                }
            }
        }
    }
    Some(Key { kind: SHADER, resource: windows::core::Interface::as_raw(resource) as usize, words: w })
}

/// The key of an unordered access view of `resource` (no counter), as
/// [`shader_key`].
pub(crate) fn unordered_key(resource: &ID3D12Resource, desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> Option<Key> {
    let mut w = [0u32; 13];
    match desc {
        None => w[0] = DEFAULT_VIEW,
        Some(d) => {
            w[0] = d.Format.0 as u32;
            w[1] = d.ViewDimension.0 as u32;
            let rest = &mut w[2..];
            // SAFETY: as in `shader_key`.
            unsafe {
                match d.ViewDimension {
                    D3D12_UAV_DIMENSION_BUFFER => {
                        let b = d.Anonymous.Buffer;
                        rest[..7].copy_from_slice(&[
                            b.FirstElement as u32,
                            (b.FirstElement >> 32) as u32,
                            b.NumElements,
                            b.StructureByteStride,
                            b.CounterOffsetInBytes as u32,
                            (b.CounterOffsetInBytes >> 32) as u32,
                            b.Flags.0 as u32,
                        ]);
                    }
                    D3D12_UAV_DIMENSION_TEXTURE1D => rest[0] = d.Anonymous.Texture1D.MipSlice,
                    D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                        let t = d.Anonymous.Texture1DArray;
                        rest[..3].copy_from_slice(&[t.MipSlice, t.FirstArraySlice, t.ArraySize]);
                    }
                    D3D12_UAV_DIMENSION_TEXTURE2D => {
                        let t = d.Anonymous.Texture2D;
                        rest[..2].copy_from_slice(&[t.MipSlice, t.PlaneSlice]);
                    }
                    D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                        let t = d.Anonymous.Texture2DArray;
                        rest[..4].copy_from_slice(&[t.MipSlice, t.FirstArraySlice, t.ArraySize, t.PlaneSlice]);
                    }
                    D3D12_UAV_DIMENSION_TEXTURE2DMS => {}
                    D3D12_UAV_DIMENSION_TEXTURE2DMSARRAY => {
                        let t = d.Anonymous.Texture2DMSArray;
                        rest[..2].copy_from_slice(&[t.FirstArraySlice, t.ArraySize]);
                    }
                    D3D12_UAV_DIMENSION_TEXTURE3D => {
                        let t = d.Anonymous.Texture3D;
                        rest[..3].copy_from_slice(&[t.MipSlice, t.FirstWSlice, t.WSize]);
                    }
                    _ => return None,
                }
            }
        }
    }
    Some(Key { kind: UNORDERED, resource: windows::core::Interface::as_raw(resource) as usize, words: w })
}

/// The key of a sampler: its whole description.
pub(crate) fn sampler_key(desc: &D3D12_SAMPLER_DESC) -> Key {
    const _: () = assert!(size_of::<D3D12_SAMPLER_DESC>() == 52);
    // SAFETY: 13 four-byte fields without padding.
    let words = unsafe { std::ptr::from_ref(desc).cast::<[u32; 13]>().read_unaligned() };
    Key { kind: SAMPLER, resource: 0, words }
}

struct Cache {
    /// Kept for its slots.
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: usize,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    per_shard: u32,
    shards: Box<[Mutex<Shard>]>,
}

/// One shard's views: by key, its slot (from the shard's run) and owner;
/// by slot, the key there, replaced first in, first out.
#[derive(Default)]
struct Shard {
    views: HashMap<Key, (u32, Owner)>,
    keys: Vec<Option<Key>>,
    next: u32,
}

impl Cache {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, slots: u32) -> Option<Self> {
        let per_shard = (slots / SHARDS as u32).max(1);
        // SAFETY: plain creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: per_shard * SHARDS as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        }
        .inspect_err(|error| tracing::warn!(%error, slots, "VICTORY_VIEW_CACHE: no heap for the cache; views are made"))
        .ok()?;
        // SAFETY: a live heap and a plain query.
        let (cpu, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart().ptr, device.GetDescriptorHandleIncrementSize(kind) as usize)
        };
        let shards = (0..SHARDS)
            .map(|_| {
                Mutex::new(Shard { views: HashMap::new(), keys: vec![None; per_shard as usize], next: 0 })
            })
            .collect();
        Some(Self { _heap: heap, cpu, step, kind, per_shard, shards })
    }

    fn at(&self, shard: usize, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + (shard * self.per_shard as usize + slot as usize) * self.step }
    }
}

/// The two caches (views, samplers), made on first use.
fn cache(sampler: bool) -> Option<&'static Cache> {
    static CACHES: OnceLock<[Option<Cache>; 2]> = OnceLock::new();
    CACHES
        .get_or_init(|| {
            let Some(host) = crate::host::host() else {
                return [None, None];
            };
            let views = Cache::new(&host.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, view_slots());
            let samplers = Cache::new(&host.device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMPLER_SLOTS);
            if views.is_some() {
                tracing::info!(slots = view_slots(), "host views made once and copied after (VICTORY_VIEW_CACHE)");
            }
            [views, samplers]
        })
        .get(usize::from(sampler))?
        .as_ref()
}

/// Hits, misses (made, then cached), stale entries made again, entries
/// replaced, views not cacheable; since the last [`line`].
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const HITS: usize = 0;
const MISSES: usize = 1;
const STALE: usize = 2;
const REPLACED: usize = 3;
const UNCACHED: usize = 4;

/// A view of `key` at `at`, a CPU-only slot: copied from the cache if it
/// holds one of a live owner, else made by `make` (at `at`) and copied in.
/// `owner` names what owns the key's resource.
pub(crate) fn view(
    device: &ID3D12Device,
    key: Option<Key>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    owner: impl FnOnce() -> Owner,
    make: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    use crate::drawcost::{K, add};
    let Some(key) = key else {
        COUNTS[UNCACHED].fetch_add(1, Relaxed);
        add(K::CacheUncached, 1);
        make(at);
        return;
    };
    let Some(cache) = cache(key.kind == SAMPLER) else {
        make(at);
        return;
    };
    let shard = shard_of(&key);
    {
        let mut s = cache.shards[shard].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(slot, ref held)) = s.views.get(&key) {
            if held.alive() {
                // The slot is ours under the lock: no other view replaces it
                // while it is copied.
                // SAFETY: a slot of the cache's heap and the caller's slot,
                // both CPU-only.
                unsafe { device.CopyDescriptorsSimple(1, at, cache.at(shard, slot), cache.kind) };
                drop(s);
                COUNTS[HITS].fetch_add(1, Relaxed);
                add(K::CacheHits, 1);
                return;
            }
            s.views.remove(&key);
            s.keys[slot as usize] = None;
            COUNTS[STALE].fetch_add(1, Relaxed);
            add(K::CacheStale, 1);
        }
    }
    // Made outside the lock: D3DMetal's making is what the cache saves.
    make(at);
    COUNTS[MISSES].fetch_add(1, Relaxed);
    add(K::CacheMisses, 1);
    let mut s = cache.shards[shard].lock().unwrap_or_else(|e| e.into_inner());
    if s.views.contains_key(&key) {
        // Another thread made and cached the same view meanwhile.
        return;
    }
    let slot = s.next;
    s.next = (slot + 1) % cache.per_shard;
    if let Some(old) = s.keys[slot as usize].take() {
        s.views.remove(&old);
        COUNTS[REPLACED].fetch_add(1, Relaxed);
    }
    // SAFETY: the caller's slot, just made, and a slot of the cache's heap.
    unsafe { device.CopyDescriptorsSimple(1, cache.at(shard, slot), at, cache.kind) };
    s.keys[slot as usize] = Some(key);
    s.views.insert(key, (slot, owner()));
}

/// The shard of `key`: a multiply-shift hash of its words.
fn shard_of(key: &Key) -> usize {
    let mut h = (key.resource as u64) ^ u64::from(key.kind) << 56;
    for &w in &key.words {
        h = (h ^ u64::from(w)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    (h >> 58) as usize % SHARDS
}

/// Logs what the cache did since the last call, per frame, when it did
/// anything.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    let [hits, misses, stale, replaced, uncached] = [HITS, MISSES, STALE, REPLACED, UNCACHED].map(|i| COUNTS[i].swap(0, Relaxed));
    if hits + misses + uncached == 0 || frames <= 0.0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    tracing::info!(
        "view cache: {:.0} copied, {:.0} made ({:.0} again after their owner went, {:.0} replaced), {:.0} not cacheable, \
         per frame; {:.1} % copied (VICTORY_VIEW_CACHE)",
        per(hits),
        per(misses),
        per(stale),
        per(replaced),
        per(uncached),
        100.0 * hits as f64 / (hits + misses + uncached).max(1) as f64,
    );
}

/// The cache's slot holding the view of `key`, if one does (tests).
#[cfg(test)]
pub(crate) fn cached_at(key: &Key) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    let cache = cache(key.kind == SAMPLER)?;
    let shard = shard_of(key);
    let s = cache.shards[shard].lock().unwrap_or_else(|e| e.into_inner());
    s.views.get(key).map(|&(slot, _)| cache.at(shard, slot))
}

/// [`COUNTS`] as hits, misses, stale, replaced, uncached, taken (tests).
#[cfg(test)]
pub(crate) fn take_counts() -> [u64; 5] {
    [HITS, MISSES, STALE, REPLACED, UNCACHED].map(|i| COUNTS[i].swap(0, Relaxed))
}
