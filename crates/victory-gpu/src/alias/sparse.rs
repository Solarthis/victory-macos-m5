//! A stable GPU virtual address for an XMem placeholder. Map the same
//! physical tiles into the CPU view and this reserved D3D12 buffer.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{PhysicalHeap, enabled, supported};
use crate::{host, shadow, watch::PAGE};

pub fn physical_buffers_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if !crate::switch::on("VICTORY_ALIAS_PHYSICAL_BUFFERS")
            || !enabled()
            || supported().is_none()
        {
            return false;
        }
        host::host().is_some_and(|host| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            // SAFETY: options is the output structure of the given feature.
            let has_options = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            has_options.is_ok() && options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0
        })
    })
}

#[derive(Clone)]
struct Tiles {
    heap: Arc<PhysicalHeap>,
    offset: u32,
}

struct Change {
    first: u32,
    count: u32,
    tiles: Option<Tiles>,
}

struct Window {
    buffer: ID3D12Resource,
    len: usize,
    pending: Vec<Change>,
    // UpdateTileMappings does not own heap references. Old tiles must
    // survive until the fence following the queued remap passes as well.
    bound: Vec<Option<Arc<PhysicalHeap>>>,
}

static WINDOWS: Mutex<BTreeMap<usize, Window>> = Mutex::new(BTreeMap::new());

fn windows() -> std::sync::MutexGuard<'static, BTreeMap<usize, Window>> {
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Gives an XMem placeholder a GPU address before its first view is mapped.
pub fn reserve_physical_buffer(base: usize, len: usize) {
    if base == 0
        || len == 0
        || base.checked_add(len).is_none()
        || !base.is_multiple_of(PAGE)
        || !len.is_multiple_of(PAGE)
        || !physical_buffers_enabled()
    {
        return;
    }
    let Some(host) = host::host() else { return };
    let Some(tiles) = u32::try_from(len / PAGE).ok() else {
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made = None;
    // SAFETY: valid buffer description and an output slot on this stack.
    let result = unsafe {
        host.device
            .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
    };
    if let Err(error) = result {
        tracing::warn!(base, len, %error, "physical buffer reservation unavailable");
        return;
    }
    let Some(buffer): Option<ID3D12Resource> = made else {
        return;
    };
    host::name(&buffer, || {
        format!("XMem physical buffer {base:#x}+{len:#x}")
    });
    // SAFETY: buffer is live.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut windows = windows();
    if windows.contains_key(&base) {
        return;
    }
    windows.insert(
        base,
        Window {
            buffer: buffer.clone(),
            len,
            pending: vec![Change {
                first: 0,
                count: tiles,
                tiles: None,
            }],
            bound: vec![None; tiles as usize],
        },
    );
    shadow::register_aliased(shadow::Shadow::new_sparse(
        buffer,
        gpu,
        base as u64,
        len as u64,
    ));
    tracing::info!(
        base = format_args!("{base:#x}"),
        len,
        "reserved GPU buffer for XMem placeholder"
    );
}

/// Publishes a mapped XMem view after its CPU mapping has succeeded. An
/// absent backing means the address is a placeholder again.
pub fn update_physical_buffer(
    base: usize,
    len: usize,
    backing: Option<(&Arc<PhysicalHeap>, usize)>,
) {
    if !physical_buffers_enabled() {
        return;
    }
    let mut windows = windows();
    let Some((&start, window)) = windows.range_mut(..=base).next_back() else {
        return;
    };
    if len == 0 || base - start >= window.len || len > window.len - (base - start) {
        return;
    }
    debug_assert!([base, len].iter().all(|n| n.is_multiple_of(PAGE)));
    let tiles = backing.map(|(heap, offset)| Tiles {
        heap: heap.clone(),
        offset: (offset / PAGE) as u32,
    });
    window.pending.push(Change {
        first: ((base - start) / PAGE) as u32,
        count: (len / PAGE) as u32,
        tiles,
    });
}

/// Queue mappings under Host's submission lock, after deferred CPU writes
/// and before the list using them. The previous submission has completed.
/// The returned heap references stay alive through the new submission fence.
pub(crate) fn submit(queue: &ID3D12CommandQueue) -> Vec<Arc<PhysicalHeap>> {
    let mut retired = Vec::new();
    for window in windows().values_mut() {
        for change in window.pending.drain(..) {
            apply(queue, &window.buffer, &change);
            let heap = change.tiles.map(|tiles| tiles.heap);
            let end = (change.first + change.count) as usize;
            for current in &mut window.bound[change.first as usize..end] {
                retired.extend(std::mem::replace(current, heap.clone()));
            }
        }
    }
    retired
}

fn apply(queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, change: &Change) {
    let start = D3D12_TILED_RESOURCE_COORDINATE {
        X: change.first,
        ..Default::default()
    };
    let region = D3D12_TILE_REGION_SIZE {
        NumTiles: change.count,
        ..Default::default()
    };
    let (heap, flag, offset) = match &change.tiles {
        Some(tiles) => (
            Some(&tiles.heap._heap),
            D3D12_TILE_RANGE_FLAG_NONE,
            tiles.offset,
        ),
        None => (None, D3D12_TILE_RANGE_FLAG_NULL, 0),
    };
    // SAFETY: one linear range within the reserved buffer. For non-null
    // mappings XMem checked the extent against the backing section.
    unsafe {
        queue.UpdateTileMappings(
            buffer,
            1,
            Some(&start),
            Some(&region),
            heap,
            1,
            Some(&flag),
            Some(&offset),
            Some(&change.count),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

#[cfg(test)]
pub(crate) fn remove_test_window(base: usize) {
    let removed = windows().remove(&base);
    assert!(removed.is_some());
    shadow::unregister_aliased(base as u64);
}
