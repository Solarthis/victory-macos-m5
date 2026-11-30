#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u1), UAV(u0), SRV(t1)"
// `widest`: the most groups in x a dispatch runs (`indirect::widest`).
// `rest`: whether a record that does not fit takes the rest of the budget
// (`indirect::rest`).
cbuffer Record : register(b0) { uint kind; uint stride; uint records; uint counted; uint widest; uint rest; };
// The title's records, read only; the clamped ones go to the list's own.
ByteAddressBuffer args : register(t0);
RWByteAddressBuffer dest : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty. Then the records that ran empty for want of it and
// the largest cost of one, for the host to read once the list has run.
RWByteAddressBuffer budget : register(u1);
// `counted` bit 0: the title's record count, read here. Bit 1: a window
// (`indirect::windowed`): word 0 here is the number of records the CPU
// put in it while the list was recorded, and record i lies at the byte
// offset word 1 + i gives in `args`, its clamped form going to slot i of
// `dest` (`stride` bytes each).
ByteAddressBuffer countWord : register(t1);
static const uint BUDGET = 1u << 27;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Clamps the record at `at` in `args` into `dest` at `to`; its cost.
uint clamped(uint at, uint to) {
    uint cost;
    if (kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint count = min(args.Load(at), 1u << 24);
        uint instances = min(args.Load(at + 4), (1u << 26) / max(count, 1u));
        cost = count * instances;
        dest.Store2(to, uint2(count, instances));
        // The rest of the record as it is: first vertex and instance (4 words
        // in all), or first index, base vertex and first instance (5).
        if (kind == 1) {
            dest.Store3(to + 8, args.Load3(at + 8));
        } else {
            dest.Store2(to + 8, args.Load2(at + 8));
        }
    } else if (kind == 2) {
        uint3 g = args.Load3(at);
        // Up to `widest` groups in x run as asked; a wider record is cut to
        // D3D12's 65,535 as before.
        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));
        // x * y fits 32 bits where it is looked at; the whole count may not.
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64;
        dest.Store3(to, g);
    } else {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = args.Load3(at);
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128;
        dest.Store3(to, g);
    }
    return cost;
}
// A record past the budget (no cost reaches it).
static const uint PAST = 0xffffffffu;
groupshared uint costs[64];
// One group walks the records in tiles of 64: every lane clamps its own
// record, then the first lane charges the tile's records in order. No
// other group shares the budget: a shared add wraps once enough records
// are rejected, and a compare-exchange retries more the more records fit.
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint left = 0;
    uint refused = 0;
    uint largest = 0;
    if (lane == 0) {
        left = BUDGET - min(budget.Load(0), BUDGET);
    }
    // ExecuteIndirect runs min(max, count) records: no others are clamped or
    // charged. The loop still counts tiles up to `records`, a constant, as
    // the compiler cannot prove that a value read from memory is the same
    // in every lane, and barriers need that; tiles past `walked` only wait
    // at them.
    uint walked = records;
    if ((counted & 3u) != 0) {
        walked = min(records, countWord.Load(0));
    }
    bool window = (counted & 2u) != 0;
    for (uint tile = 0; tile < records / 64 + min(records % 64, 1u); tile++) {
        uint record = tile * 64 + lane;
        uint to = record * stride;
        uint cost = 0;
        if (record < walked) {
            uint at = window ? countWord.Load(4 + record * 4) : to;
            cost = clamped(at, to);
        }
        costs[lane] = cost;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0 && tile * 64 < walked) {
            // The tile's walked records only: the slots past them cost nothing.
            uint own = min(64u, walked - tile * 64);
            for (uint i = 0; i < own; i++) {
                if (costs[i] > left) {
                    // A record that does not fit runs empty. With `rest`
                    // it takes what is left, so those after it run empty
                    // too; without, the ones after it that fit run.
                    refused += 1;
                    largest = max(largest, costs[i]);
                    costs[i] = PAST;
                    if (rest != 0) {
                        left = 0;
                    }
                } else {
                    left -= costs[i];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (costs[lane] == PAST) {
            // Draws keep their layout with no vertices; groups become zero.
            dest.Store(to, 0);
        }
    }
    if (lane == 0) {
        budget.Store(0, BUDGET - left);
        if (refused != 0) {
            budget.Store(4, budget.Load(4) + refused);
            budget.Store(8, max(budget.Load(8), largest));
        }
    }
}

// The gather form (`indirect::record_batch` with `VICTORY_CLAMP_GATHER`):
// one dispatch clamps every record a host list hoisted into its prelude
// (or a run of them, `indirect::plan_gather`), in the calls' order, where
// the batch had one dispatch and one barrier per call. `records` is the
// number of rows of the table, which is bound where the count word is
// above (t1). A row is four words:
//   0: the record's kind (bits 0-3), its source (bits 4-7), its call's
//      count source (bits 8-11, 15 for none) and the record's index in its
//      call (bits 12-31);
//   1: the record's byte offset in its source;
//   2: the byte offset of its clamped form in `dest`;
//   3: the byte offset of its call's count word in the count source.
// Sources 0-7 are t0 (`args`) and t2-t8: title buffers' copies, only read.
// The budget is charged row by row, as the calls' own clamps charged it
// one after the other.
#define GATHER_RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u1), UAV(u0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8)"
ByteAddressBuffer source1 : register(t2);
ByteAddressBuffer source2 : register(t3);
ByteAddressBuffer source3 : register(t4);
ByteAddressBuffer source4 : register(t5);
ByteAddressBuffer source5 : register(t6);
ByteAddressBuffer source6 : register(t7);
ByteAddressBuffer source7 : register(t8);
// No count source.
static const uint UNCOUNTED = 15u;
// The word at byte `at` of source `source`.
uint gathered(uint source, uint at) {
    switch (source) {
    case 0: return args.Load(at);
    case 1: return source1.Load(at);
    case 2: return source2.Load(at);
    case 3: return source3.Load(at);
    case 4: return source4.Load(at);
    case 5: return source5.Load(at);
    case 6: return source6.Load(at);
    default: return source7.Load(at);
    }
}
// `clamped` for a record of `kind` at `at` in source `source`: the same
// bounds, the same words read and written.
uint clamped_from(uint kind, uint source, uint at, uint to) {
    uint cost;
    if (kind <= 1) {
        uint count = min(gathered(source, at), 1u << 24);
        uint instances = min(gathered(source, at + 4), (1u << 26) / max(count, 1u));
        cost = count * instances;
        dest.Store2(to, uint2(count, instances));
        if (kind == 1) {
            dest.Store3(to + 8, uint3(gathered(source, at + 8), gathered(source, at + 12), gathered(source, at + 16)));
        } else {
            dest.Store2(to + 8, uint2(gathered(source, at + 8), gathered(source, at + 12)));
        }
    } else if (kind == 2) {
        uint3 g = uint3(gathered(source, at), gathered(source, at + 4), gathered(source, at + 8));
        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64;
        dest.Store3(to, g);
    } else {
        uint3 g = uint3(gathered(source, at), gathered(source, at + 4), gathered(source, at + 8));
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128;
        dest.Store3(to, g);
    }
    return cost;
}
[RootSignature(GATHER_RS)]
[numthreads(64, 1, 1)]
void gather(uint lane : SV_GroupIndex) {
    uint left = 0;
    uint refused = 0;
    uint largest = 0;
    if (lane == 0) {
        left = BUDGET - min(budget.Load(0), BUDGET);
    }
    // `records` (rows) is a constant: the loop and its barriers are the
    // same in every lane.
    for (uint tile = 0; tile < records / 64 + min(records % 64, 1u); tile++) {
        uint row = tile * 64 + lane;
        uint to = 0;
        uint cost = 0;
        if (row < records) {
            uint4 r = countWord.Load4(row * 16);
            uint kind = r.x & 15u;
            uint source = (r.x >> 4) & 15u;
            uint counter = (r.x >> 8) & 15u;
            uint index = r.x >> 12;
            to = r.z;
            // ExecuteIndirect runs min(max, count) records of a call: those
            // past its count are neither clamped nor charged.
            if (counter == UNCOUNTED || index < gathered(counter, r.w)) {
                cost = clamped_from(kind, source, r.y, to);
            }
        }
        costs[lane] = cost;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0) {
            uint own = min(64u, records - tile * 64);
            for (uint i = 0; i < own; i++) {
                if (costs[i] > left) {
                    refused += 1;
                    largest = max(largest, costs[i]);
                    costs[i] = PAST;
                    if (rest != 0) {
                        left = 0;
                    }
                } else {
                    left -= costs[i];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (costs[lane] == PAST) {
            dest.Store(to, 0);
        }
    }
    if (lane == 0) {
        budget.Store(0, BUDGET - left);
        if (refused != 0) {
            budget.Store(4, budget.Load(4) + refused);
            budget.Store(8, max(budget.Load(8), largest));
        }
    }
}
