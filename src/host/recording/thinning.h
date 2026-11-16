#pragma once
// thinning.h: the thinning rule of design/recordings.md ("Thinning"). The items
// of a view, or of a scene's entity part, are numbered in arrival order by
// their ordinal n = 0, 1, 2, ...; with N recorded so far, item n has the age
// d = N - 1 - n, its band is 0 when d < h and floor(log2(d / h + 1)) otherwise,
// and thinning keeps it when n is a multiple of 2^band. A band only grows as N
// grows, so thinning only ever removes items.
#include "recording/index.h"

#include <cstdint>

namespace caliper_rec {

// The band of item n of N at the horizon h (h >= 1): the largest b with h * (2^b - 1) <= d.
uint32_t thinning_band(uint64_t n, uint64_t N, uint64_t h);
bool thinning_keeps(uint64_t n, uint64_t N, uint64_t h);
// Whether thinning may remove an item at all: a snapshot or an entity part's
// update that is not static. VIEWS, CONTROLS, series and text values, class
// tables, clears, entity transforms and static items are never thinned, nor
// is the first update of an entity part after a clear or a reset removed it
// (kFlagReturns), so that a keyframe that names a thinned update falls back to
// an older kept one only within the same run of updates; the first item of a
// view or part is kept by the rule itself (0 is a multiple of every power of two).
bool thinnable(const Entry& e);
// How many of N items of one channel the rule keeps (a closed form for tests
// and the recorder's estimate).
uint64_t thinning_kept(uint64_t N, uint64_t h);

}  // namespace caliper_rec
