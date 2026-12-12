#pragma once

// Telling when the filter hasn't been drawn for a while.
//
// OBS only draws a filter while it's on and its source is showing somewhere (a scene on air,
// the preview, a projector). Turned off, hidden or switched away from, the filter just stops
// being called, and nothing tells it so. The frames it was holding back (see
// eyeliner-filter.cpp) are then from before the break, so the filter watches OBS's frame times
// for a jump and starts over when it sees one.

#include <algorithm>
#include <cstdint>

namespace eyeliner {

// A jump of more than this many frames, and more than BREAK_SECONDS, is a break. When a frame
// takes too long to render (a browser source loading, a shader compiling, a game hogging the
// GPU), OBS skips the frames it missed, so its frame time jumps ahead by several frames while
// the filter was drawn all along. Those stalls mustn't throw the held-back frames away and make
// the liner fade out and back in mid-stream. Stalls are a few frames, and the frame count alone
// gets short at high frame rates (6 frames is 50 ms at 120 fps), hence the time floor too; a
// filter turned off or a source hidden by hand is away far longer than either.
constexpr uint64_t BREAK_FRAMES = 6;
constexpr uint64_t BREAK_NANOSECONDS = 500'000'000; // half a second

// Whether the video jumped from `previous_time` to `time` (OBS's frame times, in nanoseconds)
// by more than BREAK_FRAMES frames of `frame_interval` nanoseconds and more than
// BREAK_NANOSECONDS, or went backwards. Never on the first frame (`previous_time` 0), when
// there's nothing to start over from.
inline bool video_had_break(uint64_t previous_time, uint64_t time, uint64_t frame_interval)
{
	if (previous_time == 0)
		return false;
	if (time < previous_time)
		return true;
	return time - previous_time > std::max(BREAK_FRAMES * frame_interval, BREAK_NANOSECONDS);
}

} // namespace eyeliner
