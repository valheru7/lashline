// Checks of how the filter tells a break in the video from OBS skipping a frame or two:
//
//   cmake --build build-tests --target video-gap-test && build-tests/video-gap-test
//
// Prints each failed check and exits with 1 if any failed.

#include "video-gap.hpp"

#include <cstdio>

using namespace eyeliner;

namespace {

int failures = 0;

void check(bool passed, const char *what)
{
	if (passed)
		return;
	std::printf("FAILED: %s\n", what);
	failures++;
}

// 60 fps, in nanoseconds.
constexpr uint64_t INTERVAL = 16'666'667;
// Somewhere well into a session; OBS's frame times aren't small.
constexpr uint64_t START = 1'000'000'000'000;

} // namespace

int main()
{
	check(!video_had_break(0, START, INTERVAL), "the first frame isn't a break");
	check(!video_had_break(START, START + INTERVAL, INTERVAL), "the next frame isn't a break");
	check(!video_had_break(START, START + 3 * INTERVAL, INTERVAL), "two skipped frames aren't a break");
	check(video_had_break(START, START + 5'000'000'000, INTERVAL), "five seconds off is a break");
	check(video_had_break(START, START - INTERVAL, INTERVAL), "time going backwards is a break");

	// A render stall: OBS skips the frames it missed, though the filter was drawn throughout.
	constexpr uint64_t STALL = 200'000'000;
	check(!video_had_break(START, START + STALL, INTERVAL), "a 200 ms stall at 60 fps isn't a break");
	check(!video_had_break(START, START + STALL, INTERVAL / 2), "a 200 ms stall at 120 fps isn't a break");
	check(video_had_break(START, START + 600'000'000, INTERVAL), "0.6 seconds off at 60 fps is a break");
	check(video_had_break(START, START + 600'000'000, INTERVAL / 2), "0.6 seconds off at 120 fps is a break");

	// At a low frame rate BREAK_FRAMES frames is longer than half a second, and the frames rule.
	constexpr uint64_t SLOW_INTERVAL = 100'000'000; // 10 fps
	check(!video_had_break(START, START + BREAK_FRAMES * SLOW_INTERVAL, SLOW_INTERVAL),
	      "BREAK_FRAMES frames at 10 fps isn't a break");
	check(video_had_break(START, START + (BREAK_FRAMES + 1) * SLOW_INTERVAL, SLOW_INTERVAL),
	      "more than BREAK_FRAMES frames at 10 fps is a break");

	if (failures == 0)
		std::printf("All video gap checks passed.\n");
	return failures == 0 ? 0 : 1;
}
