#pragma once

// Finds the 478 face-mesh points in a video frame, using MediaPipe's face detector and face
// landmark models (converted to ONNX). This is a port of prototype/tracker.py; keep the two
// in step, since compare_tracker.py checks the Python one against MediaPipe itself.
//
// 1. When there's no face yet, the detector (128x128) finds one in the whole frame. If it finds
//    none there, it looks again in frame-tall squares zoomed to fill its input, for faces too
//    small to find in the whole frame (someone a few meters back).
// 2. The face's region is cut out, rotated upright using the eyes, and fed to the landmark
//    model (256x256). The detector only knows faces that are roughly upright, so it also
//    looks at the frame turned each quarter turn, for faces on their side or upside down.
// 3. On the next frame the region comes from those points, so the detector only runs again
//    when the face is lost.
//
// 4. The upper lids' points are moved onto the darkest line near them in the frame itself,
//    the lash line, since the landmark model's lid line can be a few pixels off.
//
// 5. Each face's points are smoothed over time (a One Euro filter on every point), since the
//    landmark model's points wobble by a pixel or so from frame to frame even when the face is
//    still. The regions in step 3 come from the points as the model gave them, before steps 4
//    and 5.
//
// 6. A face the landmark model loses (most often a head turned past about 45 degrees) isn't
//    dropped at once: its last points stay put and fade out (see TrackedFace::visibility),
//    while the landmark model keeps looking in its last region. If the face comes back in
//    time it carries on, smoothing and all; if not, it's dropped and the detector takes over.
//
// track_all() follows several faces the same way, one region each, and also runs the
// detector every few frames while it has room for more, to pick up someone stepping in.
// (The Python prototype only does one face, doesn't snap or smooth, and only looks for faces
// in the whole frame as it is: compare it with snapping and smoothing off, on upright faces
// that fill enough of the frame to be found without zooming.)

#include "one-euro-filter.hpp"
#include "onnx-runtime.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace eyeliner {

struct Affine;

struct Point {
	float x = 0;
	float y = 0;
};

// The byte order of a 4-byte pixel. OBS hands us RGBA; iPhone cameras give BGRA.
enum class PixelOrder { RGBA, BGRA };

// An image in memory, 4 bytes per pixel. The tracker only reads it.
struct ImageView {
	const uint8_t *pixels = nullptr;
	int width = 0;
	int height = 0;
	int stride = 0; // bytes per row
	PixelOrder order = PixelOrder::RGBA;
};

// A rotated square in image pixels.
struct Region {
	Point center;
	float size = 0;
	float rotation = 0; // radians
};

constexpr int FACE_MESH_POINT_COUNT = 478;
using FaceMesh = std::array<Point, FACE_MESH_POINT_COUNT>;

// One face in a frame, as track_faces() gives it.
struct TrackedFace {
	FaceMesh points; // in image pixels
	// How much of what's drawn on this face to show, 0 to 1: the renderer multiplies the liner's
	// and the iris tint's opacity by it. It's 1 while the face is followed. When the face is
	// lost, `points` stay where they last were and this fades to 0 over about a quarter of a
	// second, and then the face is gone; a newly found face fades in from 0 the same way. So
	// the liner never cuts in or out from one frame to the next.
	float visibility = 1;
	// False while the face is lost and fading out on its last points.
	bool found = true;
};

// Follows one face's presence score from the landmark model (its confidence that its region
// holds a face), frame by frame: whether the face counts as found, and how visible what's drawn
// on it is (see TrackedFace::visibility).
struct FacePresence {
	// A face is found at FIND_SCORE, and once found it's kept down to KEEP_SCORE, so a face
	// hovering near the line doesn't flicker found, lost, found. Turned 45 to 50 degrees the
	// score wanders between about 0.3 and 0.5, and the points still sit on the near eye then
	// (the far eye's liner has faded out by that turn anyway).
	static constexpr float FIND_SCORE = 0.5f;
	static constexpr float KEEP_SCORE = 0.3f;
	// Visibility goes from 0 to 1, or 1 to 0, over this long (seconds).
	static constexpr double FADE_SECONDS = 0.25;
	// Frames with no usable time (the same time as the last, from a caller that doesn't give
	// one, or going backwards) count as this long, so a fade still finishes.
	static constexpr double UNTIMED_FRAME_SECONDS = 1.0 / 30;

	bool found = false;   // a new face isn't, until its first score
	float visibility = 0; // a new face fades in
	std::optional<double> last_time;

	// Takes the score (0 to 1) for the frame captured at `time` (seconds). Returns false once
	// the face is gone: lost, and faded all the way out.
	bool update(float presence, double time);
};

// Moves the upper lids' points between the corners onto the lash line seen in `image` (step 4
// above). FaceTracker does this itself; it's here on its own so it can be tested.
void snap_upper_lids(FaceMesh &points, const ImageView &image);

// A square part of a frame, in image pixels.
struct Square {
	float left = 0;
	float top = 0;
	float side = 0;
};

// The squares of a `width` by `height` frame that the detector looks at zoomed in when it finds
// no face in the whole frame: as tall as the frame (as wide, in a portrait frame), overlapping
// by half, the last one flush with the frame's far edge. None in a square or empty frame.
// FaceTracker does this itself; it's here on its own so it can be tested.
std::vector<Square> zoomed_squares(int width, int height);

class FaceTracker {
public:
	// Throws Ort::Exception when the models can't be loaded.
	FaceTracker(const std::string &detector_model_path, const std::string &landmark_model_path);

	// The face's points in image pixels, or nothing when there's no face. `time` is when the
	// frame was captured, in seconds from any starting point; smoothing goes by it.
	std::optional<FaceMesh> track(const ImageView &image, double time);

	// Up to `max_faces` faces' points in image pixels, in the order they were found. Faces that
	// are lost and fading out are left out, as are the fades; track_faces() has them.
	std::vector<FaceMesh> track_all(const ImageView &image, int max_faces, double time);

	// track_all() with each face's visibility, including faces that are fading out.
	std::vector<TrackedFace> track_faces(const ImageView &image, int max_faces, double time);

	// Smoothing is on unless this turns it off. Either way each face's smoothing starts over,
	// so turning it back on never blends in points from before it was off.
	void set_smoothing(bool enabled)
	{
		smoothing = enabled;
		for (FollowedFace &face : faces)
			face.last_time.reset();
	}

	// Moving the upper lids onto the lash line seen in the frame (see face-tracker.cpp) is on
	// unless this turns it off.
	void set_lid_snapping(bool enabled) { lid_snapping = enabled; }

	// Forgets every face, so the next frame starts afresh: for when the video jumps to
	// somewhere else, like a different camera.
	void reset() { faces.clear(); }

private:
	struct PointFilter {
		OneEuroFilter x;
		OneEuroFilter y;
	};

	struct FollowedFace {
		Region region; // where to look in the next frame
		// Each point's smoothing, which belongs to this face alone.
		std::array<PointFilter, FACE_MESH_POINT_COUNT> filters;
		std::optional<double> last_time; // when the last points were smoothed

		FacePresence presence;
		FaceMesh shown; // the points last given out, held while the face is lost

		// `points` smoothed with this face's earlier ones. `face_size` is in pixels.
		FaceMesh smooth(const FaceMesh &points, float face_size, double time);
	};

	struct Detection {
		Region region;
		float score; // the detector's confidence, 0 to 1
	};

	// Every face the detector finds, most confident first.
	std::vector<Region> detect(const ImageView &image);
	// Every confident finding of the detector in the frame turned by `quarter_turns` quarter
	// turns, as regions of the frame as it is. A face can be found by several neighboring
	// anchors.
	std::vector<Detection> detect_turned(const ImageView &image, int quarter_turns);
	// The detector's confident findings in a square of the frame, zoomed to fill its input, for
	// faces too small to find in the whole frame.
	std::vector<Detection> detect_in_square(const ImageView &image, const Square &square);
	// Runs the detector on its input (already sampled) and keeps findings of at least
	// `min_score`, mapped back to the frame by `to_image` (`scale`: frame pixels to input pixels).
	std::vector<Detection> run_detector(const Affine &to_image, float scale, float min_score);
	struct Landmarks {
		FaceMesh points;
		float presence; // the model's confidence that there's a face in the region, 0 to 1
	};
	Landmarks landmarks(const ImageView &image, const Region &region);

	Ort::Env env;
	Ort::Session detector{nullptr};
	Ort::Session landmarker{nullptr};
	std::vector<FollowedFace> faces; // one per face being followed
	bool smoothing = true;
	bool lid_snapping = true;
	int frames_since_detection = 0;
	std::vector<float> detector_input;
	std::vector<float> landmark_input;
};

} // namespace eyeliner
