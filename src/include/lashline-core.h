#pragma once

// A small C interface to Lashline's face tracker and liner shape, for the iPhone app. Swift
// calls C directly, while the C++ types underneath (ONNX Runtime sessions, std::optional)
// don't cross over cleanly.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { LASHLINE_FACE_POINT_COUNT = 478 };

typedef struct LashlineTracker LashlineTracker;

typedef struct {
	float x;
	float y;
} LashlinePoint;

// Sizes are fractions of the eye's width. See Look in eyeliner-shape.hpp.
typedef struct {
	float inner_thickness;
	float outer_thickness;
	float wing_length;
	float wing_lift_degrees;
	float softness;
	bool lashes;
	float lash_length_scale; // 1 is the standard lash
	float lash_thickness_scale;
	bool eye_color;            // colored contacts; the color itself is the renderer's
	float eye_color_intensity; // 0 to 1
	float eye_glow;            // 0 (none) to 1
	// Glasses mode: a thicker liner and a darker wing, so it reads through lenses. Turn the
	// tracker's lid snapping off with it (lashline_tracker_set_lid_snapping), since glare on
	// the lenses throws the snapping off.
	bool glasses;
} LashlineLook;

typedef struct {
	LashlinePoint position;
	float alpha; // 1 inside the liner, fading to 0 at its soft edge
} LashlineVertex;

// A point of the colored-contacts mesh. See IrisVertex in eyeliner-shape.hpp for how the
// renderer turns these into a color per pixel.
typedef struct {
	LashlinePoint position;
	LashlinePoint iris; // relative to the iris: its center is (0, 0) and its edge is 1 away
	float tint;         // 0 to 1
	float glow;         // 0 to 1
} LashlineIrisVertex;

LashlineLook lashline_default_look(void);

// Returns NULL and writes a message to `error` when the models can't be loaded.
LashlineTracker *lashline_tracker_create(const char *detector_model_path, const char *landmark_model_path, char *error,
					 size_t error_size);
void lashline_tracker_destroy(LashlineTracker *tracker);

// Each face's points are smoothed from frame to frame, so the liner holds steady. Smoothing
// goes by when each frame was captured; the functions without a time use the time they're
// called, which is close enough for frames tracked as they arrive.

// Tracks a face in a BGRA image (the iPhone camera's format). When there is one, fills
// `points` (LASHLINE_FACE_POINT_COUNT of them, in image pixels) and returns true.
bool lashline_track_bgra(LashlineTracker *tracker, const uint8_t *pixels, int width, int height, int stride,
			 LashlinePoint *points);

// Tracks up to `max_faces` faces in a BGRA image. Fills `points` with
// LASHLINE_FACE_POINT_COUNT points per face, one face after another (so it needs room for
// max_faces * LASHLINE_FACE_POINT_COUNT), and returns how many faces there are.
int lashline_track_faces_bgra(LashlineTracker *tracker, const uint8_t *pixels, int width, int height, int stride,
			      int max_faces, LashlinePoint *points);

// lashline_track_faces_bgra for a frame captured at `time_seconds` (from any starting point,
// such as the camera frame's presentation time).
int lashline_track_faces_bgra_at(LashlineTracker *tracker, const uint8_t *pixels, int width, int height, int stride,
				 double time_seconds, int max_faces, LashlinePoint *points);

// lashline_track_faces_bgra_at, plus each face's visibility (0 to 1) in `visibilities` (room
// for max_faces). Multiply the opacity of everything drawn on a face (the liner, the lashes,
// the iris tint and glow) by its visibility. It's 1 while the face is tracked. When a face is
// lost (most often a head turned too far), it's still returned for about a quarter of a second
// with its last points, its visibility fading to 0, so the liner fades out instead of
// vanishing; a face found again fades back in the same way. The functions above leave out
// faces that are fading out, and the fades.
int lashline_track_faces_with_visibility_bgra_at(LashlineTracker *tracker, const uint8_t *pixels, int width, int height,
						 int stride, double time_seconds, int max_faces, LashlinePoint *points,
						 float *visibilities);

// Forgets every face, so the next frame starts afresh, e.g. after switching cameras.
void lashline_tracker_reset(LashlineTracker *tracker);

// Smoothing is on unless this turns it off.
void lashline_tracker_set_smoothing(LashlineTracker *tracker, bool enabled);

// Moving the upper lids onto the lash line seen in the frame is on unless this turns it off.
// Turn it off in glasses mode (LashlineLook.glasses).
void lashline_tracker_set_lid_snapping(LashlineTracker *tracker, bool enabled);

// Writes the liner's triangles (three vertices each, in the same space as `points`) into
// `vertices` and returns how many vertices there are. If that's more than `capacity`, only
// `capacity` were written; call again with a bigger buffer.
size_t lashline_liner_triangles(const LashlinePoint *points, const LashlineLook *look, LashlineVertex *vertices,
				size_t capacity);

// The same for the colored contacts: triangles covering each iris where it shows between the
// lids. None when `look->eye_color` is off.
size_t lashline_iris_triangles(const LashlinePoint *points, const LashlineLook *look, LashlineIrisVertex *vertices,
			       size_t capacity);

#ifdef __cplusplus
}
#endif
