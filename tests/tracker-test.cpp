// Checks of the face tracker's parts that don't need the face models: following a face's
// presence score (holding a lost face, fading it out and back in), snapping the upper lids onto
// the lash line, and where it looks for faces too small to find in the whole frame, on made-up
// scores, small drawn images and frame sizes:
//
//   cmake --build build-tests --target tracker-test && build-tests/tracker-test
//
// Prints each failed check and exits with 1 if any failed.

#include "face-tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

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

constexpr double FRAME = 1.0 / 60; // seconds
// The most visibility may change in one 60 fps frame: a fade, never a cut.
constexpr float MAX_STEP = float(FRAME / FacePresence::FADE_SECONDS) + 1e-4f;

// A face found and fully faded in, at time `*time`.
FacePresence a_followed_face(double *time)
{
	FacePresence face;
	for (int frame = 0; frame < 60; frame++, *time += FRAME)
		face.update(0.9f, *time);
	return face;
}

void a_new_face_fades_in()
{
	FacePresence face;
	double time = 0;
	check(face.update(0.9f, time) && face.found, "a face scoring well is found");
	check(face.visibility == 0, "a new face starts invisible");
	float last = face.visibility;
	bool smooth = true;
	for (int frame = 1; frame <= 15; frame++) {
		time += FRAME;
		face.update(0.9f, time);
		smooth = smooth && face.visibility - last <= MAX_STEP;
		last = face.visibility;
	}
	check(smooth, "a new face fades in a step at a time");
	check(face.visibility == 1, "a new face is fully visible after the fade time");
}

void a_face_never_found_is_dropped()
{
	FacePresence face;
	check(!face.update(0.1f, 0), "a region the landmark model finds no face in is dropped at once");
}

void one_bad_frame_keeps_the_face()
{
	double time = 0;
	FacePresence face = a_followed_face(&time);
	check(face.visibility == 1, "a followed face is fully visible");
	check(face.update(0.05f, time), "one bad frame doesn't drop the face");
	check(!face.found, "the face counts as lost during the bad frame");
	check(face.visibility > 0.9f, "one bad frame only dims the liner a little");
	time += FRAME;
	check(face.update(0.9f, time) && face.found, "the face is found again on the next good frame");
}

void a_long_loss_fades_out_then_drops()
{
	double time = 0;
	FacePresence face = a_followed_face(&time);
	float last = face.visibility;
	bool smooth = true, kept = true;
	double lost_at = time;
	// Up to just short of the fade time, the face is kept and fades down.
	for (; time < lost_at + FacePresence::FADE_SECONDS - FRAME / 2; time += FRAME) {
		kept = kept && face.update(0.0f, time);
		smooth = smooth && last - face.visibility <= MAX_STEP;
		last = face.visibility;
	}
	check(kept, "a lost face is kept while it fades");
	check(smooth, "a lost face fades out a step at a time");
	check(last > 0 && last < 0.1f, "a lost face is nearly faded out by the fade time");
	bool dropped = false;
	for (int frame = 0; frame < 3 && !dropped; frame++, time += FRAME)
		dropped = !face.update(0.0f, time);
	check(dropped, "a lost face is dropped once it has faded out");
	check(face.visibility == 0, "a dropped face is invisible");
}

void a_face_found_again_fades_back_in()
{
	double time = 0;
	FacePresence face = a_followed_face(&time);
	for (int frame = 0; frame < 9; frame++, time += FRAME)
		face.update(0.0f, time);
	const float dimmed = face.visibility;
	check(dimmed > 0.2f && dimmed < 0.6f, "a face lost for 9 frames is part faded");
	float last = dimmed;
	bool smooth = true;
	for (int frame = 0; frame < 20; frame++, time += FRAME) {
		check(face.update(0.9f, time), "a face found again is kept");
		smooth = smooth && face.visibility - last <= MAX_STEP && face.visibility >= last;
		last = face.visibility;
	}
	check(face.found, "a face found again counts as found");
	check(smooth, "a face found again fades back in from where it was, a step at a time");
	check(face.visibility == 1, "a face found again ends fully visible");
}

void scores_near_the_line_dont_cut()
{
	// Hovering around the finding score: once found, it stays found.
	double time = 0;
	FacePresence face = a_followed_face(&time);
	bool steady = true;
	for (int frame = 0; frame < 120; frame++, time += FRAME) {
		float score = frame % 2 ? FacePresence::FIND_SCORE + 0.05f : FacePresence::FIND_SCORE - 0.05f;
		steady = steady && face.update(score, time) && face.found;
	}
	check(steady, "a followed face whose score wavers around the finding score stays found");
	check(face.visibility == 1, "and stays fully visible");

	// Flickering across the keeping score as well: lost and found by turns, but never a cut.
	float last = face.visibility, lowest = 1;
	bool kept = true, smooth = true;
	for (int frame = 0; frame < 120; frame++, time += FRAME) {
		float score = frame % 2 ? FacePresence::FIND_SCORE + 0.05f : FacePresence::KEEP_SCORE - 0.05f;
		kept = kept && face.update(score, time);
		smooth = smooth && std::abs(face.visibility - last) <= MAX_STEP;
		last = face.visibility;
		lowest = std::min(lowest, face.visibility);
	}
	check(kept, "a face flickering lost and found is never dropped");
	check(smooth, "a face flickering lost and found never cuts in or out");
	check(lowest > 0.85f, "a face flickering lost and found barely dims");
}

void frames_without_times_still_fade()
{
	// A caller that gives every frame the same time (track-video without a frame rate).
	double time = 0;
	FacePresence face = a_followed_face(&time);
	int frames = 0;
	while (face.update(0.0f, time) && frames < 100)
		frames++;
	check(frames > 2 && frames < 12, "a lost face fades out in a few frames even with no times");
}

// --- Lid snapping ---

// A small BGRA image of skin with a lash line drawn on it, and a face mesh whose right upper lid
// is a few pixels off that line. The left eye is left out (its corners at one point), which
// snapping skips.
constexpr int IMAGE_WIDTH = 200;
constexpr int IMAGE_HEIGHT = 120;
constexpr float INNER_X = 60, OUTER_X = 140, CORNER_Y = 70; // the right eye's corners
constexpr float LID_ARCH = 12;                              // the lash line's height at the lid's middle
constexpr float MODEL_MISS = 3;                             // how far below it the "model" puts the lid's middle
constexpr std::array<int, 7> RIGHT_LID_MIDDLE{173, 157, 158, 159, 160, 161, 246};

struct Pixel {
	uint8_t r, g, b;
};
constexpr Pixel SKIN{190, 150, 130};
constexpr Pixel LASH_LINE{40, 30, 30};
constexpr Pixel LASH_LINE_EDGE{110, 85, 75}; // the lash line's softer edges
constexpr Pixel GLARE{250, 250, 250};
constexpr Pixel FRAME_RIM{15, 15, 15};

// How far along the lid `x` is, 0 at the inner corner and 1 at the outer.
float along(float x)
{
	return (x - INNER_X) / (OUTER_X - INNER_X);
}

// The lash line's height in the image at `x`: an arch through both corners.
float lash_line_y(float x)
{
	return CORNER_Y - LID_ARCH * std::sin(3.14159265f * along(x));
}

struct Image {
	std::vector<uint8_t> pixels = std::vector<uint8_t>(size_t(IMAGE_WIDTH) * IMAGE_HEIGHT * 4);

	void fill(int x0, int y0, int x1, int y1, Pixel color)
	{
		for (int y = std::max(0, y0); y < std::min(IMAGE_HEIGHT, y1); y++)
			for (int x = std::max(0, x0); x < std::min(IMAGE_WIDTH, x1); x++) {
				uint8_t *pixel = &pixels[(size_t(y) * IMAGE_WIDTH + x) * 4];
				pixel[0] = color.b; // BGRA
				pixel[1] = color.g;
				pixel[2] = color.r;
				pixel[3] = 255;
			}
	}

	ImageView view() const { return {pixels.data(), IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_WIDTH * 4, PixelOrder::BGRA}; }
};

// Skin with a lash line along the arch: darkest down its middle, softer a pixel either side.
// (Pixels are sampled at their corners, so pixel (x, y) is the image's value at (x, y).)
Image lid_image()
{
	Image image;
	image.fill(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT, SKIN);
	for (int x = int(INNER_X); x <= int(OUTER_X); x++) {
		int y = int(std::lround(lash_line_y(float(x))));
		image.fill(x, y - 1, x + 1, y + 2, LASH_LINE_EDGE);
		image.fill(x, y, x + 1, y + 1, LASH_LINE);
	}
	return image;
}

// The lid as the landmark model might give it: through the corners, but sagging up to
// MODEL_MISS below the lash line in the middle.
FaceMesh face_with_lid_off()
{
	FaceMesh face{};
	face[10] = {100, 0};    // forehead
	face[152] = {100, 119}; // chin
	face[133] = {INNER_X, CORNER_Y};
	face[33] = {OUTER_X, CORNER_Y};
	face[362] = face[263] = {150, 60}; // no left eye
	for (size_t i = 0; i < RIGHT_LID_MIDDLE.size(); i++) {
		float x = INNER_X + (OUTER_X - INNER_X) * float(i + 1) / 8;
		face[RIGHT_LID_MIDDLE[i]] = {x, lash_line_y(x) + MODEL_MISS * std::sin(3.14159265f * along(x))};
	}
	return face;
}

// The worst any lid point misses the lash line by, in pixels.
float worst_miss(const FaceMesh &face)
{
	float worst = 0;
	for (int index : RIGHT_LID_MIDDLE)
		worst = std::max(worst, std::abs(face[index].y - lash_line_y(face[index].x)));
	return worst;
}

// The worst kink in the lid, in pixels: the largest bend (second difference) in how far each
// point is off the lash line, counting the corners, which sit on it. A lid that follows the
// lash line, or misses it evenly, has none; one point caught on something else makes one.
float worst_kink(const FaceMesh &face)
{
	std::vector<float> miss{0};
	for (int index : RIGHT_LID_MIDDLE)
		miss.push_back(face[index].y - lash_line_y(face[index].x));
	miss.push_back(0);
	float worst = 0;
	for (size_t i = 1; i + 1 < miss.size(); i++)
		worst = std::max(worst, std::abs(miss[i - 1] - 2 * miss[i] + miss[i + 1]));
	return worst;
}

void the_lid_snaps_onto_a_clean_lash_line()
{
	const Image image = lid_image();
	const FaceMesh model = face_with_lid_off();
	check(worst_miss(model) > 2.5f, "the made-up lid starts off the lash line");
	FaceMesh face = model;
	snap_upper_lids(face, image.view());
	check(worst_miss(face) < 1.0f, "the lid snaps onto a clean lash line");
	check(worst_kink(face) < 1.0f, "a clean lid snaps without kinks");
	check(face[133].x == model[133].x && face[133].y == model[133].y && face[33].x == model[33].x &&
		      face[33].y == model[33].y,
	      "the eye's corners stay put");
}

void glare_doesnt_pull_the_lid_off()
{
	// A lens reflection just above the lid's middle, with the glasses' dark rim along its lower
	// edge, darker than the lash line and within the snap's reach.
	Image image = lid_image();
	const float middle = (INNER_X + OUTER_X) / 2;
	const int rim_y = int(std::lround(lash_line_y(middle))) - 3;
	image.fill(int(middle) - 15, rim_y - 10, int(middle) + 15, rim_y, GLARE);
	image.fill(int(middle) - 15, rim_y, int(middle) + 15, rim_y + 2, FRAME_RIM);

	const FaceMesh model = face_with_lid_off();
	FaceMesh face = model;
	snap_upper_lids(face, image.view());
	check(worst_miss(face) < 1.5f, "glare and a glasses rim near the lid don't pull it off the lash line");
	check(worst_kink(face) < 1.0f, "glare and a glasses rim near the lid don't kink it");
}

void a_lid_with_no_lash_line_stays_put()
{
	Image image;
	image.fill(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT, SKIN);
	const FaceMesh model = face_with_lid_off();
	FaceMesh face = model;
	snap_upper_lids(face, image.view());
	bool same = true;
	for (int index : RIGHT_LID_MIDDLE)
		same = same && face[index].x == model[index].x && face[index].y == model[index].y;
	check(same, "a lid with no lash line to snap to stays where the model put it");
}

bool squares_are(const std::vector<Square> &squares, const std::vector<Square> &expected)
{
	if (squares.size() != expected.size())
		return false;
	for (size_t i = 0; i < squares.size(); i++)
		if (squares[i].left != expected[i].left || squares[i].top != expected[i].top ||
		    squares[i].side != expected[i].side)
			return false;
	return true;
}

void small_faces_are_looked_for_in_zoomed_squares()
{
	check(squares_are(zoomed_squares(1920, 1080), {{0, 0, 1080}, {540, 0, 1080}, {840, 0, 1080}}),
	      "a 16:9 frame is looked at in three frame-tall squares, the last flush with its right edge");
	check(squares_are(zoomed_squares(640, 480), {{0, 0, 480}, {160, 0, 480}}),
	      "a 4:3 frame is looked at in two frame-tall squares");
	check(squares_are(zoomed_squares(1080, 1920), {{0, 0, 1080}, {0, 540, 1080}, {0, 840, 1080}}),
	      "a portrait frame is looked at in frame-wide squares down it");
	check(zoomed_squares(480, 480).empty(), "a square frame isn't looked at again at the same zoom");
	check(zoomed_squares(1920, 0).empty() && zoomed_squares(0, 1080).empty(),
	      "a frame with no pixels has no squares");
}

} // namespace

int main()
{
	a_new_face_fades_in();
	a_face_never_found_is_dropped();
	one_bad_frame_keeps_the_face();
	a_long_loss_fades_out_then_drops();
	a_face_found_again_fades_back_in();
	scores_near_the_line_dont_cut();
	frames_without_times_still_fade();
	the_lid_snaps_onto_a_clean_lash_line();
	glare_doesnt_pull_the_lid_off();
	a_lid_with_no_lash_line_stays_put();
	small_faces_are_looked_for_in_zoomed_squares();
	if (failures == 0)
		std::printf("All tracker checks passed.\n");
	return failures == 0 ? 0 : 1;
}
