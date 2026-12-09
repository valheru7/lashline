// Checks of the liner shape on a made-up face, no camera or models needed:
//
//   cmake --build build-tests --target shape-test && build-tests/shape-test
//
// Prints each failed check and exits with 1 if any failed.

#include "eyeliner-shape.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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

// The eyes' corners sit on this line, in image pixels (y runs down).
constexpr float CORNER_Y = 5000;
// Big eyes, so the lashes' one-pixel soft fringe is too small to throw the sizes off.
constexpr float EYE_WIDTH = 4000;

// A face looking straight at the camera with its eyes open. Only the points the liner shape
// reads are placed; the rest stay at (0, 0).
FaceMesh straight_on_face()
{
	FaceMesh face{};
	constexpr std::array<int, 9> right_lid{133, 173, 157, 158, 159, 160, 161, 246, 33};
	constexpr std::array<int, 9> left_lid{362, 398, 384, 385, 386, 387, 388, 466, 263};
	constexpr float middle = 10000, inner_corner_gap = 1000, arch = 1200;
	for (size_t i = 0; i < right_lid.size(); i++) {
		// Inner corner to outer corner, arching up toward the forehead.
		float t = float(i) / (right_lid.size() - 1);
		float out = inner_corner_gap + EYE_WIDTH * t, up = arch * std::sin(3.14159265f * t);
		face[right_lid[i]] = {middle - out, CORNER_Y - up};
		face[left_lid[i]] = {middle + out, CORNER_Y - up};
	}
	// The lower lids, well below the upper ones: wide open.
	face[145] = {middle - inner_corner_gap - EYE_WIDTH / 2, CORNER_Y + 600};
	face[374] = {middle + inner_corner_gap + EYE_WIDTH / 2, CORNER_Y + 600};
	face[10] = {middle, 0};                // forehead
	face[152] = {middle, CORNER_Y + 9000}; // chin
	// The nose, down the middle from between the eyes.
	constexpr std::array<int, 7> nose{168, 6, 197, 195, 5, 4, 1};
	for (size_t i = 0; i < nose.size(); i++)
		face[nose[i]] = {middle, CORNER_Y - 200 + 700 * float(i)};
	return face;
}

// The right eye's lashes. Each eye's liner comes first, then its lashes, and the face is the
// same on both sides, so they're what lashes add to the first half of the triangles.
std::vector<Vertex> right_eye_lashes(const FaceMesh &face, Look look)
{
	look.lashes = false;
	size_t liner = eyeliner_triangles(face, look).size() / 2;
	look.lashes = true;
	std::vector<Vertex> both = eyeliner_triangles(face, look);
	size_t lashes = both.size() / 2 - liner;
	return {both.begin() + liner, both.begin() + liner + lashes};
}

// How much of the image the lashes cover, in square pixels.
float area(const std::vector<Vertex> &triangles)
{
	float total = 0;
	for (size_t i = 0; i + 2 < triangles.size(); i += 3) {
		Point a = triangles[i].position, b = triangles[i + 1].position, c = triangles[i + 2].position;
		total += std::abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2;
	}
	return total;
}

// How far the lashes reach above the eye's corners.
float reach(const std::vector<Vertex> &triangles)
{
	float highest = CORNER_Y;
	for (const Vertex &vertex : triangles)
		highest = std::min(highest, vertex.position.y);
	return CORNER_Y - highest;
}

bool near(float value, float expected, float tolerance)
{
	return std::abs(value - expected) <= tolerance * std::abs(expected);
}

void lash_size_scales_the_lashes()
{
	const FaceMesh face = straight_on_face();
	Look standard;
	standard.softness = 0; // the smallest fringe, so sizes are mostly the lashes themselves
	check(standard.lash_length_scale == 1 && standard.lash_thickness_scale == 1,
	      "a new look has the standard lash");

	const std::vector<Vertex> lashes = right_eye_lashes(face, standard);
	check(!lashes.empty(), "the made-up face has lashes");

	Look longer = standard;
	longer.lash_length_scale = 2;
	const std::vector<Vertex> long_lashes = right_eye_lashes(face, longer);
	check(long_lashes.size() == lashes.size(), "longer lashes are the same number of triangles");
	check(near(area(long_lashes), 2 * area(lashes), 0.05f), "twice the length covers twice the area");
	// The lashes stand on a lid arching 1200 pixels above the corners, so their reach above
	// the corners grows by the lashes' own height, not double.
	check(reach(long_lashes) > reach(lashes) + 0.1f * EYE_WIDTH, "longer lashes reach higher");

	Look thicker = standard;
	thicker.lash_thickness_scale = 2;
	const std::vector<Vertex> thick_lashes = right_eye_lashes(face, thicker);
	check(near(area(thick_lashes), 2 * area(lashes), 0.05f), "twice the thickness covers twice the area");
	check(near(reach(thick_lashes), reach(lashes), 0.01f), "thicker lashes are no longer");

	Look smaller = standard;
	smaller.lash_length_scale = 0.5f;
	smaller.lash_thickness_scale = 0.5f;
	check(near(area(right_eye_lashes(face, smaller)), area(lashes) / 4, 0.1f),
	      "half the length and thickness covers a quarter of the area");
}

// `point` turned by `degrees` about `center`.
Point turned(Point point, Point center, float degrees)
{
	float angle = degrees * 3.14159265f / 180, cos = std::cos(angle), sin = std::sin(angle);
	float x = point.x - center.x, y = point.y - center.y;
	return {center.x + x * cos - y * sin, center.y + x * sin + y * cos};
}

// The liner goes by the face's own directions, never the image's: a face lying on its side or
// upside down in the frame gets the same liner, turned with it.
void a_turned_face_gets_the_same_liner_turned()
{
	const FaceMesh face = straight_on_face();
	const Look look;
	const std::vector<Vertex> upright = eyeliner_triangles(face, look);
	const Point center{10000, 5000};
	for (float degrees : {45.0f, 90.0f, 135.0f, 180.0f, 225.0f, 270.0f}) {
		FaceMesh turned_face;
		for (size_t i = 0; i < face.size(); i++)
			turned_face[i] = turned(face[i], center, degrees);
		const std::vector<Vertex> triangles = eyeliner_triangles(turned_face, look);

		bool same = triangles.size() == upright.size();
		for (size_t i = 0; same && i < triangles.size(); i++) {
			Point expected = turned(upright[i].position, center, degrees);
			Point position = triangles[i].position;
			float miss = std::hypot(position.x - expected.x, position.y - expected.y);
			// Half a pixel on an eye 4000 pixels wide: only float rounding.
			same = miss < 0.5f && std::abs(triangles[i].alpha - upright[i].alpha) < 1e-3f;
		}
		char what[80];
		std::snprintf(what, sizeof(what), "a face turned %.0f degrees gets the same liner, turned", degrees);
		check(same, what);
	}
}

// The made-up face's upper lid arches this high above the corners at its middle.
constexpr float LID_ARCH = 1200;
constexpr float FACE_MIDDLE = 10000;

// straight_on_face() with whole lower lids, `lower_arch` below the corners at their middle
// (negative: above them, for a closing eye), and an iris of `iris_radius` in each eye, its
// center `iris_rise` above the corners.
FaceMesh face_with_irises(float lower_arch, float iris_radius = 1000, float iris_rise = 300)
{
	FaceMesh face = straight_on_face();
	constexpr std::array<int, 9> right_lower{133, 155, 154, 153, 145, 144, 163, 7, 33};
	constexpr std::array<int, 9> left_lower{362, 382, 381, 380, 374, 373, 390, 249, 263};
	constexpr float inner_corner_gap = 1000;
	for (size_t i = 0; i < right_lower.size(); i++) {
		float t = float(i) / (right_lower.size() - 1);
		float out = inner_corner_gap + EYE_WIDTH * t, down = lower_arch * std::sin(3.14159265f * t);
		face[right_lower[i]] = {FACE_MIDDLE - out, CORNER_Y + down};
		face[left_lower[i]] = {FACE_MIDDLE + out, CORNER_Y + down};
	}
	// Center, then the edge toward the image's right, top, left and bottom.
	for (auto [first, side] : {std::pair{468, -1.0f}, std::pair{473, 1.0f}}) {
		Point center{FACE_MIDDLE + side * (inner_corner_gap + EYE_WIDTH / 2), CORNER_Y - iris_rise};
		face[first] = center;
		face[first + 1] = {center.x + iris_radius, center.y};
		face[first + 2] = {center.x, center.y - iris_radius};
		face[first + 3] = {center.x - iris_radius, center.y};
		face[first + 4] = {center.x, center.y + iris_radius};
	}
	return face;
}

Look eye_color_look()
{
	Look look;
	look.eye_color = true;
	look.eye_color_intensity = 1;
	return look;
}

float strongest_tint(const std::vector<IrisVertex> &vertices)
{
	float strongest = 0;
	for (const IrisVertex &vertex : vertices)
		strongest = std::max(strongest, vertex.tint);
	return strongest;
}

// Like the liner, the colored contacts go by the face's own directions.
void a_turned_face_gets_the_same_irises_turned()
{
	const FaceMesh face = face_with_irises(600);
	Look look = eye_color_look();
	look.eye_glow = 0.5f;
	const std::vector<IrisVertex> upright = iris_triangles(face, look);
	const Point center{FACE_MIDDLE, CORNER_Y};
	for (float degrees : {30.0f, 90.0f, 180.0f, 250.0f}) {
		FaceMesh turned_face;
		for (size_t i = 0; i < face.size(); i++)
			turned_face[i] = turned(face[i], center, degrees);
		const std::vector<IrisVertex> vertices = iris_triangles(turned_face, look);

		bool same = !upright.empty() && vertices.size() == upright.size();
		for (size_t i = 0; same && i < vertices.size(); i++) {
			Point expected = turned(upright[i].position, center, degrees);
			same = std::hypot(vertices[i].position.x - expected.x, vertices[i].position.y - expected.y) <
				       0.5f &&
			       std::abs(vertices[i].tint - upright[i].tint) < 1e-3f &&
			       std::abs(vertices[i].glow - upright[i].glow) < 1e-3f;
		}
		char what[80];
		std::snprintf(what, sizeof(what), "a face turned %.0f degrees gets the same irises, turned", degrees);
		check(same, what);
	}
}

void eye_color_off_draws_nothing()
{
	const FaceMesh face = face_with_irises(600);
	Look look = eye_color_look();
	check(!iris_triangles(face, look).empty(), "eye color on tints the irises");
	look.eye_color = false;
	check(iris_triangles(face, look).empty(), "eye color off draws nothing");
	// And it leaves the liner as it was.
	check(eyeliner_triangles(face, look).size() == eyeliner_triangles(face, eye_color_look()).size(),
	      "eye color doesn't change the liner");
}

// The iris is bigger than the eye's opening (its top is under the upper lid and its bottom
// under the lower one, as in a real eye), so the tint has to stop at the lids.
void the_tint_stays_between_the_lids()
{
	const FaceMesh face = face_with_irises(600);
	const std::vector<IrisVertex> vertices = iris_triangles(face, eye_color_look());
	bool between_the_lids = true, inside_the_iris = true;
	float highest = CORNER_Y;
	for (const IrisVertex &vertex : vertices) {
		if (vertex.tint <= 0)
			continue;
		// Where along its eye, from the inner corner (0) to the outer corner (1).
		float t = (std::abs(vertex.position.x - FACE_MIDDLE) - 1000) / EYE_WIDTH;
		float upper = CORNER_Y - LID_ARCH * std::sin(3.14159265f * t);
		float lower = CORNER_Y + 600 * std::sin(3.14159265f * t);
		// The lids are smoothed curves through the points, which runs a few pixels off a sine.
		constexpr float tolerance = 20;
		between_the_lids &= vertex.position.y >= upper - tolerance && vertex.position.y <= lower + tolerance;
		inside_the_iris &= std::hypot(vertex.iris.x, vertex.iris.y) <= 1.001f;
		highest = std::min(highest, vertex.position.y);
	}
	check(between_the_lids, "the tint stays between the lids");
	check(inside_the_iris, "without glow, the mesh stays inside the iris");
	// The upper lid's middle is 1200 above the corners and the iris's top 1300: the tint reaches
	// up to the lid (less the 3% of the eye's width it fades in over), not to some smaller circle.
	check(CORNER_Y - highest > LID_ARCH - 0.04f * EYE_WIDTH, "the tint reaches up to the lid");
	check(strongest_tint(vertices) > 0.99f, "inside the lids, the tint is at full strength");
}

// A blink: the tint fades out as the eye closes, since a closed eye shows no iris.
void the_tint_fades_as_the_eye_closes()
{
	// Openness is the lids' gap at the middle over the eye's width: LID_ARCH + lower_arch.
	auto gap_for = [](float openness) {
		return openness * EYE_WIDTH - LID_ARCH;
	};
	// A small iris, centered in the opening, so it's never the lids cutting it off.
	auto tint_at = [&](float openness) {
		float lower = gap_for(openness);
		return strongest_tint(
			iris_triangles(face_with_irises(lower, 30, (LID_ARCH - lower) / 2), eye_color_look()));
	};
	check(tint_at(0.3f) > 0.99f, "an open eye is fully tinted");
	float half_closed = tint_at(0.055f);
	check(half_closed > 0.05f && half_closed < 0.95f, "a closing eye's tint is fading");
	check(tint_at(0.02f) == 0, "a closed eye isn't tinted");
}

void glow_reaches_just_past_the_iris()
{
	const FaceMesh face = face_with_irises(600);
	Look look = eye_color_look();
	for (const IrisVertex &vertex : iris_triangles(face, look))
		if (vertex.glow != 0) {
			check(false, "no glow unless it's asked for");
			break;
		}

	look.eye_glow = 1;
	float farthest = 0, highest = CORNER_Y;
	for (const IrisVertex &vertex : iris_triangles(face, look)) {
		if (vertex.glow <= 0)
			continue;
		farthest = std::max(farthest, std::hypot(vertex.iris.x, vertex.iris.y));
		highest = std::min(highest, vertex.position.y);
	}
	check(farthest > 1.2f && farthest < 2.0f, "the glow reaches a little past the iris");
	// It may light the lid's edge, but not climb the lid.
	check(CORNER_Y - highest < LID_ARCH + 0.15f * EYE_WIDTH, "the glow stays near the lid line");
}

// The right eye's liner (no lashes): the first half of the triangles, as the face is the same
// on both sides.
std::vector<Vertex> right_eye_liner(const FaceMesh &face, Look look)
{
	look.lashes = false;
	std::vector<Vertex> both = eyeliner_triangles(face, look);
	return {both.begin(), both.begin() + both.size() / 2};
}

// How far the liner reaches above the lid's middle, which arches LID_ARCH above the corners.
float thickness_at_middle(const std::vector<Vertex> &triangles)
{
	constexpr float lid_middle_x = 10000 - 1000 - EYE_WIDTH / 2; // the right eye's middle
	float highest = CORNER_Y;
	for (const Vertex &vertex : triangles)
		if (std::abs(vertex.position.x - lid_middle_x) < 0.02f * EYE_WIDTH && vertex.alpha > 0.5f)
			highest = std::min(highest, vertex.position.y);
	return CORNER_Y - LID_ARCH - highest;
}

// How opaque the liner is at the wing's middle with the filter's default 85% opacity, blending
// the strokes drawn there over each other the way the GPU does.
float wing_coverage(const std::vector<Vertex> &triangles, const Look &look)
{
	constexpr float opacity = 0.85f;
	// The wing's middle: past the outer corner, up at the wing's angle. The right eye's outer
	// corner is the one further from the face's middle.
	const Point corner{10000 - 1000 - EYE_WIDTH, CORNER_Y};
	const float angle = look.wing_lift_degrees * 3.14159265f / 180;
	const float half = look.wing_length * EYE_WIDTH / 2;
	const Point spot{corner.x - half * std::cos(angle), corner.y - half * std::sin(angle)};
	float clear = 1; // how much of what's beneath still shows
	for (size_t i = 0; i + 2 < triangles.size(); i += 3) {
		const Vertex &a = triangles[i], &b = triangles[i + 1], &c = triangles[i + 2];
		float area = (b.position.x - a.position.x) * (c.position.y - a.position.y) -
			     (c.position.x - a.position.x) * (b.position.y - a.position.y);
		if (std::abs(area) < 1e-6f)
			continue;
		float wa = ((b.position.x - spot.x) * (c.position.y - spot.y) -
			    (c.position.x - spot.x) * (b.position.y - spot.y)) /
			   area;
		float wb = ((c.position.x - spot.x) * (a.position.y - spot.y) -
			    (a.position.x - spot.x) * (c.position.y - spot.y)) /
			   area;
		float wc = 1 - wa - wb;
		if (wa < 0 || wb < 0 || wc < 0)
			continue;
		clear *= 1 - (wa * a.alpha + wb * b.alpha + wc * c.alpha) * opacity;
	}
	return 1 - clear;
}

void glasses_mode_draws_a_thicker_liner_and_darker_wing()
{
	const FaceMesh face = straight_on_face();
	Look plain;
	plain.softness = 0;
	Look glasses = plain;
	glasses.glasses = true;

	check(lid_snapping_for(plain), "lid snapping is on without glasses mode");
	check(!lid_snapping_for(glasses), "glasses mode turns lid snapping off");

	const Look drawn = look_for_glasses(glasses);
	check(drawn.outer_thickness > 1.3f * plain.outer_thickness &&
		      drawn.outer_thickness < 1.5f * plain.outer_thickness,
	      "glasses mode draws the outer corner 1.3 to 1.5 times as thick");
	check(near(drawn.inner_thickness / plain.inner_thickness, drawn.outer_thickness / plain.outer_thickness,
		   0.001f),
	      "glasses mode thickens the inner corner by the same amount");
	check(near(look_for_glasses(plain).outer_thickness, plain.outer_thickness, 0.0f),
	      "without glasses mode the look is drawn as chosen");

	const float plain_thickness = thickness_at_middle(right_eye_liner(face, plain));
	const float glasses_thickness = thickness_at_middle(right_eye_liner(face, glasses));
	check(plain_thickness > 0, "the made-up face has a liner");
	check(glasses_thickness > 1.2f * plain_thickness, "glasses mode's liner is thicker on the lid");

	const float plain_wing = wing_coverage(right_eye_liner(face, plain), plain);
	const float glasses_wing = wing_coverage(right_eye_liner(face, glasses), glasses);
	check(near(plain_wing, 0.85f, 0.01f), "without glasses mode the wing is as opaque as the liner");
	check(glasses_wing > plain_wing + 0.05f && glasses_wing < 1, "glasses mode's wing is more opaque");
}

// Closed eyes and blinks: real liner and lashes don't go anywhere, so neither do the drawn ones.
// The liner stays on at full strength, and the lashes fold down over the cheek instead of
// standing up off the lid.
void a_closed_eye_keeps_its_liner_and_lashes()
{
	FaceMesh face = straight_on_face();
	Look look;
	look.softness = 0;
	const float lid_middle = face[159].y; // the upper lid's middle, LID_ARCH above the corners
	const std::vector<Vertex> open_lashes = right_eye_lashes(face, look);
	// The lower lids come up to just below the upper lids' middles: about 1% of the eye's width
	// apart, as on a closed eye.
	face[145].y = lid_middle + 0.01f * EYE_WIDTH;
	face[374].y = face[386].y + 0.01f * EYE_WIDTH;

	look.lashes = false;
	const std::vector<Vertex> liner = eyeliner_triangles(face, look);
	float strongest = 0;
	for (const Vertex &vertex : liner)
		strongest = std::max(strongest, vertex.alpha);
	check(!liner.empty() && strongest > 0.99f, "a closed eye keeps its liner at full strength");

	look.lashes = true;
	const std::vector<Vertex> closed_lashes = right_eye_lashes(face, look);
	check(closed_lashes.size() == open_lashes.size(), "a closed eye keeps all its lashes");
	// The outer lashes' roots are near the corner, well below the lid's middle, so even open
	// lashes reach below it; folded ones reach much further down.
	auto lowest = [](const std::vector<Vertex> &vertices) {
		float y = -INFINITY;
		for (const Vertex &vertex : vertices)
			y = std::max(y, vertex.position.y);
		return y;
	};
	check(lowest(closed_lashes) > lowest(open_lashes) + 0.1f * EYE_WIDTH,
	      "a closed eye's lashes hang down below the lid");
	check(reach(closed_lashes) < reach(open_lashes) - 0.05f * EYE_WIDTH,
	      "a closed eye's lashes don't stand up off the lid");
}

} // namespace

int main()
{
	lash_size_scales_the_lashes();
	a_turned_face_gets_the_same_liner_turned();
	eye_color_off_draws_nothing();
	a_turned_face_gets_the_same_irises_turned();
	the_tint_stays_between_the_lids();
	the_tint_fades_as_the_eye_closes();
	glow_reaches_just_past_the_iris();
	glasses_mode_draws_a_thicker_liner_and_darker_wing();
	a_closed_eye_keeps_its_liner_and_lashes();
	if (failures == 0)
		std::printf("All shape checks passed.\n");
	return failures == 0 ? 0 : 1;
}
