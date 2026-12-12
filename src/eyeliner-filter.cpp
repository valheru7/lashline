// The OBS filter.
//
// Face tracking takes a few milliseconds and the frame has to come back from the GPU first, so
// a frame's face points are only ready a couple of frames after the frame itself. Drawing the
// liner from those late points onto the current frame left it behind whenever the head moved
// (during a turn, on the bridge of the nose). So the filter holds the video back instead:
//
//   1. Each new frame is copied into a small ring of textures, and a downscaled copy is read
//      back (one frame later, so the GPU is never waited on) and handed to the tracker thread.
//   2. What OBS shows is the frame from DISPLAY_DELAY frames ago (a frame or two more on a
//      computer where tracking falls behind), with the liner drawn from that same frame's face
//      points.
//
// The video runs those frames late, the way OBS's own Render Delay filter delays it, and OBS's
// render thread never waits on the GPU or on the tracker.

#include "eyeliner-shape.hpp"
#include "face-tracker.hpp"
#include "video-gap.hpp"

#include <obs-module.h>
#include <plugin-support.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

using namespace eyeliner;

namespace {

// Frames between capturing a frame and showing it. The face points are read back one frame
// after capture and tracked in a few milliseconds, so they're ready by the frame after that.
constexpr uint64_t DISPLAY_DELAY = 2;
// On a slower computer the points aren't always ready in time, and a frame drawn with the
// frame before's points sits a frame behind the face. When that happens on every other frame,
// the liner flips between two places and jitters even on a still face (seen on a Mac with eye
// color on, which adds GPU work). So when more than LATE_LIMIT of the last LATE_WINDOW frames
// were drawn with older points, the video is held back one more frame, up to MAX_DISPLAY_DELAY.
constexpr uint64_t MAX_DISPLAY_DELAY = 4;
constexpr int LATE_WINDOW = 60;
constexpr int LATE_LIMIT = 6;
// Frames kept: the ones waiting to be shown, plus the one being captured.
constexpr size_t FRAME_SLOTS = MAX_DISPLAY_DELAY + 2;
// Results kept, so a slightly late lookup still finds its frame.
constexpr size_t RESULT_HISTORY = 8;
// Frames the tracker may have queued; it normally keeps up, and this caps memory if it can't.
// A frame dropped here is drawn with the frame before's points. The tracker's smoothing goes by
// each frame's own time, so it copes with the gap.
constexpr size_t MAX_QUEUED_FRAMES = 3;
// The tracker sees the frame at most this wide. A face filling a third of a 1080p webcam
// frame is still ~200 pixels across, plenty for the 256x256 landmark model.
constexpr uint32_t MAX_CAPTURE_WIDTH = 960;
// Both eyes with lashes come to about 7,600 vertices (OBS draws one face); room to spare.
constexpr uint32_t VERTEX_CAPACITY = 12288;
// Both irises with glow come to about 2,700.
constexpr uint32_t IRIS_VERTEX_CAPACITY = 4096;

constexpr const char *SETTING_COLOR = "color";
constexpr const char *SETTING_OPACITY = "opacity";
constexpr const char *SETTING_THICKNESS = "thickness";
constexpr const char *SETTING_WING_LENGTH = "wing_length";
constexpr const char *SETTING_WING_ANGLE = "wing_angle";
constexpr const char *SETTING_SOFTNESS = "softness";
constexpr const char *SETTING_LASHES = "lashes";
constexpr const char *SETTING_LASH_LENGTH = "lash_length";
constexpr const char *SETTING_LASH_THICKNESS = "lash_thickness";
constexpr const char *SETTING_EYE_COLOR = "eye_color";
constexpr const char *SETTING_EYE_COLOR_TINT = "eye_color_tint";
constexpr const char *SETTING_EYE_COLOR_INTENSITY = "eye_color_intensity";
constexpr const char *SETTING_EYE_GLOW = "eye_glow";
constexpr const char *SETTING_GLASSES = "glasses";

// A face's points and visibility, with the size of the frame they were found in.
struct FaceInFrame {
	TrackedFace face;
	uint32_t frame_width;
	uint32_t frame_height;
};

// What the tracker found in one frame. `frame_id` 0 means no frame has been tracked yet.
struct TrackingResult {
	uint64_t frame_id = 0;
	std::optional<FaceInFrame> face;
};

// Runs the face tracker on its own thread, one frame at a time, in the order they arrive.
class TrackerThread {
public:
	TrackerThread() : thread([this] { run(); }) {}

	~TrackerThread()
	{
		{
			std::lock_guard lock(mutex);
			stopping = true;
		}
		wake.notify_one();
		thread.join();
	}

	// `video_time` is OBS's time for the frame, in nanoseconds.
	void submit(uint64_t frame_id, uint64_t video_time, const uint8_t *pixels, uint32_t linesize, uint32_t width,
		    uint32_t height)
	{
		Frame frame{frame_id, video_time / 1e9, width, height,
			    std::vector<uint8_t>(size_t(width) * height * 4)};
		for (uint32_t row = 0; row < height; row++)
			std::copy_n(pixels + size_t(row) * linesize, width * 4, &frame.pixels[size_t(row) * width * 4]);
		{
			std::lock_guard lock(mutex);
			if (queue.size() == MAX_QUEUED_FRAMES)
				queue.pop_front();
			queue.push_back(std::move(frame));
		}
		wake.notify_one();
	}

	// Takes effect from the next frame tracked.
	void set_lid_snapping(bool enabled) { lid_snapping = enabled; }

	// Starts over from `first_frame_id` after a break in the video: frames before it that are
	// still queued are dropped and their results forgotten, so the liner isn't drawn where the
	// face was before the break, and the tracker forgets the face (its smoothing and fade) before
	// the next frame, so the face is found afresh and fades in.
	void restart(uint64_t first_frame_id)
	{
		std::lock_guard lock(mutex);
		queue.clear();
		results.fill(TrackingResult{});
		oldest_frame_id = first_frame_id;
		reset_pending = true;
	}

	// The result for `frame_id`, or if that frame wasn't tracked, for the newest frame before it.
	TrackingResult result_for(uint64_t frame_id)
	{
		std::lock_guard lock(mutex);
		TrackingResult best;
		for (const TrackingResult &result : results)
			if (result.frame_id <= frame_id && result.frame_id > best.frame_id)
				best = result;
		return best;
	}

private:
	struct Frame {
		uint64_t id;
		double time; // seconds
		uint32_t width;
		uint32_t height;
		std::vector<uint8_t> pixels;
	};

	void run()
	{
		std::unique_ptr<FaceTracker> tracker = load_tracker();
		while (true) {
			Frame frame;
			bool reset = false;
			{
				std::unique_lock lock(mutex);
				wake.wait(lock, [this] { return stopping || !queue.empty(); });
				if (stopping)
					return;
				frame = std::move(queue.front());
				queue.pop_front();
				reset = std::exchange(reset_pending, false);
			}
			if (!tracker)
				continue;
			// The tracker is only used on this thread, so restart() leaves the reset to it.
			if (reset)
				tracker->reset();

			std::vector<TrackedFace> faces;
			try {
				tracker->set_lid_snapping(lid_snapping);
				faces = tracker->track_faces({frame.pixels.data(), int(frame.width), int(frame.height),
							      int(frame.width * 4)},
							     1, frame.time);
			} catch (const Ort::Exception &error) {
				obs_log(LOG_ERROR, "Face tracking failed: %s", error.what());
			}
			std::lock_guard lock(mutex);
			// A frame from before a restart that was already being tracked when it came.
			if (frame.id < oldest_frame_id)
				continue;
			TrackingResult &slot = results[frame.id % RESULT_HISTORY];
			slot.frame_id = frame.id;
			slot.face = faces.empty()
					    ? std::nullopt
					    : std::optional(FaceInFrame{faces.front(), frame.width, frame.height});
		}
	}

	static std::unique_ptr<FaceTracker> load_tracker()
	{
		std::string library = module_file(std::string("onnxruntime/") + ONNXRUNTIME_LIBRARY_NAME);
		std::string detector = module_file("models/face_detector.onnx");
		std::string landmarker = module_file("models/face_landmarks_detector.onnx");
		if (library.empty() || detector.empty() || landmarker.empty()) {
			obs_log(LOG_ERROR, "The plugin's data files are missing; reinstall it");
			return nullptr;
		}
		std::string error = load_onnx_runtime(library);
		if (!error.empty()) {
			obs_log(LOG_ERROR, "%s", error.c_str());
			return nullptr;
		}
		try {
			return std::make_unique<FaceTracker>(detector, landmarker);
		} catch (const Ort::Exception &exception) {
			obs_log(LOG_ERROR, "Couldn't load the face models: %s", exception.what());
			return nullptr;
		}
	}

	static std::string module_file(const std::string &name)
	{
		char *path = obs_module_file(name.c_str());
		std::string result = path ? path : "";
		bfree(path);
		return result;
	}

	std::mutex mutex;
	std::condition_variable wake;
	bool stopping = false;
	std::atomic<bool> lid_snapping = true;
	std::deque<Frame> queue;
	std::array<TrackingResult, RESULT_HISTORY> results;
	uint64_t oldest_frame_id = 0; // results for frames before this are thrown away (see restart())
	bool reset_pending = false;   // the tracker forgets its faces before the next frame
	std::thread thread;           // last, so it starts after everything it uses exists
};

struct Settings {
	Look look;
	vec4 color;     // RGB from the color picker, A from the opacity slider
	vec4 eye_color; // RGB from the eye color picker; A is unused
};

// OBS stores colors as 0xAABBGGRR.
void set_color(vec4 *color, uint32_t value, float alpha)
{
	vec4_set(color, (value & 0xff) / 255.0f, ((value >> 8) & 0xff) / 255.0f, ((value >> 16) & 0xff) / 255.0f,
		 alpha);
}

Settings read_settings(obs_data_t *data)
{
	Settings settings;
	settings.look.outer_thickness = float(obs_data_get_double(data, SETTING_THICKNESS)) / 100;
	settings.look.wing_length = float(obs_data_get_double(data, SETTING_WING_LENGTH)) / 100;
	settings.look.wing_lift_degrees = float(obs_data_get_double(data, SETTING_WING_ANGLE));
	settings.look.softness = float(obs_data_get_double(data, SETTING_SOFTNESS)) / 100;
	settings.look.lashes = obs_data_get_bool(data, SETTING_LASHES);
	settings.look.lash_length_scale = float(obs_data_get_int(data, SETTING_LASH_LENGTH)) / 100;
	settings.look.lash_thickness_scale = float(obs_data_get_int(data, SETTING_LASH_THICKNESS)) / 100;
	settings.look.eye_color = obs_data_get_bool(data, SETTING_EYE_COLOR);
	settings.look.eye_color_intensity = float(obs_data_get_int(data, SETTING_EYE_COLOR_INTENSITY)) / 100;
	settings.look.eye_glow = float(obs_data_get_int(data, SETTING_EYE_GLOW)) / 100;
	settings.look.glasses = obs_data_get_bool(data, SETTING_GLASSES);
	float opacity = float(obs_data_get_int(data, SETTING_OPACITY)) / 100;
	set_color(&settings.color, uint32_t(obs_data_get_int(data, SETTING_COLOR)), opacity);
	set_color(&settings.eye_color, uint32_t(obs_data_get_int(data, SETTING_EYE_COLOR_TINT)), 1.0f);
	return settings;
}

// One captured frame, waiting to be shown.
struct FrameSlot {
	gs_texrender_t *texture = nullptr;
	uint64_t frame_id = 0;
	uint64_t video_time = 0; // OBS's time for the frame, in nanoseconds
};

class EyelinerFilter {
public:
	EyelinerFilter(obs_source_t *context, obs_data_t *data) : context(context)
	{
		update(data);
		char *path = obs_module_file("effects/iris.effect");
		obs_enter_graphics();
		iris_effect = path ? gs_effect_create_from_file(path, nullptr) : nullptr;
		obs_leave_graphics();
		bfree(path);
		if (!iris_effect)
			obs_log(LOG_ERROR, "Couldn't load the eye color effect; reinstall the plugin");
	}

	~EyelinerFilter()
	{
		obs_enter_graphics();
		for (FrameSlot &slot : slots)
			gs_texrender_destroy(slot.texture);
		gs_texrender_destroy(capture);
		gs_stagesurface_destroy(stage);
		gs_vertexbuffer_destroy(vertices);
		gs_vertexbuffer_destroy(iris_vertices);
		gs_effect_destroy(iris_effect);
		obs_leave_graphics();
	}

	void update(obs_data_t *data)
	{
		std::lock_guard lock(settings_mutex);
		settings = read_settings(data);
		tracker.set_lid_snapping(lid_snapping_for(settings.look));
	}

	void render()
	{
		obs_source_t *target = obs_filter_get_target(context);
		uint32_t width = target ? obs_source_get_base_width(target) : 0;
		uint32_t height = target ? obs_source_get_base_height(target) : 0;
		if (width == 0 || height == 0) {
			obs_source_skip_video_filter(context);
			return;
		}

		// OBS can render a source more than once per frame (preview, projectors); capture once.
		uint64_t video_time = obs_get_video_frame_time();
		const bool new_frame = video_time != last_video_time;
		if (new_frame) {
			if (video_had_break(last_video_time, video_time, video_output_get_frame_time(obs_get_video())))
				start_over();
			last_video_time = video_time;
			capture_frame(target, width, height, video_time);
		}

		uint64_t shown_id = latest_frame_id > display_delay ? latest_frame_id - display_delay : 1;
		// Just started (or started over): nothing that old yet, so the oldest frame there is. Not
		// the newest, or the video would step back a frame once the older ones were there.
		while (slots[shown_id % FRAME_SLOTS].frame_id != shown_id && shown_id < latest_frame_id)
			shown_id++;
		const FrameSlot *shown = &slots[shown_id % FRAME_SLOTS];
		gs_texture_t *texture = gs_texrender_get_texture(shown->texture);
		if (!texture) {
			obs_source_skip_video_filter(context);
			return;
		}

		draw_texture(texture, width, height);
		TrackingResult result = tracker.result_for(shown->frame_id);
		if (new_frame)
			keep_up_with_tracker(shown->frame_id, result.frame_id);
		if (!result.face)
			return;

		Settings current;
		{
			std::lock_guard lock(settings_mutex);
			current = settings;
		}
		// A face that's just been found or lost fades in or out (see TrackedFace::visibility).
		const float visibility = result.face->face.visibility;
		current.color.w *= visibility;
		// The tracker saw a downscaled frame; bring its points up to the source's size.
		FaceMesh points = result.face->face.points;
		float scale_x = float(width) / result.face->frame_width;
		float scale_y = float(height) / result.face->frame_height;
		for (Point &point : points) {
			point.x *= scale_x;
			point.y *= scale_y;
		}
		// The irises first, so the liner draws over any glow on the lid.
		draw_irises(points, current, visibility, texture, width, height);
		draw_liner(points, current);
	}

private:
	// After a break in the video (the filter was off, or its source hidden or in a scene that
	// wasn't showing), the frames held back are from before it. Showing them would flash the
	// old picture with the liner where the face was then, so they're forgotten and the filter
	// runs as if just added: the newest frame is shown until older ones are captured again.
	void start_over()
	{
		for (FrameSlot &slot : slots)
			slot.frame_id = 0;
		stage_frame_id = 0; // its read-back copy is from before the break too
		tracker.restart(latest_frame_id + 1);
		// How late the tracker was before the break says little about now (the computer may be
		// busy with other things), so the hold-back starts from the beginning too.
		display_delay = DISPLAY_DELAY;
		frames_counted = 0;
		late_frames = 0;
		first_window = true;
	}

	// Counts the frames drawn with an older frame's points (see LATE_LIMIT) and holds the video
	// back one more frame when there are too many.
	void keep_up_with_tracker(uint64_t shown_id, uint64_t tracked_id)
	{
		// Before the first result there's nothing to be late with.
		if (tracked_id == 0)
			return;
		if (tracked_id != shown_id)
			late_frames++;
		if (++frames_counted < LATE_WINDOW)
			return;

		// The models' first runs are slow and frames queued meanwhile are dropped, so the first
		// window after tracking starts says nothing about keeping up and is left out.
		if (late_frames > LATE_LIMIT && display_delay < MAX_DISPLAY_DELAY && !first_window) {
			display_delay++;
			obs_log(LOG_INFO,
				"Face tracking was late on %d of the last %d frames; now showing video %d frames late",
				late_frames, LATE_WINDOW, int(display_delay));
		}
		first_window = false;
		frames_counted = 0;
		late_frames = 0;
	}

	// Copies the frame beneath this filter into the next slot and starts the tracker's copy.
	void capture_frame(obs_source_t *target, uint32_t width, uint32_t height, uint64_t video_time)
	{
		latest_frame_id++;
		FrameSlot &slot = slots[latest_frame_id % FRAME_SLOTS];
		if (!slot.texture)
			slot.texture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
		gs_texrender_reset(slot.texture);

		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		if (gs_texrender_begin_with_color_space(slot.texture, width, height, GS_CS_SRGB)) {
			vec4 clear_color;
			vec4_zero(&clear_color);
			gs_clear(GS_CLEAR_COLOR, &clear_color, 0.0f, 0);
			gs_ortho(0.0f, float(width), 0.0f, float(height), -100.0f, 100.0f);
			// The same way OBS's own GPU delay filter renders what's beneath it.
			obs_source_t *parent = obs_filter_get_parent(context);
			uint32_t parent_flags = obs_source_get_output_flags(target);
			bool custom_draw = (parent_flags & OBS_SOURCE_CUSTOM_DRAW) != 0;
			bool async = (parent_flags & OBS_SOURCE_ASYNC) != 0;
			if (target == parent && !custom_draw && !async)
				obs_source_default_render(target);
			else
				obs_source_video_render(target);
			gs_texrender_end(slot.texture);
		}
		gs_blend_state_pop();
		slot.frame_id = latest_frame_id;
		slot.video_time = video_time;

		send_to_tracker(slot, width, height);
	}

	// Reads back last frame's downscaled copy for the tracker, then starts this frame's.
	void send_to_tracker(const FrameSlot &slot, uint32_t width, uint32_t height)
	{
		if (stage_frame_id != 0) {
			uint8_t *pixels;
			uint32_t linesize;
			if (gs_stagesurface_map(stage, &pixels, &linesize)) {
				tracker.submit(stage_frame_id, stage_video_time, pixels, linesize,
					       gs_stagesurface_get_width(stage), gs_stagesurface_get_height(stage));
				gs_stagesurface_unmap(stage);
			}
			stage_frame_id = 0;
		}

		gs_texture_t *texture = gs_texrender_get_texture(slot.texture);
		if (!texture)
			return;
		uint32_t capture_width = std::min(width, MAX_CAPTURE_WIDTH);
		uint32_t capture_height = std::max(1u, uint32_t(uint64_t(height) * capture_width / width));
		if (!capture)
			capture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
		if (!stage || gs_stagesurface_get_width(stage) != capture_width ||
		    gs_stagesurface_get_height(stage) != capture_height) {
			gs_stagesurface_destroy(stage);
			stage = gs_stagesurface_create(capture_width, capture_height, GS_RGBA);
		}

		gs_texrender_reset(capture);
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		if (gs_texrender_begin(capture, capture_width, capture_height)) {
			// The full-size frame into the smaller texture, which scales it down. The bytes are
			// copied as they are (no sRGB conversion): the face models expect ordinary RGB.
			gs_ortho(0.0f, float(width), 0.0f, float(height), -100.0f, 100.0f);
			const bool previous_srgb = gs_framebuffer_srgb_enabled();
			gs_enable_framebuffer_srgb(false);
			gs_effect_t *effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
			gs_effect_set_texture(gs_effect_get_param_by_name(effect, "image"), texture);
			while (gs_effect_loop(effect, "Draw"))
				gs_draw_sprite(texture, 0, width, height);
			gs_enable_framebuffer_srgb(previous_srgb);
			gs_texrender_end(capture);
			gs_stage_texture(stage, gs_texrender_get_texture(capture));
			stage_frame_id = slot.frame_id;
			stage_video_time = slot.video_time;
		}
		gs_blend_state_pop();
	}

	static void draw_texture(gs_texture_t *texture, uint32_t width, uint32_t height)
	{
		gs_effect_t *effect = obs_get_base_effect(OBS_EFFECT_DEFAULT);
		const bool previous_srgb = gs_framebuffer_srgb_enabled();
		gs_enable_framebuffer_srgb(true);
		gs_effect_set_texture_srgb(gs_effect_get_param_by_name(effect, "image"), texture);
		while (gs_effect_loop(effect, "Draw"))
			gs_draw_sprite(texture, 0, width, height);
		gs_enable_framebuffer_srgb(previous_srgb);
	}

	// The colored contacts: tints each iris, reading the colors from `frame` (the texture just
	// drawn), then screens the glow over it. See data/effects/iris.effect.
	void draw_irises(const FaceMesh &points, const Settings &current, float visibility, gs_texture_t *frame,
			 uint32_t width, uint32_t height)
	{
		if (!iris_effect)
			return;
		std::vector<IrisVertex> triangles = iris_triangles(points, current.look);
		uint32_t count = std::min(uint32_t(triangles.size()), IRIS_VERTEX_CAPACITY) / 3 * 3;
		if (count == 0)
			return;

		if (!iris_vertices)
			iris_vertices = create_iris_vertex_buffer();
		gs_vb_data *data = gs_vertexbuffer_get_data(iris_vertices);
		vec2 *iris = static_cast<vec2 *>(data->tvarray[0].array);
		vec2 *strength = static_cast<vec2 *>(data->tvarray[1].array);
		for (uint32_t i = 0; i < count; i++) {
			vec3_set(&data->points[i], triangles[i].position.x, triangles[i].position.y, 0);
			vec2_set(&iris[i], triangles[i].iris.x, triangles[i].iris.y);
			vec2_set(&strength[i], triangles[i].tint * visibility, triangles[i].glow * visibility);
		}
		gs_vertexbuffer_flush(iris_vertices);

		vec2 size;
		vec2_set(&size, float(width), float(height));
		// Read as stored (gamma space), like the liner's blending.
		gs_effect_set_texture(gs_effect_get_param_by_name(iris_effect, "image"), frame);
		gs_effect_set_vec2(gs_effect_get_param_by_name(iris_effect, "image_size"), &size);
		gs_effect_set_vec4(gs_effect_get_param_by_name(iris_effect, "iris_color"), &current.eye_color);

		const bool previous_srgb = gs_framebuffer_srgb_enabled();
		gs_enable_framebuffer_srgb(false);
		gs_blend_state_push();
		gs_enable_blending(true);
		gs_load_vertexbuffer(iris_vertices);
		gs_load_indexbuffer(nullptr);

		gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ZERO, GS_BLEND_ONE);
		while (gs_effect_loop(iris_effect, "Tint"))
			gs_draw(GS_TRIS, 0, count);
		if (current.look.eye_glow > 0) {
			// Screen: the light is added, scaled down by how bright the frame already is.
			gs_blend_function_separate(GS_BLEND_ONE, GS_BLEND_INVSRCCOLOR, GS_BLEND_ZERO, GS_BLEND_ONE);
			while (gs_effect_loop(iris_effect, "Glow"))
				gs_draw(GS_TRIS, 0, count);
		}

		gs_blend_state_pop();
		gs_enable_framebuffer_srgb(previous_srgb);
	}

	void draw_liner(const FaceMesh &points, const Settings &current)
	{
		std::vector<Vertex> triangles = eyeliner_triangles(points, current.look);
		uint32_t count = std::min(uint32_t(triangles.size()), VERTEX_CAPACITY) / 3 * 3;
		if (count == 0)
			return;

		if (!vertices)
			vertices = create_vertex_buffer();
		gs_vb_data *data = gs_vertexbuffer_get_data(vertices);
		for (uint32_t i = 0; i < count; i++) {
			vec3_set(&data->points[i], triangles[i].position.x, triangles[i].position.y, 0);
			// White, with the fade in alpha; the effect multiplies in the liner's color.
			uint32_t alpha = uint32_t(std::clamp(triangles[i].alpha, 0.0f, 1.0f) * 255 + 0.5f);
			data->colors[i] = (alpha << 24) | 0x00ffffff;
		}
		gs_vertexbuffer_flush(vertices);

		gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
		gs_effect_set_vec4(gs_effect_get_param_by_name(solid, "color"), &current.color);

		// Blend in gamma space, the way makeup filters (and the prototype) look.
		const bool previous_srgb = gs_framebuffer_srgb_enabled();
		gs_enable_framebuffer_srgb(false);
		gs_blend_state_push();
		gs_enable_blending(true);
		gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ZERO, GS_BLEND_ONE);

		gs_load_vertexbuffer(vertices);
		gs_load_indexbuffer(nullptr);
		while (gs_effect_loop(solid, "SolidColored"))
			gs_draw(GS_TRIS, 0, count);

		gs_blend_state_pop();
		gs_enable_framebuffer_srgb(previous_srgb);
	}

	// Each vertex has its position, its place in the iris and its tint and glow strengths.
	static gs_vertbuffer_t *create_iris_vertex_buffer()
	{
		gs_vb_data *data = gs_vbdata_create();
		data->num = IRIS_VERTEX_CAPACITY;
		data->points = static_cast<vec3 *>(bzalloc(sizeof(vec3) * IRIS_VERTEX_CAPACITY));
		data->num_tex = 2;
		data->tvarray = static_cast<gs_tvertarray *>(bzalloc(sizeof(gs_tvertarray) * 2));
		for (size_t i = 0; i < data->num_tex; i++) {
			data->tvarray[i].width = 2;
			data->tvarray[i].array = bzalloc(sizeof(vec2) * IRIS_VERTEX_CAPACITY);
		}
		return gs_vertexbuffer_create(data, GS_DYNAMIC);
	}

	static gs_vertbuffer_t *create_vertex_buffer()
	{
		gs_vb_data *data = gs_vbdata_create();
		data->num = VERTEX_CAPACITY;
		data->points = static_cast<vec3 *>(bzalloc(sizeof(vec3) * VERTEX_CAPACITY));
		data->colors = static_cast<uint32_t *>(bzalloc(sizeof(uint32_t) * VERTEX_CAPACITY));
		return gs_vertexbuffer_create(data, GS_DYNAMIC);
	}

	obs_source_t *context;
	TrackerThread tracker;
	std::mutex settings_mutex;
	Settings settings;

	// Used only on OBS's render thread.
	std::array<FrameSlot, FRAME_SLOTS> slots;
	uint64_t latest_frame_id = 0;
	uint64_t last_video_time = 0;
	uint64_t display_delay = DISPLAY_DELAY;
	int frames_counted = 0; // in the current LATE_WINDOW
	int late_frames = 0;
	bool first_window = true;
	gs_texrender_t *capture = nullptr;
	gs_stagesurf_t *stage = nullptr;
	uint64_t stage_frame_id = 0; // the frame waiting in `stage`, or 0
	uint64_t stage_video_time = 0;
	gs_vertbuffer_t *vertices = nullptr;
	gs_vertbuffer_t *iris_vertices = nullptr;
	gs_effect_t *iris_effect = nullptr;
};

const char *filter_name(void *)
{
	return obs_module_text("Lashline");
}

void *filter_create(obs_data_t *settings, obs_source_t *context)
{
	return new EyelinerFilter(context, settings);
}

void filter_destroy(void *data)
{
	delete static_cast<EyelinerFilter *>(data);
}

void filter_update(void *data, obs_data_t *settings)
{
	static_cast<EyelinerFilter *>(data)->update(settings);
}

void filter_render(void *data, gs_effect_t *)
{
	static_cast<EyelinerFilter *>(data)->render();
}

void filter_defaults(obs_data_t *settings)
{
	obs_data_set_default_int(settings, SETTING_COLOR, 0xff141012); // a soft black
	obs_data_set_default_int(settings, SETTING_OPACITY, 85);
	obs_data_set_default_double(settings, SETTING_THICKNESS, 8.0);
	obs_data_set_default_double(settings, SETTING_WING_LENGTH, 32.0);
	obs_data_set_default_double(settings, SETTING_WING_ANGLE, 22.0);
	obs_data_set_default_double(settings, SETTING_SOFTNESS, 1.2);
	obs_data_set_default_bool(settings, SETTING_LASHES, true);
	// Percent of the standard lash; scenes saved before these existed get the standard lash.
	obs_data_set_default_int(settings, SETTING_LASH_LENGTH, 100);
	obs_data_set_default_int(settings, SETTING_LASH_THICKNESS, 100);
	// Colored contacts are off unless asked for. The color is a clear blue (0xAABBGGRR).
	obs_data_set_default_bool(settings, SETTING_EYE_COLOR, false);
	obs_data_set_default_int(settings, SETTING_EYE_COLOR_TINT, 0xffd9904a);
	obs_data_set_default_int(settings, SETTING_EYE_COLOR_INTENSITY, 70);
	obs_data_set_default_int(settings, SETTING_EYE_GLOW, 0);
	obs_data_set_default_bool(settings, SETTING_GLASSES, false);
}

// The lash sliders do nothing with lashes off, so they're greyed out then.
bool lashes_modified(obs_properties_t *properties, obs_property_t *, obs_data_t *settings)
{
	bool lashes = obs_data_get_bool(settings, SETTING_LASHES);
	obs_property_set_enabled(obs_properties_get(properties, SETTING_LASH_LENGTH), lashes);
	obs_property_set_enabled(obs_properties_get(properties, SETTING_LASH_THICKNESS), lashes);
	return true; // redraw the properties
}

// Likewise the eye color's settings with eye color off.
bool eye_color_modified(obs_properties_t *properties, obs_property_t *, obs_data_t *settings)
{
	bool eye_color = obs_data_get_bool(settings, SETTING_EYE_COLOR);
	for (const char *name : {SETTING_EYE_COLOR_TINT, SETTING_EYE_COLOR_INTENSITY, SETTING_EYE_GLOW})
		obs_property_set_enabled(obs_properties_get(properties, name), eye_color);
	return true; // redraw the properties
}

obs_properties_t *filter_properties(void *)
{
	obs_properties_t *properties = obs_properties_create();
	obs_properties_add_color(properties, SETTING_COLOR, obs_module_text("Color"));
	obs_properties_add_int_slider(properties, SETTING_OPACITY, obs_module_text("Opacity"), 0, 100, 1);
	obs_properties_add_float_slider(properties, SETTING_THICKNESS, obs_module_text("Thickness"), 2.0, 20.0, 0.5);
	obs_properties_add_float_slider(properties, SETTING_WING_LENGTH, obs_module_text("WingLength"), 0.0, 60.0, 1.0);
	obs_properties_add_float_slider(properties, SETTING_WING_ANGLE, obs_module_text("WingAngle"), 0.0, 45.0, 1.0);
	obs_properties_add_float_slider(properties, SETTING_SOFTNESS, obs_module_text("Softness"), 0.0, 5.0, 0.1);
	obs_property_t *lashes = obs_properties_add_bool(properties, SETTING_LASHES, obs_module_text("Lashes"));
	obs_property_set_modified_callback(lashes, lashes_modified);
	obs_properties_add_int_slider(properties, SETTING_LASH_LENGTH, obs_module_text("LashLength"), 50, 200, 5);
	obs_properties_add_int_slider(properties, SETTING_LASH_THICKNESS, obs_module_text("LashThickness"), 50, 200, 5);
	obs_property_t *eye_color = obs_properties_add_bool(properties, SETTING_EYE_COLOR, obs_module_text("EyeColor"));
	obs_property_set_modified_callback(eye_color, eye_color_modified);
	obs_properties_add_color(properties, SETTING_EYE_COLOR_TINT, obs_module_text("EyeColorTint"));
	obs_properties_add_int_slider(properties, SETTING_EYE_COLOR_INTENSITY, obs_module_text("EyeColorIntensity"), 0,
				      100, 1);
	obs_properties_add_int_slider(properties, SETTING_EYE_GLOW, obs_module_text("EyeGlow"), 0, 100, 1);
	obs_property_t *glasses = obs_properties_add_bool(properties, SETTING_GLASSES, obs_module_text("Glasses"));
	obs_property_set_long_description(glasses, obs_module_text("GlassesDescription"));
	return properties;
}

obs_source_info make_filter_info()
{
	obs_source_info info = {};
	info.id = "lashline_filter";
	info.type = OBS_SOURCE_TYPE_FILTER;
	info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_SRGB;
	info.get_name = filter_name;
	info.create = filter_create;
	info.destroy = filter_destroy;
	info.update = filter_update;
	info.get_defaults = filter_defaults;
	info.get_properties = filter_properties;
	info.video_render = filter_render;
	return info;
}

} // namespace

obs_source_info eyeliner_filter = make_filter_info();
