// Reprojection with depth (settings.txt SMS_VR_REPROJECTION): the diorama's eyes (the projection layer) drawn
// again at every headset frame for where the eyes are now. Ported from WakerQuest (android/xr/wq_reproj.h).
//
// The game draws both eyes at 30 fps for the eyes' pose at its frame; the compositor corrects the head's turn since
// then, but not the eyes' move (they move as the neck turns), so what is near jumps at 30 Hz. With reprojection on,
// gx_render also writes each eye's depth at the display copy (eyeDepthRequest: the inverse of the distance along the
// eye's view axis, metres of the room, 0 = nothing drawn); gx_xr's XR thread keeps the eyes' colour and that depth
// of the newest frame (its slot) and at every headset frame this module draws each eye as a grid over the picture,
// its vertices taken from the frame's eye (its pose and frustum) to the space and into the eye where it is now, the
// colour sampled where it was. What has no depth goes to infinity (turned only, as the compositor would).
//
// Only on the XR thread, with its context current.
#ifndef SMS_GX_REPROJ_H
#define SMS_GX_REPROJ_H

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <jni.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <cstdint>

namespace gx {
namespace reproj {

// The distance (metres) that the depth's v = 1 stands for: nearer than this is v 1.
constexpr float kDepthRef = 0.05f;

// Once, with the XR thread's context current.
void init();

// Every headset frame: SMS_VR_REPROJECTION. 0 off (the frame's eyes as drawn, as before). 1: the eyes' pictures
// for where the eyes are now, keeping the orientation and frustum they were drawn with (the compositor turns
// them). 2: the eyes' pose and frustum of now altogether.
// refine (SMS_VR_REPROJECTION_REFINE, 0 by default): each pixel's colour found along its line of sight in the depth;
// 2 the unconverged in magenta, 3 the depth over the colour (diagnoses).
// edges (SMS_VR_REPROJECTION_EDGES, 1 by default, only while refine is 0): the depth edges drawn as two layers (the
// near moved rigidly over the background); 0 the grid alone; 2 as 1, tinted (a diagnosis).
// grid (SMS_VR_REPROJECTION_GRID, 1 by default): the fine grid on the depth's texels; 0 a fixed 160 x 90.
// motion (SMS_VR_REPROJECTION_MOTION, 1 by default): the world moved on between the game's frames as the diorama's
// rig moved it over the last one (it follows Mario and turns with the game camera at 30 fps), and what is around
// Mario as he moved; 0 off (each game frame's world held still until the next).
void configure(XrSession session, int mode, int refine, int edges, int grid, int motion);
int mode();

// A new frame taken by the XR thread: its eyes' colour (both eyes side by side, eyeW x eyeH each, premultiplied,
// as the screen's swapchain gets it), their depth (depthW x depthH, both eyes; see kDepthRef and gx_render's
// eyeDepth), the eyes' poses and frustums it was drawn for, and its tag. The textures stay in use until the next
// commit or forget. Without depth (0) the frame is shown as before.
void commit(unsigned colorTex, uint32_t eyeW, uint32_t eyeH, unsigned depthTex, uint32_t depthW, uint32_t depthH,
            const XrPosef drawn[2], const XrFovf drawnFov[2], uint32_t tag, const XrPosef* window = nullptr,
            float windowHalfW = 0.0f, float windowHalfH = 0.0f);
// Right after commit: that frame's motion data. ok false: none (not the diorama, the window, no Mario). Otherwise
// its draws' stage-from-world (GL column-major), Mario in stage space at its display copy, and the stage's place in
// the space the poses are in (LOCAL).
void commitMotion(bool ok, const float stageFromWorld[16], const float marioStage[3], const XrPosef& place);
// The slot's textures are going away: nothing reprojected until the next commit.
void forget();

// The eyes' projection layer of the frame of tag `tag`: the eyes drawn again for this headset frame's eyes into the
// module's swapchain, and views filled with it (pose, frustum, sub-image). False: not done (no capture of that
// frame, the views not located...): the caller fills the views as before. window: for a frame committed with
// its window (the window mode, drawn with its mask: alpha 0 outside it), the window where it stands now (LOCAL,
// +z toward the player), its mask done again for the eyes now; nullptr otherwise.
bool render(XrSession session, XrSpace space, XrTime time, uint32_t tag, bool srgb, const XrPosef* window,
            float windowHalfW, float windowHalfH, XrCompositionLayerProjectionView views[2]);

}  // namespace reproj
}  // namespace gx

#endif
