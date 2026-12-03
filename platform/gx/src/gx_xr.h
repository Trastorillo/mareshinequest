// OpenXR presentation for Meta Quest (Android only, SMS_GX_HAVE_XR): the
// game's picture on a giant virtual screen, and the Touch controllers as the
// GameCube controller.
//
// The SDL window and its GLES context stay as they are; the OpenXR session
// borrows that context, and GXPC_Present draws the XFB into an OpenXR
// swapchain instead of swapping the window.  The screen is a quad layer in
// front of the player, so the compositor keeps it steady at the headset's own
// refresh rate whatever the game's frame rate.
#ifndef SMS_GX_XR_H
#define SMS_GX_XR_H

namespace gx {

// Starts OpenXR on the current EGL context (after the SDL window's context is
// made current).  False when there is no OpenXR runtime (a phone, a TV box)
// or SMS_XR=0: the window then presents as before.
bool xrInit();
bool xrActive();

// Starts a headset frame.  True when the game's picture is wanted now: then
// fbo[0] (w x h) is where to draw it, fbo[1] where to draw the right eye's
// with stereoscopic 3D (0 without), and xrEndFrame must follow.  False when
// the session is not showing anything (not started yet, headset off): the
// frame is already finished, nothing is drawn.
//
// The VR settings (settings.txt, the app's VR tab) are read again whenever
// the file changes: SMS_VR_SCREEN_DISTANCE (m), SMS_VR_SCREEN_SIZE (width,
// m), SMS_VR_SCREEN_HEIGHT (m), SMS_VR_SCREEN_TILT (degrees),
// SMS_VR_STEREO (0/1), SMS_VR_STEREO_DEPTH, SMS_VR_STEREO_FAR,
// SMS_VR_PASSTHROUGH (0/1), SMS_VR_REFRESH (Hz), SMS_VR_CPU_BOOST (0/1),
// the draw distances (gx_drawdist.h); and once at the start,
// SMS_VR_STEREO_RES (gx_render).
bool xrBeginFrame(unsigned fbo[2], int* w, int* h);
void xrEndFrame();

// The Touch controllers' rumble (platform/pad's strength, 0 stops it).
void xrRumble(int strength);

}  // namespace gx

// The Touch controllers in GameCube terms, read by platform/pad's PADRead
// (stick values are raw, about +-100 at the rim; triggers 0-255).
struct SmsXrPad {
    int stickX, stickY, substickX, substickY;
    int triggerLeft, triggerRight;
    int a, b, x, y, z, start;
};
extern "C" int sms_gx_xr_pad(struct SmsXrPad* out);

#endif
