// Dynamic resolution on the headset (settings.txt SMS_VR_DYNRES and SMS_VR_THERMAL), after WakerQuest's
// pc_vr_dynres.cpp: the internal resolution (render_scale, the start's being the top) goes down a step when the
// frames the headset shows stay under 27 fps and back up when they hold 29.5, and down when the headset gets hot.
// The steps are 1.0, 0.9 ... 0.5 of the start's scale; gx_render draws a lower scale in the EFB's corner, so a
// step costs no hitch (gx_internal.h setRenderScale).
#ifndef SMS_GX_DYNRES_H
#define SMS_GX_DYNRES_H

#include <stdint.h>

namespace gx {

// A settings.txt / environment key: SMS_VR_DYNRES (0/1, on by default), SMS_VR_DYNRES_MIN (0.5-1, 0.7),
// SMS_VR_DYNRES_LOW_FPS (27), SMS_VR_DYNRES_HIGH_FPS (29.5), SMS_VR_DYNRES_DROP2_FPS (20), SMS_VR_DYNRES_DOWN_S (1),
// SMS_VR_DYNRES_UP_S (10), SMS_VR_THERMAL (0/1, on by default), SMS_VR_THERMAL_MIN (0.5-1, 0.6),
// SMS_VR_THERMAL_HIGH (headroom, 0.85), SMS_VR_THERMAL_LOW (0.7). False: not one of these.
bool dynresSetting(const char* key, const char* value);

// Once per present on the game's thread (headset sessions only): `counting` whether this frame counts (the headset
// shows the game), `shown` the frames the headset has taken so far. Returns the share of the start's scale to
// draw at (1.0 ... 0.5).
float dynresFrame(bool counting, uint32_t shown);

}  // namespace gx

#endif
