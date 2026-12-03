// The settings panel in the headset (after WakerQuest's wq_panel): drawn by the XR thread itself into a quad layer
// and worked with a controller's ray and trigger, or with the sticks. Left grip + Y opens and closes it (gx_xr.cpp).
// Only on the XR thread, with its context current.
#ifndef SMS_GX_PANEL_H
#define SMS_GX_PANEL_H

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <jni.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <string>

namespace gx {
namespace panel {

// What the panel asks of gx_xr: settings.txt's values (as the game has them, or as just set here) and changes.
// "MODE" is the mode (ventana, maqueta, inmersivo, pantalla), "RES_MAX" the top of the resolution steppers.
struct Host {
    std::string (*get)(const char* key);
    void (*set)(const char* key, const char* value);
    void (*action)(const char* what);  // the buttons: reset_window, reset_table, reset_immersive
};

void init(const Host& host, XrSession session, bool srgb);
bool isOpen();
void open(const XrPosef& pose);  // its middle, facing the player (LOCAL space)
void close();
XrPosef pose();

// The pointer this frame (LOCAL space): the distance to where the ray meets the panel, 0 off it. `clickDown`: the
// active hand's trigger. *tick: something new under the pointer, or a press.
float pointer(XrVector3f origin, XrVector3f dir, bool clickDown, bool* tick, bool* hovering);
// The sticks: the left one moves between the rows and changes a value, the right one changes the tab; A presses, B
// closes.
void nav(float stickX, float stickY, float tabX, bool a, bool b, bool* tick);

// The panel's layer (false while it is closed), redrawn when something on it changed.
bool layer(XrSpace space, XrCompositionLayerQuad* out);

}  // namespace panel
}  // namespace gx

#endif
