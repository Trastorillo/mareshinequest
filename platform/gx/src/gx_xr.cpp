// OpenXR presentation for Meta Quest: a giant virtual screen (see gx_xr.h).
//
// Modelled on GalaxyQuest's xr_app.cpp (bigmak94/GalaxyQuest, public
// domain): Khronos loader started with xrInitializeLoaderKHR, an instance with
// XR_KHR_android_create_instance and XR_KHR_opengl_es_enable, a session on the
// app's own EGL context, and an sRGB swapchain for the screen.  With
// stereoscopic 3D (gx_render draws both eyes) the swapchain is two pictures
// wide, and each eye sees its half on its own quad layer.  The settings are
// GalaxyQuest's VR ones (screen distance, size, tilt, 3D depth, refresh rate).
//
// The headset's frames run on a thread of their own (the XR thread, after WakerQuest's): the game hands each
// finished frame over in a slot and goes on, and the XR thread shows the newest at every headset frame, the diorama
// reprojected with its depth for where the eyes are then (gx_reproj.h). The game's internal resolution follows
// the frame rate and the headset's temperature (gx_dynres.h).
#include "gx_xr.h"
#include "gx_drawdist.h"
#include "gx_dynres.h"
#include "gx_reproj.h"
#include "gx_panel.h"
#include "gx_internal.h"
#include "gl_funcs.h"
#include "gx_glcache.h"
#include "gx_vr.h"
#include "ui_canvas.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <jni.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include <SDL.h>
#include <SDL_system.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

namespace gx {
namespace {

// The screen: a 16:9 picture (per eye), in front of where the player looked
// when the session started (LOCAL space), by default 5 m wide, 4.5 m away, at
// eye height.
const int kScreenW = 1920, kScreenH = 1080;
// Each eye's image: the headset's recommended size times 1.25 (Quest 3: about 2100x2200), at least the screen's
// width; set in initSession, before the swapchain, the pictures and the slots are made. The screen mode uses its
// 16:9 part, centred in height (s_scrW x s_scrH from s_scrY: the same rows whichever way up the compositor counts
// them); the VR modes all of it, so the eye's (fitted) view is not squeezed into
// 1920x1080 any more.
int s_eyeW = kScreenW, s_eyeH = kScreenH;
int s_scrW = kScreenW, s_scrH = kScreenH, s_scrY = 0;

struct VrSettings {
    float distance = 4.5f;  // m
    float width = 5.0f;     // m
    float height = 0.0f;    // m above eye height
    float tilt = 0.0f;      // degrees, up: for playing lying back
    bool stereo = true;
    float depth = 1.75f, far = 0.95f;  // GalaxyQuest's stereo_depth and stereo_far
    int refresh = 90;                  // Hz, the closest the headset has: 3 per frame of the game's 30 fps
    bool cpuBoost = false;             // XR_EXT_performance_settings' CPU boost; off leaves the level alone
    bool superRes = true;              // Meta Quest Super Resolution on the eye layer (tabletop and immersive)
    // each eye's image: the headset's recommended size times this (at least 1920 wide for the screen mode); fixed
    // once the swapchain is made. 1.0 as GalaxyQuest: Super Resolution sharpens it, the game's own resolution
    // (SMS_VR_RES_*, dynamic) does the rest
    float eyeScale = 1.0f;
    bool passthrough = false;          // the room around the screen instead of black
    // immersive VR: the diorama (gx_vr.h) instead of the screen
    bool immersive = false;
    float worldScale = 1.0f;           // the world's size: the diorama's scale, and the screen's 3D
    float dioramaDistance = 1.5f;      // Mario in front of the eyes, m
    float dioramaHeight = 0.8f;        // Mario below the eyes, m
    float dioramaFov = 0.8f;           // share of the eyes' field of view drawn (tangents): sharper, and less to draw
    // 2.3.2: the right stick's up and down in the window and the immersive mode: the view raised and lowered (never
    // under the ground at Mario), or the game's own camera (round Mario; the world follows its pitch)
    bool stickLift = true;
    // 2.5: the hose (SMS_VR_AIM_MODE manguera; antiguo: as 2.4): in the game's first-person view (Y) the hand's angle
    // is FLUDD's nozzle's at once and the eyes go into Mario's head, the world at the player's size (gx_vr)
    bool hose = true;
    // 2.5: Mario seen through the walls in front of him (SMS_VR_SEE_THROUGH): a round hole around him
    bool seeThrough = true;
    // 2.5.1: the left stick's turn in the coaster's cart (SMS_VR_COASTER_TURN): smooth (suave) or 30 degree steps
    bool coasterSnap = false;
    // the tabletop: the world as a model on a table in the room (passthrough around it)
    bool table = false;
    float tableWidth = 1.0f, tableDepth = 1.0f;  // m, left-right and front-back
    float tableSpan = 30.0f;                      // m of the level across the table's width
    float tableDistance = 0.7f;                   // its middle in front of the eyes, m
    float tableHeight = 0.45f;                    // its top below the eyes, m
    // the bubble instead of the table: a sphere around Mario (the width and depth are the table's)
    bool sphere = true;
    float bubbleSize = 1.0f;                      // its diameter, m
    // the diorama reprojected at every headset frame (gx_reproj.h): 0 off, 1 the eyes' position, 2 all of the pose
    int reproj = 1, reprojRefine = 1, reprojEdges = 1, reprojGrid = 1;
    // the world moved on between the game's frames as the diorama's rig moved it, and what is around Mario as he
    // moved (gx_reproj.h): 1 on, 0 off
    int reprojMotion = 0;
    // the window: the world at its own scale through a framed window in the room (SMS_VR_WINDOW)
    bool window = false;
    float windowWidth = 1.2f;                      // m, 16:9
    float windowX = 0.0f, windowY = -0.1f;         // its middle: m to the right, above the eyes
    float windowDistance = 1.1f;                   // m in front
    float windowYaw = 0.0f, windowPitch = 0.0f;    // degrees: turned to the left, tilted up
    float windowScale = 1.0f;                      // the world's size in it (as the immersive mode's)
    float windowDepth = 0.5f;                      // the camera: Mario behind the window, m (under 0: in front)
    float windowPopout = 0.3f;                     // what may come out of it toward the player, m
    float windowLift = 0.0f;                       // the camera raised (Mario lower in the window), m
    // the tabletop and the immersive world moved and turned by the left grip
    float tableX = 0.0f, tableYaw = 0.0f, dioramaX = 0.0f, dioramaYaw = 0.0f;
    // each mode's top internal resolution (render scale; 0: the launcher's)
    float resWindow = 0.0f, resTable = 0.0f, resImmersive = 0.0f;
    // the HUD's panel where the grips and the triggers left it, by mode (Mode): its middle and its turn in the
    // mode's frame (the window's, the table's, the room's for the immersive mode), its width; not set: the mode's
    // own place for it (SMS_VR_HUD_WINDOW, _TABLE, _IMMERSIVE = x,y,z,yaw,pitch,width or "default")
    struct HudPlace {
        bool set = false;
        float x = 0.0f, y = 0.0f, z = 0.0f, yaw = 0.0f, pitch = 0.0f, w = 1.1f;
    } hud[4];
};

float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }

// One setting (settings.txt or the environment) into the settings.
void applySetting(VrSettings& vr, const char* key, const char* v) {
    float f = (float)atof(v);
    bool on = !(!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "no") || !strcmp(v, "false"));
    if (!strcmp(key, "SMS_VR_SCREEN_DISTANCE")) vr.distance = clampf(f, 1.0f, 20.0f);
    else if (!strcmp(key, "SMS_VR_SCREEN_SIZE")) vr.width = clampf(f, 1.0f, 30.0f);
    else if (!strcmp(key, "SMS_VR_SCREEN_HEIGHT")) vr.height = clampf(f, -5.0f, 5.0f);
    else if (!strcmp(key, "SMS_VR_SCREEN_TILT")) vr.tilt = clampf(f, -30.0f, 90.0f);
    else if (!strcmp(key, "SMS_VR_STEREO")) vr.stereo = on;
    else if (!strcmp(key, "SMS_VR_STEREO_DEPTH")) vr.depth = clampf(f, 0.0f, 5.0f);
    else if (!strcmp(key, "SMS_VR_STEREO_FAR")) vr.far = clampf(f, 0.1f, 1.0f);
    else if (!strcmp(key, "SMS_VR_REFRESH")) vr.refresh = int(f);
    else if (!strcmp(key, "SMS_VR_PASSTHROUGH")) vr.passthrough = on;
    else if (!strcmp(key, "SMS_VR_IMMERSIVE")) vr.immersive = on;
    else if (!strcmp(key, "SMS_VR_WORLD_SCALE")) vr.worldScale = clampf(f / 100.0f, 0.1f, 10.0f);  // percent
    else if (!strcmp(key, "SMS_VR_DIORAMA_DISTANCE")) vr.dioramaDistance = clampf(f, -10.0f, 10.0f);
    else if (!strcmp(key, "SMS_VR_DIORAMA_HEIGHT")) vr.dioramaHeight = clampf(f, -3.0f, 3.0f);
    else if (!strcmp(key, "SMS_VR_DIORAMA_FOV")) vr.dioramaFov = clampf(f / 100.0f, 0.5f, 1.0f);  // percent
    else if (!strcmp(key, "SMS_VR_TABLE")) vr.table = on;
    else if (!strcmp(key, "SMS_VR_TABLE_WIDTH")) vr.tableWidth = clampf(f / 100.0f, 0.3f, 4.0f);  // cm
    else if (!strcmp(key, "SMS_VR_TABLE_DEPTH")) vr.tableDepth = clampf(f / 100.0f, 0.3f, 4.0f);  // cm
    else if (!strcmp(key, "SMS_VR_TABLE_SPAN")) vr.tableSpan = clampf(f, 5.0f, 200.0f);
    else if (!strcmp(key, "SMS_VR_TABLE_DISTANCE")) vr.tableDistance = clampf(f, -10.0f, 10.0f);
    else if (!strcmp(key, "SMS_VR_TABLE_HEIGHT")) vr.tableHeight = clampf(f, -2.0f, 3.0f);
    else if (!strcmp(key, "SMS_VR_TABLE_SHAPE")) vr.sphere = strcmp(v, "box") != 0;  // sphere or box
    else if (!strcmp(key, "SMS_VR_STICK_CAMERA")) vr.stickLift = strcmp(v, "juego") != 0;  // vista or juego
    else if (!strcmp(key, "SMS_VR_AIM_MODE")) vr.hose = strcmp(v, "antiguo") != 0;  // manguera or antiguo
    else if (!strcmp(key, "SMS_VR_SEE_THROUGH")) vr.seeThrough = on;
    else if (!strcmp(key, "SMS_VR_COASTER_TURN")) vr.coasterSnap = !strcmp(v, "saltos");  // suave or saltos
    else if (!strcmp(key, "SMS_VR_BUBBLE_SIZE")) vr.bubbleSize = clampf(f / 100.0f, 0.3f, 4.0f);  // cm
    else if (!strcmp(key, "SMS_VR_CPU_BOOST")) vr.cpuBoost = on;
    else if (!strcmp(key, "SMS_VR_SUPER_RES")) vr.superRes = on;
    else if (!strcmp(key, "SMS_VR_EYE_SCALE")) vr.eyeScale = clampf(f, 0.75f, 1.5f);
    else if (!strcmp(key, "SMS_VR_REPROJECTION")) vr.reproj = on ? std::max(0, std::min(2, atoi(v) ? atoi(v) : 1)) : 0;
    else if (!strcmp(key, "SMS_VR_REPROJECTION_REFINE")) vr.reprojRefine = std::max(0, std::min(3, atoi(v)));
    else if (!strcmp(key, "SMS_VR_REPROJECTION_EDGES")) vr.reprojEdges = std::max(0, std::min(2, atoi(v)));
    else if (!strcmp(key, "SMS_VR_REPROJECTION_GRID")) vr.reprojGrid = std::max(0, std::min(1, atoi(v)));
    else if (!strcmp(key, "SMS_VR_REPROJECTION_MOTION")) vr.reprojMotion = on ? 1 : 0;
    else if (!strcmp(key, "SMS_VR_WINDOW")) vr.window = on;
    else if (!strcmp(key, "SMS_VR_WINDOW_WIDTH")) vr.windowWidth = clampf(f, 0.3f, 4.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_X")) vr.windowX = clampf(f, -10.0f, 10.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_Y")) vr.windowY = clampf(f, -5.0f, 5.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_DISTANCE")) vr.windowDistance = clampf(f, -10.0f, 10.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_YAW")) vr.windowYaw = remainderf(f, 360.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_PITCH")) vr.windowPitch = clampf(f, -89.0f, 89.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_SCALE")) vr.windowScale = clampf(f / 100.0f, 0.1f, 10.0f);  // percent
    else if (!strcmp(key, "SMS_VR_WINDOW_DEPTH")) vr.windowDepth = clampf(f, -2.0f, 3.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_POPOUT")) vr.windowPopout = clampf(f, 0.0f, 2.0f);
    else if (!strcmp(key, "SMS_VR_WINDOW_LIFT")) vr.windowLift = clampf(f, -2.0f, 2.0f);
    else if (!strcmp(key, "SMS_VR_TABLE_X")) vr.tableX = clampf(f, -10.0f, 10.0f);
    else if (!strcmp(key, "SMS_VR_TABLE_YAW")) vr.tableYaw = remainderf(f, 360.0f);
    else if (!strcmp(key, "SMS_VR_DIORAMA_X")) vr.dioramaX = clampf(f, -10.0f, 10.0f);
    else if (!strcmp(key, "SMS_VR_DIORAMA_YAW")) vr.dioramaYaw = remainderf(f, 360.0f);
    else if (!strcmp(key, "SMS_VR_RES_WINDOW")) vr.resWindow = clampf(f, 0.0f, 8.0f);
    else if (!strcmp(key, "SMS_VR_RES_TABLE")) vr.resTable = clampf(f, 0.0f, 8.0f);
    else if (!strcmp(key, "SMS_VR_RES_IMMERSIVE")) vr.resImmersive = clampf(f, 0.0f, 8.0f);
    else if (!strncmp(key, "SMS_VR_HUD_", 11)) {
        const char* m = key + 11;
        const int i = !strcmp(m, "WINDOW") ? 1 : !strcmp(m, "TABLE") ? 2 : !strcmp(m, "IMMERSIVE") ? 3 : 0;
        if (i) {
            VrSettings::HudPlace h;
            if (sscanf(v, "%f,%f,%f,%f,%f,%f", &h.x, &h.y, &h.z, &h.yaw, &h.pitch, &h.w) == 6) {
                h.set = true;
                h.x = clampf(h.x, -10.0f, 10.0f);
                h.y = clampf(h.y, -10.0f, 10.0f);
                h.z = clampf(h.z, -10.0f, 10.0f);
                h.yaw = remainderf(h.yaw, 360.0f);
                h.pitch = clampf(h.pitch, -89.0f, 89.0f);
                h.w = clampf(h.w, 0.1f, 6.0f);
            }
            vr.hud[i] = h;
        }
    }
    else if (!dynresSetting(key, v)) drawDistSetting(key, v);  // dynamic resolution, the draw distances
}

const char* const kSettingKeys[] = {"SMS_VR_SCREEN_DISTANCE", "SMS_VR_SCREEN_SIZE", "SMS_VR_SCREEN_HEIGHT",
                                    "SMS_VR_SCREEN_TILT", "SMS_VR_STEREO", "SMS_VR_STEREO_DEPTH",
                                    "SMS_VR_STEREO_FAR", "SMS_VR_REFRESH", "SMS_VR_PASSTHROUGH",
                                    "SMS_VR_IMMERSIVE", "SMS_VR_WORLD_SCALE", "SMS_VR_DIORAMA_DISTANCE",
                                    "SMS_VR_DIORAMA_HEIGHT", "SMS_VR_DIORAMA_FOV", "SMS_VR_TABLE",
                                    "SMS_VR_TABLE_WIDTH", "SMS_VR_TABLE_DEPTH", "SMS_VR_TABLE_SPAN",
                                    "SMS_VR_TABLE_DISTANCE", "SMS_VR_TABLE_HEIGHT", "SMS_VR_TABLE_SHAPE",
                                    "SMS_VR_BUBBLE_SIZE", "SMS_VR_CPU_BOOST", "SMS_VR_SUPER_RES", "SMS_VR_EYE_SCALE", "SMS_VR_REPROJECTION",
                                    "SMS_VR_REPROJECTION_REFINE", "SMS_VR_REPROJECTION_EDGES",
                                    "SMS_VR_REPROJECTION_GRID", "SMS_VR_REPROJECTION_MOTION", "SMS_VR_WINDOW", "SMS_VR_WINDOW_WIDTH",
                                    "SMS_VR_WINDOW_X", "SMS_VR_WINDOW_Y", "SMS_VR_WINDOW_DISTANCE",
                                    "SMS_VR_WINDOW_YAW", "SMS_VR_WINDOW_PITCH", "SMS_VR_WINDOW_SCALE",
                                    "SMS_VR_WINDOW_DEPTH", "SMS_VR_WINDOW_POPOUT", "SMS_VR_WINDOW_LIFT", "SMS_VR_TABLE_X", "SMS_VR_TABLE_YAW",
                                    "SMS_VR_DIORAMA_X", "SMS_VR_DIORAMA_YAW", "SMS_VR_RES_WINDOW",
                                    "SMS_VR_RES_TABLE", "SMS_VR_RES_IMMERSIVE", "SMS_VR_HUD_WINDOW",
                                    "SMS_VR_HUD_TABLE", "SMS_VR_HUD_IMMERSIVE", "SMS_VR_STICK_CAMERA",
                                    "SMS_VR_AIM_MODE", "SMS_VR_SEE_THROUGH", "SMS_VR_COASTER_TURN"};

struct Xr {
    bool active = false;    // the session exists
    std::atomic_bool running{false};  // between xrBeginSession and xrEndSession (the XR thread's)
    std::atomic_bool focused{false};  // the session has input focus (the XR thread's)
    bool inFrame = false;   // the game's xrBeginFrame done, xrEndFrame pending
    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId system = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSessionState state = XR_SESSION_STATE_UNKNOWN;
    XrSpace space = XR_NULL_HANDLE;
    XrSpace stageSpace = XR_NULL_HANDLE;  // 2.5: the floor's (STAGE), for the player's eyes' height; none: not known
    XrSwapchain swapchain = XR_NULL_HANDLE;  // 2 pictures wide: left eye, right eye
    std::vector<XrSwapchainImageOpenGLESKHR> images;
    std::vector<GLuint> imageFbos;
    bool srgb = false;
    XrFrameState frame{XR_TYPE_FRAME_STATE};  // the XR thread's frame
    XrTime gameTime = 0;  // when the frame the game draws next will be shown (its views, the hands)
    double lastPresent = 0.0, presentPeriod = 1.0 / 30.0;  // the game's presents (s)
    VrSettings tvr;            // the XR thread's copy of the settings (the newest the game handed over)
    int appliedRefresh = -1;   // the refresh rate setting asked of the headset
    // the game's picture (one per eye), drawn as for a window, then copied to the swapchain
    GLuint pictureTex[2] = {0, 0}, pictureFbo[2] = {0, 0};
    bool stereo = false;  // this frame has both eyes' pictures
    // the screen's 3D for the next frame and the one presented: the screen mode's only (in the VR modes the screen
    // stands in for the diorama in the cutscenes, the intro's: flat, as both eyes can always focus it)
    bool nextScreen3d = false, frameScreen3d = false;
    // settings, read again when settings.txt changes
    VrSettings vr;
    time_t settingsTime = 0;
    unsigned settingsCheck = 0;
    float ipd = 0.063f;  // m, from the eyes' poses
    bool hasRefreshRate = false;
    // XR_EXT_performance_settings: whether the CPU is boosted now
    bool hasPerfSettings = false, cpuBoosted = false;
    bool hasLayerSettings = false;  // XR_FB_composition_layer_settings (Super Resolution)
    bool perfRequested = false;     // the CPU and GPU levels asked for once (setCpuBoost)
    // XR_META_recommended_layer_resolution: asked each frame of the eye layer, as GalaxyQuest does; asking tells
    // the runtime the app scales its resolution, which opens the Quest 3's top GPU level. Logged every 10 s.
    bool hasRecommendedRes = false;
    PFN_xrGetRecommendedLayerResolutionMETA getRecommendedRes = nullptr;
    uint32_t recBaseW = 0;
    int recMinW = 0, recMaxW = 0, recValid = 0, recSamples = 0;
    XrTime recLogAt = 0;
    // passthrough (XR_FB_passthrough): made the first time it is turned on
    bool hasPassthrough = false, passthroughRunning = false;
    XrPassthroughFB passthrough = XR_NULL_HANDLE;
    XrPassthroughLayerFB passthroughLayer = XR_NULL_HANDLE;
    GLuint copyProg = 0;
    GLint copyULinear = -1, copyUFlip = -1, copyUAlpha = -1, copyUMasked = -1, copyUBg = -1;
    GLint copyUWindow = -1, copyUWinM = -1, copyUWinO = -1, copyUWinHalf = -1;
    GLint copyUSrc = -1;  // the picture's used part (the screen mode's 16:9), in [0, 1] of it
    int picW = kScreenW, picH = kScreenH;  // this frame's picture: the eye's image, or the screen's part
    // the eyes where the runtime puts them (this present), and the ones the
    // frame being presented was drawn for, with whether it is the diorama
    XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    bool viewsValid = false;
    XrView nextViews[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}}, frameViews[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    bool nextImmersive = false, frameImmersive = false;
    bool nextTable = false, frameTable = false;  // the diorama is the tabletop
    bool nextWindow = false, frameWindow = false;  // the diorama is the window's: its pose and half size then
    XrPosef nextWindowPose{{0, 0, 0, 1}, {0, 0, 0}}, frameWindowPose{{0, 0, 0, 1}, {0, 0, 0}};
    float nextWindowHalf[2] = {0.5f, 0.3f}, frameWindowHalf[2] = {0.5f, 0.3f};
    // the diorama's HUD panel
    XrSwapchain hudSwapchain = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> hudImages;
    std::vector<GLuint> hudFbos;
    int hudW = 0, hudH = 0;
    float hudAspect = 9.0f / 16.0f;  // its height over its width, for the grips (the game thread's copy)
    // controllers
    XrActionSet actionSet = XR_NULL_HANDLE;
    XrAction move = XR_NULL_HANDLE, camera = XR_NULL_HANDLE;
    XrAction a = XR_NULL_HANDLE, b = XR_NULL_HANDLE, x = XR_NULL_HANDLE, y = XR_NULL_HANDLE;
    XrAction z = XR_NULL_HANDLE, start = XR_NULL_HANDLE;
    XrAction trigL = XR_NULL_HANDLE, trigR = XR_NULL_HANDLE;
    XrAction rumble = XR_NULL_HANDLE;
    XrAction gripL = XR_NULL_HANDLE, handPose = XR_NULL_HANDLE;  // the grips (the right one is z)
    XrAction aimPose = XR_NULL_HANDLE;                             // the panel's rays
    XrAction thumbL = XR_NULL_HANDLE, thumbR = XR_NULL_HANDLE;     // the sticks' clicks: both, the panel
    XrPath hands[2] = {XR_NULL_PATH, XR_NULL_PATH};
    XrSpace handSpaces[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};
    XrSpace aimSpaces[2] = {XR_NULL_HANDLE, XR_NULL_HANDLE};
    XrSpace viewSpace = XR_NULL_HANDLE;  // the head (the XR thread's)
    // the grips' adjustment (placeGrips): the mode, one grip (1, moving) or both (2, sizing), and what the hands
    // and the place were when they took hold
    bool lifting = false;  // 2.2: the right stick raising or lowering the immersive view (2.3.2: and the window's)
    int liftMode = 0;      // the mode it was raising or lowering, saved once let go
    bool adjusting = false, zBlocked = false, grabbed = false, comboWas = false, afterPanel = false;
    int adjustMode = 0, phase = 0;
    XrPosef hand0{{0, 0, 0, 1}, {0, 0, 0}}, place0{{0, 0, 0, 1}, {0, 0, 0}};
    float dist0 = 0.0f, size0 = 1.0f, depth0 = 1.0f, lineYaw0 = 0.0f, handPitch0 = 0.0f;
    // the XR thread's pictures and the panel's pointer
    XrSwapchain frameSwapchain = XR_NULL_HANDLE, raySwapchain = XR_NULL_HANDLE, cursorSwapchain = XR_NULL_HANDLE;
    XrSwapchain sightSwapchain = XR_NULL_HANDLE;  // 2.5.1: the coaster's crosshair
    bool frameTried = false;
    int activeHand = 1;
    bool trigWas[2] = {true, true};
    // 2.1: the update letter (cardLayers): its picture, the line drawn into it, where it was shown, the press's bump;
    // the right trigger on it (the game thread's)
    XrSwapchain cardSwapchain = XR_NULL_HANDLE;
    bool cardTried = false;
    std::string cardDrawn;
    XrPosef cardPose{{0, 0, 0, 1}, {0, 0, 0}};
    XrExtent2Df cardSize{0.0f, 0.0f};
    double cardBumpAt = -10.0;
    bool cardTrigWas = true, cardTrigHold = false;
    XrTime inputTime = 0;
    SmsXrPad pad{};
    int rumbleNow = 0;
};
Xr s_xr;
std::atomic<float> s_refreshHz{0.0f};  // the headset's refresh rate when it changed (0: not since last read)

// ---- poses, the modes and their places ----------------------------------------------------------------------------

XrVector3f vadd(XrVector3f a, XrVector3f b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
XrVector3f vsub(XrVector3f a, XrVector3f b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
XrVector3f vscale(XrVector3f a, float k) { return {a.x * k, a.y * k, a.z * k}; }
float vdot(XrVector3f a, XrVector3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
XrVector3f vcross(XrVector3f a, XrVector3f b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
XrVector3f vnorm(XrVector3f a) {
    const float l = sqrtf(vdot(a, a));
    return l > 1e-6f ? vscale(a, 1.0f / l) : XrVector3f{0, 0, -1};
}
XrVector3f qrot(const XrQuaternionf& q, XrVector3f v) {
    const XrVector3f u{q.x, q.y, q.z};
    const XrVector3f t = vscale(vcross(u, v), 2.0f);
    return vadd(vadd(v, vscale(t, q.w)), vcross(u, t));
}
XrQuaternionf qmul(const XrQuaternionf& a, const XrQuaternionf& b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
XrQuaternionf qconj(const XrQuaternionf& q) { return {-q.x, -q.y, -q.z, q.w}; }
XrQuaternionf qyaw(float a) { return {0.0f, sinf(0.5f * a), 0.0f, cosf(0.5f * a)}; }
XrQuaternionf qpitch(float a) { return {sinf(0.5f * a), 0.0f, 0.0f, cosf(0.5f * a)}; }
// a quaternion from orthonormal axes (the columns of a rotation)
XrQuaternionf qfromAxes(XrVector3f x, XrVector3f y, XrVector3f z) {
    XrQuaternionf q;
    const float tr = x.x + y.y + z.z;
    if (tr > 0.0f) {
        const float s4 = sqrtf(tr + 1.0f) * 2.0f;
        q = {(y.z - z.y) / s4, (z.x - x.z) / s4, (x.y - y.x) / s4, 0.25f * s4};
    } else if (x.x > y.y && x.x > z.z) {
        const float s4 = sqrtf(1.0f + x.x - y.y - z.z) * 2.0f;
        q = {0.25f * s4, (y.x + x.y) / s4, (z.x + x.z) / s4, (y.z - z.y) / s4};
    } else if (y.y > z.z) {
        const float s4 = sqrtf(1.0f + y.y - x.x - z.z) * 2.0f;
        q = {(y.x + x.y) / s4, 0.25f * s4, (z.y + y.z) / s4, (z.x - x.z) / s4};
    } else {
        const float s4 = sqrtf(1.0f + z.z - x.x - y.y) * 2.0f;
        q = {(z.x + x.z) / s4, (z.y + y.z) / s4, 0.25f * s4, (x.y - y.x) / s4};
    }
    return q;
}
// the yaw (about +Y, to the left) and pitch (up) of a rotation's forward (-Z)
void yawPitchOf(const XrQuaternionf& q, float* yaw, float* pitch) {
    const XrVector3f f = qrot(q, {0.0f, 0.0f, -1.0f});
    *yaw = atan2f(-f.x, -f.z);
    *pitch = asinf(clampf(f.y, -1.0f, 1.0f));
}
// a pose in another's frame: place^-1 * pose
XrPosef inFrame(const XrPosef& place, const XrPosef& pose) {
    const XrQuaternionf qi = qconj(place.orientation);
    return {qmul(qi, pose.orientation), qrot(qi, vsub(pose.position, place.position))};
}
// a pose given in another's frame, back in the space: place * local
XrPosef fromFrame(const XrPosef& place, const XrPosef& local) {
    return {qmul(place.orientation, local.orientation),
            vadd(place.position, qrot(place.orientation, local.position))};
}

const float kDeg = 3.14159265f / 180.0f;

// The modes: the giant screen (none of the three set: the launcher's old default), the window (the world at its
// own scale through a framed window in the room), the tabletop (the diorama on a table or in a bubble) and the
// immersive diorama. SMS_VR_TABLE wins over SMS_VR_WINDOW, and that over SMS_VR_IMMERSIVE.
enum Mode { kModeScreen, kModeWindow, kModeTable, kModeImmersive };
Mode modeOf(const VrSettings& vr) {
    return vr.table ? kModeTable : vr.window ? kModeWindow : vr.immersive ? kModeImmersive : kModeScreen;
}
const char* modeName(Mode m) {
    return m == kModeWindow ? "ventana" : m == kModeTable ? "maqueta" : m == kModeImmersive ? "inmersivo" : "pantalla";
}

// Where a mode's world is in the room (LOCAL space): the window's middle (+z toward the player), the table's or the
// bubble's anchor (Mario), the immersive diorama's anchor (Mario); turned about the vertical (the window also
// tilted up or down).
XrPosef placeOf(const VrSettings& vr, Mode m) {
    XrPosef p{{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}};
    if (m == kModeWindow) {
        p.position = {vr.windowX, vr.windowY, -vr.windowDistance};
        p.orientation = qmul(qyaw(vr.windowYaw * kDeg), qpitch(vr.windowPitch * kDeg));
    } else if (m == kModeTable) {
        p.position = {vr.tableX, -vr.tableHeight, -vr.tableDistance};
        p.orientation = qyaw(vr.tableYaw * kDeg);
    } else if (m == kModeImmersive) {
        p.position = {vr.dioramaX, -vr.dioramaHeight, -vr.dioramaDistance};
        p.orientation = qyaw(vr.dioramaYaw * kDeg);
    }
    return p;
}
void setPlace(VrSettings& vr, Mode m, const XrPosef& p) {
    float yaw = 0.0f, pitch = 0.0f;
    yawPitchOf(p.orientation, &yaw, &pitch);
    yaw = remainderf(yaw / kDeg, 360.0f);
    const XrVector3f& o = p.position;
    if (m == kModeWindow) {
        vr.windowX = clampf(o.x, -10.0f, 10.0f);
        vr.windowY = clampf(o.y, -5.0f, 5.0f);
        vr.windowDistance = clampf(-o.z, -10.0f, 10.0f);
        vr.windowYaw = yaw;
        vr.windowPitch = clampf(pitch / kDeg, -89.0f, 89.0f);
    } else if (m == kModeTable) {
        vr.tableX = clampf(o.x, -10.0f, 10.0f);
        vr.tableHeight = clampf(-o.y, -2.0f, 3.0f);
        vr.tableDistance = clampf(-o.z, -10.0f, 10.0f);
        vr.tableYaw = yaw;
    } else if (m == kModeImmersive) {
        vr.dioramaX = clampf(o.x, -10.0f, 10.0f);
        vr.dioramaHeight = clampf(-o.y, -3.0f, 3.0f);
        vr.dioramaDistance = clampf(-o.z, -10.0f, 10.0f);
        vr.dioramaYaw = yaw;
    }
}
// The window's half size (16:9)
void windowHalf(const VrSettings& vr, float half[2]) {
    half[0] = 0.5f * vr.windowWidth;
    half[1] = half[0] * 9.0f / 16.0f;
}

// The HUD panel's frame in a mode: the window's place (winPose: where it is now, else as the settings have it), the
// table's, the room (the immersive mode)
XrPosef hudFrame(const VrSettings& vr, Mode m, const XrPosef* winPose) {
    if (m == kModeWindow) return winPose ? *winPose : placeOf(vr, m);
    if (m == kModeTable) return placeOf(vr, m);
    return {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}};
}
// The HUD's place in that frame and its width: where the grips and the triggers left it, else the mode's own place
// for it. head: between the eyes, in the frame; aspect: the HUD's height over its width.
void hudLocal(const VrSettings& vr, Mode m, const XrVector3f& head, float aspect, const float winHalf[2],
              XrPosef* local, float* w) {
    const VrSettings::HudPlace& h = vr.hud[m];
    if (h.set) {
        local->orientation = qmul(qyaw(h.yaw * kDeg), qpitch(h.pitch * kDeg));
        local->position = {h.x, h.y, h.z};
        *w = h.w;
        return;
    }
    if (m == kModeTable) {
        // over the table's far half, turned to you (only about the vertical), as Mario Strikers' scoreboard hangs
        // over its pitch; the bubble: over its far side, its bottom a little over Mario, out of the way of what is
        // around him (it follows the bubble's size as the grips change it)
        const float size = vr.sphere ? vr.bubbleSize : vr.tableWidth;
        *w = std::min(1.0f, std::max(0.5f, 0.8f * size));
        const float hh = *w * aspect;
        const float cx = 0.0f;
        const float cz = -(vr.sphere ? 0.3f * vr.bubbleSize : 0.25f * vr.tableDepth);
        const float bottom = vr.sphere ? std::max(0.3f, 0.3f * vr.bubbleSize) : 0.3f;
        *local = {qyaw(atan2f(head.x - cx, head.z - cz)), {cx, bottom + 0.5f * hh, cz}};
    } else if (m == kModeWindow) {
        // over the window, a little in front of it, as big as fits in it
        *w = 2.0f * winHalf[0];
        if (*w * aspect > 2.0f * winHalf[1]) *w = 2.0f * winHalf[1] / aspect;
        *local = {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.004f}};
    } else {
        // before you, a little low
        *w = 1.1f;
        *local = {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, -0.15f, -1.3f}};
    }
}

// A number as settings.txt has it: no trailing zeros
std::string num(float f) {
    char t[32];
    snprintf(t, sizeof t, "%.3f", f);
    char* e = t + strlen(t) - 1;
    while (e > t && *e == '0') *e-- = 0;
    if (*e == '.') *e = 0;
    if (!strcmp(t, "-0")) return "0";
    return t;
}

// A setting's value as settings.txt writes it (the panel's, and the grips' saves); "MODE" the mode's name, "RES_MAX"
// the launcher's internal resolution (the resolutions' top).
std::string settingValue(const VrSettings& vr, const char* key) {
    auto pct = [](float f) { return num(std::round(f * 100.0f)); };
    if (!strcmp(key, "MODE")) return modeName(modeOf(vr));
    if (!strcmp(key, "RES_MAX")) return num(renderScaleMax());
    if (!strcmp(key, "REPROJ_STYLE")) return vr.reprojRefine > 0 ? "bordes" : "movimiento";
    if (!strcmp(key, "SMS_VR_PASSTHROUGH")) return vr.passthrough ? "1" : "0";
    if (!strcmp(key, "SMS_VR_REFRESH")) return std::to_string(vr.refresh);
    if (!strcmp(key, "SMS_VR_REPROJECTION")) return std::to_string(vr.reproj);
    if (!strcmp(key, "SMS_VR_CPU_BOOST")) return vr.cpuBoost ? "1" : "0";
    if (!strcmp(key, "SMS_VR_SUPER_RES")) return vr.superRes ? "1" : "0";
    if (!strcmp(key, "SMS_VR_EYE_SCALE")) return num(vr.eyeScale);
    if (!strcmp(key, "SMS_VR_IMMERSIVE")) return vr.immersive ? "1" : "0";
    if (!strcmp(key, "SMS_VR_TABLE")) return vr.table ? "1" : "0";
    if (!strcmp(key, "SMS_VR_WINDOW")) return vr.window ? "1" : "0";
    if (!strcmp(key, "SMS_VR_RES_WINDOW")) return num(vr.resWindow);
    if (!strcmp(key, "SMS_VR_RES_TABLE")) return num(vr.resTable);
    if (!strcmp(key, "SMS_VR_RES_IMMERSIVE")) return num(vr.resImmersive);
    if (!strcmp(key, "SMS_VR_WINDOW_X")) return num(vr.windowX);
    if (!strcmp(key, "SMS_VR_WINDOW_Y")) return num(vr.windowY);
    if (!strcmp(key, "SMS_VR_WINDOW_DISTANCE")) return num(vr.windowDistance);
    if (!strcmp(key, "SMS_VR_WINDOW_YAW")) return num(vr.windowYaw);
    if (!strcmp(key, "SMS_VR_WINDOW_PITCH")) return num(vr.windowPitch);
    if (!strcmp(key, "SMS_VR_WINDOW_WIDTH")) return num(vr.windowWidth);
    if (!strcmp(key, "SMS_VR_WINDOW_SCALE")) return pct(vr.windowScale);
    if (!strcmp(key, "SMS_VR_WINDOW_DEPTH")) return num(vr.windowDepth);
    if (!strcmp(key, "SMS_VR_WINDOW_POPOUT")) return num(vr.windowPopout);
    if (!strcmp(key, "SMS_VR_WINDOW_LIFT")) return num(vr.windowLift);
    if (!strcmp(key, "SMS_VR_TABLE_X")) return num(vr.tableX);
    if (!strcmp(key, "SMS_VR_TABLE_HEIGHT")) return num(vr.tableHeight);
    if (!strcmp(key, "SMS_VR_TABLE_DISTANCE")) return num(vr.tableDistance);
    if (!strcmp(key, "SMS_VR_TABLE_YAW")) return num(vr.tableYaw);
    if (!strcmp(key, "SMS_VR_TABLE_SHAPE")) return vr.sphere ? "sphere" : "box";
    if (!strcmp(key, "SMS_VR_STICK_CAMERA")) return vr.stickLift ? "vista" : "juego";
    if (!strcmp(key, "SMS_VR_AIM_MODE")) return vr.hose ? "manguera" : "antiguo";
    if (!strcmp(key, "SMS_VR_SEE_THROUGH")) return vr.seeThrough ? "1" : "0";
    if (!strcmp(key, "SMS_VR_COASTER_TURN")) return vr.coasterSnap ? "saltos" : "suave";
    if (!strcmp(key, "SMS_VR_TABLE_SPAN")) return num(std::round(vr.tableSpan * 10.0f) / 10.0f);
    if (!strcmp(key, "SMS_VR_TABLE_WIDTH")) return pct(vr.tableWidth);
    if (!strcmp(key, "SMS_VR_TABLE_DEPTH")) return pct(vr.tableDepth);
    if (!strcmp(key, "SMS_VR_BUBBLE_SIZE")) return pct(vr.bubbleSize);
    if (!strcmp(key, "SMS_VR_WORLD_SCALE")) return pct(vr.worldScale);
    if (!strcmp(key, "SMS_VR_DIORAMA_X")) return num(vr.dioramaX);
    if (!strcmp(key, "SMS_VR_DIORAMA_HEIGHT")) return num(vr.dioramaHeight);
    if (!strcmp(key, "SMS_VR_DIORAMA_DISTANCE")) return num(vr.dioramaDistance);
    if (!strcmp(key, "SMS_VR_DIORAMA_YAW")) return num(vr.dioramaYaw);
    if (!strcmp(key, "SMS_VR_DIORAMA_FOV")) return pct(vr.dioramaFov);
    if (!strncmp(key, "SMS_VR_HUD_", 11)) {
        const char* m = key + 11;
        const int i = !strcmp(m, "WINDOW") ? 1 : !strcmp(m, "TABLE") ? 2 : !strcmp(m, "IMMERSIVE") ? 3 : 0;
        const VrSettings::HudPlace& h = vr.hud[i];
        if (!i || !h.set) return "default";
        return num(h.x) + "," + num(h.y) + "," + num(h.z) + "," + num(h.yaw) + "," + num(h.pitch) + "," + num(h.w);
    }
    return "";
}

// The keys a mode's grips change, saved when they let go
std::vector<const char*> placeKeys(Mode m) {
    if (m == kModeWindow)
        return {"SMS_VR_WINDOW_X", "SMS_VR_WINDOW_Y", "SMS_VR_WINDOW_DISTANCE", "SMS_VR_WINDOW_YAW",
                "SMS_VR_WINDOW_PITCH", "SMS_VR_WINDOW_WIDTH", "SMS_VR_WINDOW_SCALE", "SMS_VR_WINDOW_POPOUT",
                "SMS_VR_WINDOW_DEPTH", "SMS_VR_WINDOW_LIFT", "SMS_VR_HUD_WINDOW"};
    if (m == kModeTable)
        return {"SMS_VR_TABLE_X", "SMS_VR_TABLE_HEIGHT", "SMS_VR_TABLE_DISTANCE", "SMS_VR_TABLE_YAW",
                "SMS_VR_BUBBLE_SIZE", "SMS_VR_TABLE_SPAN", "SMS_VR_TABLE_WIDTH", "SMS_VR_TABLE_DEPTH",
                "SMS_VR_HUD_TABLE"};
    if (m == kModeImmersive)
        return {"SMS_VR_DIORAMA_X", "SMS_VR_DIORAMA_HEIGHT", "SMS_VR_DIORAMA_DISTANCE", "SMS_VR_DIORAMA_YAW",
                "SMS_VR_WORLD_SCALE", "SMS_VR_HUD_IMMERSIVE"};
    return {};
}

// ---- the panel's changes ------------------------------------------------------------------------------------------
// The panel (the XR thread) sets values; the game thread applies them to its settings at its next present and saves
// them in settings.txt. Until the game has them, the panel shows what it set (s_shown, the XR thread's own).
std::mutex s_changeLock;
std::vector<std::pair<std::string, std::string>> s_changes;
struct Shown {
    std::string key, value;
    double at;
};
std::vector<Shown> s_shown;
// the panel's controls, from the game thread's input (under s_changeLock)
struct PanelInput {
    float trig[2] = {0.0f, 0.0f};
    bool a = false, b = false;
    float lx = 0.0f, ly = 0.0f, rx = 0.0f;
};
PanelInput s_panelIn;
std::atomic_bool s_panelToggle{false};  // left grip + Y (the game thread's), for the XR thread
std::atomic_bool s_panelOpen{false};    // the XR thread's: the controllers are the panel's
// 2.1: the update letter (Updates.java, after WakerQuest's): its kind ("" none, "new", "download", "ready",
// "permission", "error") and the line under "Update", set from Java; the right trigger's presses on it, taken by Java
std::mutex s_cardLock;
std::string s_cardKind, s_cardLine;
std::atomic_bool s_cardPress{false};  // the game thread's: a press on the letter, for Java
std::atomic_bool s_coasterSight{false};  // 2.5.1: the game thread's: the coaster's crosshair, for the XR thread
std::atomic_bool s_cardAimed{false};  // the XR thread's: the right hand's ray is on the letter
std::atomic_bool s_cardBump{false};   // the game thread's press, for the XR thread's tick and bump

double monotonicSeconds();

void queueChange(const char* key, const std::string& v) {
    std::lock_guard<std::mutex> lk(s_changeLock);
    for (auto& c : s_changes)
        if (c.first == key) {
            c.second = v;
            return;
        }
    s_changes.emplace_back(key, v);
}

std::string panelGet(const char* key) {
    const double now = monotonicSeconds();
    for (const Shown& s : s_shown)
        if (s.key == key && now - s.at < 1.5) return s.value;
    return settingValue(s_xr.tvr, key);
}

void panelSet(const char* key, const char* value) {
    const double now = monotonicSeconds();
    bool found = false;
    for (Shown& s : s_shown)
        if (s.key == key) s.value = value, s.at = now, found = true;
    if (!found) s_shown.push_back({key, value, now});
    if (!strcmp(key, "MODE")) {
        queueChange("SMS_VR_WINDOW", !strcmp(value, "ventana") ? "1" : "0");
        queueChange("SMS_VR_TABLE", !strcmp(value, "maqueta") ? "1" : "0");
        queueChange("SMS_VR_IMMERSIVE", !strcmp(value, "inmersivo") ? "1" : "0");
    } else if (!strcmp(key, "REPROJ_STYLE")) {  // one or the other: the refinement turns the motion off
        const bool edges = !strcmp(value, "bordes");
        queueChange("SMS_VR_REPROJECTION_REFINE", edges ? "1" : "0");
        queueChange("SMS_VR_REPROJECTION_MOTION", edges ? "0" : "1");
    } else {
        queueChange(key, value);
    }
    logmsg("panel: %s = %s", key, value);
}

void panelAction(const char* what) {
    if (!strcmp(what, "reset_window")) {
        const VrSettings d;
        panelSet("SMS_VR_WINDOW_X", num(d.windowX).c_str());
        panelSet("SMS_VR_WINDOW_Y", num(d.windowY).c_str());
        panelSet("SMS_VR_WINDOW_DISTANCE", num(d.windowDistance).c_str());
        panelSet("SMS_VR_WINDOW_YAW", "0");
        panelSet("SMS_VR_WINDOW_PITCH", "0");
        panelSet("SMS_VR_WINDOW_WIDTH", num(d.windowWidth).c_str());
        panelSet("SMS_VR_WINDOW_SCALE", "100");
        panelSet("SMS_VR_WINDOW_DEPTH", num(d.windowDepth).c_str());
        panelSet("SMS_VR_WINDOW_POPOUT", num(d.windowPopout).c_str());
        panelSet("SMS_VR_WINDOW_LIFT", "0");
        panelSet("SMS_VR_HUD_WINDOW", "default");
    } else if (!strcmp(what, "reset_table")) {
        const VrSettings d;
        panelSet("SMS_VR_TABLE_X", "0");
        panelSet("SMS_VR_TABLE_YAW", "0");
        panelSet("SMS_VR_TABLE_DISTANCE", num(d.tableDistance).c_str());
        panelSet("SMS_VR_TABLE_HEIGHT", num(d.tableHeight).c_str());
        panelSet("SMS_VR_HUD_TABLE", "default");
    } else if (!strcmp(what, "reset_immersive")) {
        const VrSettings d;
        panelSet("SMS_VR_DIORAMA_X", "0");
        panelSet("SMS_VR_DIORAMA_YAW", "0");
        panelSet("SMS_VR_DIORAMA_DISTANCE", num(d.dioramaDistance).c_str());
        panelSet("SMS_VR_DIORAMA_HEIGHT", num(d.dioramaHeight).c_str());
        panelSet("SMS_VR_WORLD_SCALE", "100");
        panelSet("SMS_VR_HUD_IMMERSIVE", "default");
    }
}

bool ok(XrResult r, const char* what) {
    if (XR_SUCCEEDED(r)) return true;
    char name[XR_MAX_RESULT_STRING_SIZE] = "";
    if (s_xr.instance) xrResultToString(s_xr.instance, r, name);
    logmsg("OpenXR: %s failed: %d %s", what, int(r), name);
    return false;
}

XrPath toPath(const char* s) {
    XrPath p = XR_NULL_PATH;
    xrStringToPath(s_xr.instance, s, &p);
    return p;
}

bool hasExtension(const std::vector<XrExtensionProperties>& exts, const char* name) {
    for (const XrExtensionProperties& e : exts)
        if (!strcmp(e.extensionName, name)) return true;
    return false;
}

GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint okc = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &okc);
    if (!okc) {
        char log[1024] = "";
        glGetShaderInfoLog(s, sizeof log, nullptr, log);
        logmsg("OpenXR: screen copy shader: %s", log);
    }
    return s;
}

// Copies the picture into a swapchain image.  An sRGB swapchain encodes what
// is written, and the game's colours are already sRGB-encoded: they are
// decoded first, so the image holds them unchanged.
bool initCopy() {
    static const char* vs = R"(#version 300 es
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
    static const char* fs = R"(#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform int u_linear;
uniform int u_flip;   // the picture's row 0 is its top (the HUD)
uniform int u_alpha;  // keep the alpha (the HUD, premultiplied)
uniform int u_masked;  // the tabletop: u_mask (row 0 the top) is the alpha, premultiplied
uniform sampler2D u_mask;
uniform vec3 u_bg;     // the tabletop: the EFB's clear colour, under translucent draws over nothing
// the window: the line of sight of the pixel in the window's space (O + t M (uv, 1)), and the window's half size;
// what is not seen through the window is see-through
uniform int u_window;
uniform mat3 u_winM;
uniform vec3 u_winO;
uniform vec2 u_winHalf;
uniform vec2 u_src;   // the picture's used part, from its corner (1, 1: all of it)
in vec2 v_uv;
out vec4 o_color;
void main() {
    if (u_window != 0) {
        vec3 d = u_winM * vec3(v_uv, 1.0);
        bool inside = false;
        if (d.z < -1e-6) {
            float t = -u_winO.z / d.z;
            vec2 q = u_winO.xy + t * d.xy;
            inside = t > 0.0 && abs(q.x) <= u_winHalf.x && abs(q.y) <= u_winHalf.y;
        }
        // what comes out of it (u_window 2: the display copy's mask, 1 in front of its plane)
        if (!inside && u_window == 2) inside = texture(u_mask, vec2(v_uv.x, 1.0 - v_uv.y)).r > 0.5;
        if (!inside) {
            o_color = vec4(0.0);
            return;
        }
    }
    vec4 t = texture(u_tex, (u_flip != 0 ? vec2(v_uv.x, 1.0 - v_uv.y) : v_uv) * u_src);
    vec3 c = t.rgb;
    vec2 m = vec2(1.0, 0.0);
    if (u_masked != 0) {
        m = texture(u_mask, vec2(v_uv.x, 1.0 - v_uv.y)).rg;
        // only translucent draws (water) over nothing of the level: their own colour, without the
        // clear colour they were blended over, for the room to show through them instead
        if (m.g > 0.5) c = clamp((c - (1.0 - m.r) * u_bg) / max(m.r, 1.0 / 255.0), 0.0, 1.0);
    }
    if (u_linear != 0)
        c = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
    if (u_masked != 0) {
        o_color = vec4(c * m.r, m.r);
        return;
    }
    o_color = vec4(c, u_alpha != 0 ? t.a : 1.0);
}
)";
    GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
    s_xr.copyProg = glCreateProgram();
    glAttachShader(s_xr.copyProg, v);
    glAttachShader(s_xr.copyProg, f);
    glLinkProgram(s_xr.copyProg);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint linked = 0;
    glGetProgramiv(s_xr.copyProg, GL_LINK_STATUS, &linked);
    if (!linked) return false;
    glUseProgram(s_xr.copyProg);
    glUniform1i(glGetUniformLocation(s_xr.copyProg, "u_tex"), 0);
    s_xr.copyULinear = glGetUniformLocation(s_xr.copyProg, "u_linear");
    s_xr.copyUFlip = glGetUniformLocation(s_xr.copyProg, "u_flip");
    s_xr.copyUAlpha = glGetUniformLocation(s_xr.copyProg, "u_alpha");
    s_xr.copyUMasked = glGetUniformLocation(s_xr.copyProg, "u_masked");
    s_xr.copyUBg = glGetUniformLocation(s_xr.copyProg, "u_bg");
    s_xr.copyUWindow = glGetUniformLocation(s_xr.copyProg, "u_window");
    s_xr.copyUWinM = glGetUniformLocation(s_xr.copyProg, "u_winM");
    s_xr.copyUWinO = glGetUniformLocation(s_xr.copyProg, "u_winO");
    s_xr.copyUWinHalf = glGetUniformLocation(s_xr.copyProg, "u_winHalf");
    s_xr.copyUSrc = glGetUniformLocation(s_xr.copyProg, "u_src");
    glUniform2f(s_xr.copyUSrc, 1.0f, 1.0f);
    glUniform1i(glGetUniformLocation(s_xr.copyProg, "u_mask"), 1);

    // the right eye's picture only with stereoscopic 3D (gx_render's right eye EFB)
    const int pictures = stereoAvailable() ? 2 : 1;
    bool complete = true;
    for (int i = 0; i < pictures; i++) {
        glGenTextures(1, &s_xr.pictureTex[i]);
        glBindTexture(GL_TEXTURE_2D, s_xr.pictureTex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, s_eyeW, s_eyeH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glGenFramebuffers(1, &s_xr.pictureFbo[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, s_xr.pictureFbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_xr.pictureTex[i], 0);
        complete = complete && glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glcInvalidate();
    return complete;
}

bool initInstance() {
    PFN_xrInitializeLoaderKHR initLoader = nullptr;
    if (!ok(xrGetInstanceProcAddr(XR_NULL_HANDLE, "xrInitializeLoaderKHR", (PFN_xrVoidFunction*)&initLoader),
            "xrGetInstanceProcAddr(xrInitializeLoaderKHR)") || !initLoader)
        return false;
    JNIEnv* env = (JNIEnv*)SDL_AndroidGetJNIEnv();
    jobject activity = (jobject)SDL_AndroidGetActivity();
    if (!env || !activity) {
        logmsg("OpenXR: no Android activity");
        return false;
    }
    JavaVM* vm = nullptr;
    env->GetJavaVM(&vm);
    // kept for the whole run: the loader and the runtime hold on to it
    jobject activityRef = env->NewGlobalRef(activity);
    env->DeleteLocalRef(activity);

    XrLoaderInitInfoAndroidKHR loaderInfo{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
    loaderInfo.applicationVM = vm;
    loaderInfo.applicationContext = activityRef;
    if (!ok(initLoader((const XrLoaderInitInfoBaseHeaderKHR*)&loaderInfo), "xrInitializeLoaderKHR")) return false;

    uint32_t count = 0;
    if (!ok(xrEnumerateInstanceExtensionProperties(nullptr, 0, &count, nullptr), "xrEnumerateInstanceExtensionProperties"))
        return false;
    std::vector<XrExtensionProperties> exts(count, {XR_TYPE_EXTENSION_PROPERTIES});
    xrEnumerateInstanceExtensionProperties(nullptr, count, &count, exts.data());
    if (!hasExtension(exts, XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME)) {
        logmsg("OpenXR: the runtime has no OpenGL ES support");
        return false;
    }
    std::vector<const char*> enable = {XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME,
                                       XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME};
    s_xr.hasRefreshRate = hasExtension(exts, XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
    if (s_xr.hasRefreshRate) enable.push_back(XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
    s_xr.hasPassthrough = hasExtension(exts, XR_FB_PASSTHROUGH_EXTENSION_NAME);
    if (s_xr.hasPassthrough) enable.push_back(XR_FB_PASSTHROUGH_EXTENSION_NAME);
    s_xr.hasPerfSettings = hasExtension(exts, XR_EXT_PERFORMANCE_SETTINGS_EXTENSION_NAME);
    if (s_xr.hasPerfSettings) enable.push_back(XR_EXT_PERFORMANCE_SETTINGS_EXTENSION_NAME);
    s_xr.hasLayerSettings = hasExtension(exts, XR_FB_COMPOSITION_LAYER_SETTINGS_EXTENSION_NAME);
    if (s_xr.hasLayerSettings) enable.push_back(XR_FB_COMPOSITION_LAYER_SETTINGS_EXTENSION_NAME);
    s_xr.hasRecommendedRes = hasExtension(exts, XR_META_RECOMMENDED_LAYER_RESOLUTION_EXTENSION_NAME);
    if (s_xr.hasRecommendedRes) enable.push_back(XR_META_RECOMMENDED_LAYER_RESOLUTION_EXTENSION_NAME);

    XrInstanceCreateInfoAndroidKHR android{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
    android.applicationVM = vm;
    android.applicationActivity = activityRef;
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    ci.next = &android;
    strcpy(ci.applicationInfo.applicationName, "Sunshine Quest");
    ci.applicationInfo.applicationVersion = 1;
    strcpy(ci.applicationInfo.engineName, "Mareshine");
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    ci.enabledExtensionCount = uint32_t(enable.size());
    ci.enabledExtensionNames = enable.data();
    if (!ok(xrCreateInstance(&ci, &s_xr.instance), "xrCreateInstance")) return false;
    if (s_xr.hasRecommendedRes)
        xrGetInstanceProcAddr(s_xr.instance, "xrGetRecommendedLayerResolutionMETA",
                              (PFN_xrVoidFunction*)&s_xr.getRecommendedRes);
    logmsg("OpenXR: Super Resolution %d, recommended layer resolution %d", s_xr.hasLayerSettings,
           s_xr.getRecommendedRes != nullptr);

    XrSystemGetInfo sys{XR_TYPE_SYSTEM_GET_INFO};
    sys.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if (!ok(xrGetSystem(s_xr.instance, &sys, &s_xr.system), "xrGetSystem")) return false;
    XrSystemProperties props{XR_TYPE_SYSTEM_PROPERTIES};
    xrGetSystemProperties(s_xr.instance, s_xr.system, &props);
    logmsg("OpenXR: %s", props.systemName);
    return true;
}

XrAction makeAction(const char* name, XrActionType type, bool bothHands) {
    XrActionCreateInfo ci{XR_TYPE_ACTION_CREATE_INFO};
    strcpy(ci.actionName, name);
    strcpy(ci.localizedActionName, name);
    ci.actionType = type;
    if (bothHands) {
        ci.countSubactionPaths = 2;
        ci.subactionPaths = s_xr.hands;
    }
    XrAction act = XR_NULL_HANDLE;
    ok(xrCreateAction(s_xr.actionSet, &ci, &act), name);
    return act;
}

// Touch to GameCube: left stick = control stick, right stick = C-stick,
// A/B/X/Y as labelled, triggers = L and R (analog, so FLUDD sprays as hard as
// the trigger is pressed), right grip = Z, the menu button = Start.
bool initActions() {
    XrActionSetCreateInfo si{XR_TYPE_ACTION_SET_CREATE_INFO};
    strcpy(si.actionSetName, "gamecube");
    strcpy(si.localizedActionSetName, "GameCube controller");
    if (!ok(xrCreateActionSet(s_xr.instance, &si, &s_xr.actionSet), "xrCreateActionSet")) return false;
    s_xr.hands[0] = toPath("/user/hand/left");
    s_xr.hands[1] = toPath("/user/hand/right");
    s_xr.move = makeAction("move", XR_ACTION_TYPE_VECTOR2F_INPUT, false);
    s_xr.camera = makeAction("camera", XR_ACTION_TYPE_VECTOR2F_INPUT, false);
    s_xr.a = makeAction("a", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.b = makeAction("b", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.x = makeAction("x", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.y = makeAction("y", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.z = makeAction("z", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.start = makeAction("start", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.trigL = makeAction("trigger_l", XR_ACTION_TYPE_FLOAT_INPUT, false);
    s_xr.trigR = makeAction("trigger_r", XR_ACTION_TYPE_FLOAT_INPUT, false);
    s_xr.rumble = makeAction("rumble", XR_ACTION_TYPE_VIBRATION_OUTPUT, true);
    s_xr.gripL = makeAction("grip_l", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.handPose = makeAction("hand_pose", XR_ACTION_TYPE_POSE_INPUT, true);
    s_xr.aimPose = makeAction("aim_pose", XR_ACTION_TYPE_POSE_INPUT, true);
    s_xr.thumbL = makeAction("thumb_l", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    s_xr.thumbR = makeAction("thumb_r", XR_ACTION_TYPE_BOOLEAN_INPUT, false);

    const struct { XrAction act; const char* path; } binds[] = {
        {s_xr.move, "/user/hand/left/input/thumbstick"},
        {s_xr.camera, "/user/hand/right/input/thumbstick"},
        {s_xr.a, "/user/hand/right/input/a/click"},
        {s_xr.b, "/user/hand/right/input/b/click"},
        {s_xr.x, "/user/hand/left/input/x/click"},
        {s_xr.y, "/user/hand/left/input/y/click"},
        {s_xr.z, "/user/hand/right/input/squeeze/value"},
        {s_xr.start, "/user/hand/left/input/menu/click"},
        {s_xr.trigL, "/user/hand/left/input/trigger/value"},
        {s_xr.trigR, "/user/hand/right/input/trigger/value"},
        {s_xr.rumble, "/user/hand/left/output/haptic"},
        {s_xr.rumble, "/user/hand/right/output/haptic"},
        {s_xr.gripL, "/user/hand/left/input/squeeze/value"},
        {s_xr.handPose, "/user/hand/left/input/grip/pose"},
        {s_xr.handPose, "/user/hand/right/input/grip/pose"},
        {s_xr.aimPose, "/user/hand/left/input/aim/pose"},
        {s_xr.thumbL, "/user/hand/left/input/thumbstick/click"},
        {s_xr.thumbR, "/user/hand/right/input/thumbstick/click"},
        {s_xr.aimPose, "/user/hand/right/input/aim/pose"},
    };
    std::vector<XrActionSuggestedBinding> suggested;
    for (const auto& b : binds) suggested.push_back({b.act, toPath(b.path)});
    XrInteractionProfileSuggestedBinding sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
    sb.interactionProfile = toPath("/interaction_profiles/oculus/touch_controller");
    sb.countSuggestedBindings = uint32_t(suggested.size());
    sb.suggestedBindings = suggested.data();
    if (!ok(xrSuggestInteractionProfileBindings(s_xr.instance, &sb), "xrSuggestInteractionProfileBindings")) return false;

    XrSessionActionSetsAttachInfo ai{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    ai.countActionSets = 1;
    ai.actionSets = &s_xr.actionSet;
    if (!ok(xrAttachSessionActionSets(s_xr.session, &ai), "xrAttachSessionActionSets")) return false;
    // the hands where they hold the controllers, for the tabletop's grips (none: no resizing by hand)
    for (int i = 0; i < 2; i++) {
        XrActionSpaceCreateInfo ci{XR_TYPE_ACTION_SPACE_CREATE_INFO};
        ci.action = s_xr.handPose;
        ci.subactionPath = s_xr.hands[i];
        ci.poseInActionSpace.orientation.w = 1.0f;
        if (!ok(xrCreateActionSpace(s_xr.session, &ci, &s_xr.handSpaces[i]), "xrCreateActionSpace"))
            s_xr.handSpaces[i] = XR_NULL_HANDLE;
        ci.action = s_xr.aimPose;
        if (!ok(xrCreateActionSpace(s_xr.session, &ci, &s_xr.aimSpaces[i]), "xrCreateActionSpace (aim)"))
            s_xr.aimSpaces[i] = XR_NULL_HANDLE;
    }
    return true;
}

bool initSession() {
    PFN_xrGetOpenGLESGraphicsRequirementsKHR getReqs = nullptr;
    xrGetInstanceProcAddr(s_xr.instance, "xrGetOpenGLESGraphicsRequirementsKHR", (PFN_xrVoidFunction*)&getReqs);
    if (!getReqs) return false;
    XrGraphicsRequirementsOpenGLESKHR reqs{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
    if (!ok(getReqs(s_xr.instance, s_xr.system, &reqs), "xrGetOpenGLESGraphicsRequirementsKHR")) return false;

    // the SDL window's context, current on this (the game's) thread
    EGLDisplay display = eglGetCurrentDisplay();
    EGLContext context = eglGetCurrentContext();
    EGLint configId = 0, n = 0;
    EGLConfig config = nullptr;
    eglQueryContext(display, context, EGL_CONFIG_ID, &configId);
    const EGLint attr[] = {EGL_CONFIG_ID, configId, EGL_NONE};
    eglChooseConfig(display, attr, &config, 1, &n);
    if (context == EGL_NO_CONTEXT || n < 1) {
        logmsg("OpenXR: no current EGL context");
        return false;
    }
    XrGraphicsBindingOpenGLESAndroidKHR binding{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
    binding.display = display;
    binding.config = config;
    binding.context = context;
    XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
    sci.next = &binding;
    sci.systemId = s_xr.system;
    if (!ok(xrCreateSession(s_xr.instance, &sci, &s_xr.session), "xrCreateSession")) return false;

    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    rs.poseInReferenceSpace.orientation.w = 1.0f;
    if (!ok(xrCreateReferenceSpace(s_xr.session, &rs, &s_xr.space), "xrCreateReferenceSpace")) return false;
    {
        XrReferenceSpaceCreateInfo st = rs;
        st.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_STAGE;
        if (XR_FAILED(xrCreateReferenceSpace(s_xr.session, &st, &s_xr.stageSpace))) s_xr.stageSpace = XR_NULL_HANDLE;
    }

    // the eyes' image size (s_eyeW)
    {
        XrViewConfigurationView vc[2] = {{XR_TYPE_VIEW_CONFIGURATION_VIEW}, {XR_TYPE_VIEW_CONFIGURATION_VIEW}};
        uint32_t nv = 0;
        if (XR_SUCCEEDED(xrEnumerateViewConfigurationViews(s_xr.instance, s_xr.system,
                                                           XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 2, &nv, vc)) &&
            nv >= 1 && vc[0].recommendedImageRectWidth > 0) {
            const float k = s_xr.vr.eyeScale;
            int w = int(lroundf(float(vc[0].recommendedImageRectWidth) * k)) & ~1;
            int h = int(lroundf(float(vc[0].recommendedImageRectHeight) * k)) & ~1;
            w = std::max(w, kScreenW);
            h = std::max(h, kScreenW * 9 / 16);
            if (vc[0].maxImageRectWidth) w = std::min(w, int(vc[0].maxImageRectWidth));
            if (vc[0].maxImageRectHeight) h = std::min(h, int(vc[0].maxImageRectHeight));
            s_eyeW = w;
            s_eyeH = h;
            s_scrW = w;
            s_scrH = std::min(h, w * 9 / 16) & ~1;
            s_scrY = (h - s_scrH) / 2;
            logmsg("OpenXR: eye images %dx%d (recommended %ux%u times %.2f), the screen's part %dx%d", w, h,
                   vc[0].recommendedImageRectWidth, vc[0].recommendedImageRectHeight, k, s_scrW, s_scrH);
            s_xr.recBaseW = vc[0].recommendedImageRectWidth;
        }
    }
    uint32_t fmtCount = 0;
    xrEnumerateSwapchainFormats(s_xr.session, 0, &fmtCount, nullptr);
    std::vector<int64_t> fmts(fmtCount);
    xrEnumerateSwapchainFormats(s_xr.session, fmtCount, &fmtCount, fmts.data());
    for (int64_t f : fmts) s_xr.srgb |= f == GL_SRGB8_ALPHA8;
    XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
    sc.format = s_xr.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
    sc.sampleCount = 1;
    sc.width = s_eyeW * 2;
    sc.height = s_eyeH;
    sc.faceCount = 1;
    sc.arraySize = 1;
    sc.mipCount = 1;
    if (!ok(xrCreateSwapchain(s_xr.session, &sc, &s_xr.swapchain), "xrCreateSwapchain")) return false;
    uint32_t imgCount = 0;
    xrEnumerateSwapchainImages(s_xr.swapchain, 0, &imgCount, nullptr);
    s_xr.images.assign(imgCount, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(s_xr.swapchain, imgCount, &imgCount,
                               (XrSwapchainImageBaseHeader*)s_xr.images.data());
    s_xr.imageFbos.assign(imgCount, 0);
    glGenFramebuffers(GLsizei(imgCount), s_xr.imageFbos.data());
    for (uint32_t i = 0; i < imgCount; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_xr.imageFbos[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_xr.images[i].image, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    logmsg("OpenXR: session ready, %dx%d per eye (%s), %u images", s_eyeW, s_eyeH,
           s_xr.srgb ? "sRGB" : "RGBA8", imgCount);
    return true;
}

// SMS_VR_REFRESH: the headset's refresh rate nearest at or below it (the
// lowest it has when all are above).
void setRefreshRate() {
    s_xr.appliedRefresh = s_xr.tvr.refresh;
    if (!s_xr.hasRefreshRate || s_xr.tvr.refresh <= 0) return;
    PFN_xrEnumerateDisplayRefreshRatesFB enumerate = nullptr;
    PFN_xrRequestDisplayRefreshRateFB request = nullptr;
    xrGetInstanceProcAddr(s_xr.instance, "xrEnumerateDisplayRefreshRatesFB", (PFN_xrVoidFunction*)&enumerate);
    xrGetInstanceProcAddr(s_xr.instance, "xrRequestDisplayRefreshRateFB", (PFN_xrVoidFunction*)&request);
    if (!enumerate || !request) return;
    uint32_t n = 0;
    if (XR_FAILED(enumerate(s_xr.session, 0, &n, nullptr)) || !n) return;
    std::vector<float> rates(n);
    enumerate(s_xr.session, n, &n, rates.data());
    float best = 0.0f, lowest = rates[0];
    for (float r : rates) {
        lowest = r < lowest ? r : lowest;
        if (r <= float(s_xr.tvr.refresh) + 0.5f && r > best) best = r;
    }
    if (best <= 0.0f) best = lowest;
    if (ok(request(s_xr.session, best), "xrRequestDisplayRefreshRateFB")) {
        logmsg("OpenXR: refresh rate %.0f Hz", best);
        s_refreshHz.store(best);  // what the adaptive draw distance can ask of the game (its thread's)
    }
}

// SMS_VR_CPU_BOOST (XR_EXT_performance_settings): the CPU at its boost level,
// for a game held back by the CPU sending draws. Off asks for nothing (the
// system's own level) unless it was boosted: then back to sustained high, as
// the extension has no way back to the system's default.
// The first time, the CPU and the GPU are asked for sustained high, as GalaxyQuest does: left alone, the system kept
// them as low as their use allows, and the frames waited on the clocks.
void setCpuBoost() {
    if (!s_xr.hasPerfSettings) return;
    if (!s_xr.perfRequested) {
        s_xr.perfRequested = true;
        PFN_xrPerfSettingsSetPerformanceLevelEXT set = nullptr;
        xrGetInstanceProcAddr(s_xr.instance, "xrPerfSettingsSetPerformanceLevelEXT", (PFN_xrVoidFunction*)&set);
        if (set) {
            const XrResult c = set(s_xr.session, XR_PERF_SETTINGS_DOMAIN_CPU_EXT, XR_PERF_SETTINGS_LEVEL_SUSTAINED_HIGH_EXT);
            const XrResult g = set(s_xr.session, XR_PERF_SETTINGS_DOMAIN_GPU_EXT, XR_PERF_SETTINGS_LEVEL_SUSTAINED_HIGH_EXT);
            logmsg("OpenXR: CPU and GPU sustained high requested (%d, %d)", int(c), int(g));
        }
    }
    if (s_xr.tvr.cpuBoost == s_xr.cpuBoosted) return;
    PFN_xrPerfSettingsSetPerformanceLevelEXT setLevel = nullptr;
    xrGetInstanceProcAddr(s_xr.instance, "xrPerfSettingsSetPerformanceLevelEXT", (PFN_xrVoidFunction*)&setLevel);
    if (!setLevel) return;
    const XrPerfSettingsLevelEXT level =
        s_xr.tvr.cpuBoost ? XR_PERF_SETTINGS_LEVEL_BOOST_EXT : XR_PERF_SETTINGS_LEVEL_SUSTAINED_HIGH_EXT;
    if (ok(setLevel(s_xr.session, XR_PERF_SETTINGS_DOMAIN_CPU_EXT, level), "xrPerfSettingsSetPerformanceLevelEXT")) {
        s_xr.cpuBoosted = s_xr.tvr.cpuBoost;
        logmsg("OpenXR: CPU level %s", s_xr.tvr.cpuBoost ? "boost" : "sustained high");
    }
}

// SMS_VR_PASSTHROUGH: the cameras' view of the room as the bottom layer,
// started and paused as the setting changes.  True while it is showing.
// Always under the tabletop; never in immersive VR (the level all around,
// the room would show through its sky); the setting for the screen and the window.
bool updatePassthrough() {
    const Mode m = modeOf(s_xr.tvr);
    const bool want = (m == kModeTable || (s_xr.tvr.passthrough && m != kModeImmersive)) && s_xr.hasPassthrough;
    if (want == s_xr.passthroughRunning) return want;
    if (want && !s_xr.passthrough) {
        PFN_xrCreatePassthroughFB create = nullptr;
        PFN_xrCreatePassthroughLayerFB createLayer = nullptr;
        xrGetInstanceProcAddr(s_xr.instance, "xrCreatePassthroughFB", (PFN_xrVoidFunction*)&create);
        xrGetInstanceProcAddr(s_xr.instance, "xrCreatePassthroughLayerFB", (PFN_xrVoidFunction*)&createLayer);
        XrPassthroughCreateInfoFB pci{XR_TYPE_PASSTHROUGH_CREATE_INFO_FB};
        pci.flags = XR_PASSTHROUGH_IS_RUNNING_AT_CREATION_BIT_FB;
        if (!create || !createLayer || !ok(create(s_xr.session, &pci, &s_xr.passthrough), "xrCreatePassthroughFB")) {
            s_xr.hasPassthrough = false;
            return false;
        }
        XrPassthroughLayerCreateInfoFB lci{XR_TYPE_PASSTHROUGH_LAYER_CREATE_INFO_FB};
        lci.passthrough = s_xr.passthrough;
        lci.flags = XR_PASSTHROUGH_IS_RUNNING_AT_CREATION_BIT_FB;
        lci.purpose = XR_PASSTHROUGH_LAYER_PURPOSE_RECONSTRUCTION_FB;
        if (!ok(createLayer(s_xr.session, &lci, &s_xr.passthroughLayer), "xrCreatePassthroughLayerFB")) {
            s_xr.hasPassthrough = false;
            return false;
        }
        s_xr.passthroughRunning = true;
        logmsg("OpenXR: passthrough on");
        return true;
    }
    PFN_xrPassthroughStartFB start = nullptr;
    PFN_xrPassthroughPauseFB pause = nullptr;
    PFN_xrPassthroughLayerResumeFB resumeLayer = nullptr;
    PFN_xrPassthroughLayerPauseFB pauseLayer = nullptr;
    xrGetInstanceProcAddr(s_xr.instance, "xrPassthroughStartFB", (PFN_xrVoidFunction*)&start);
    xrGetInstanceProcAddr(s_xr.instance, "xrPassthroughPauseFB", (PFN_xrVoidFunction*)&pause);
    xrGetInstanceProcAddr(s_xr.instance, "xrPassthroughLayerResumeFB", (PFN_xrVoidFunction*)&resumeLayer);
    xrGetInstanceProcAddr(s_xr.instance, "xrPassthroughLayerPauseFB", (PFN_xrVoidFunction*)&pauseLayer);
    if (!start || !pause || !resumeLayer || !pauseLayer) return false;
    if (want) {
        start(s_xr.passthrough);
        resumeLayer(s_xr.passthroughLayer);
    } else {
        pauseLayer(s_xr.passthroughLayer);
        pause(s_xr.passthrough);
    }
    s_xr.passthroughRunning = want;
    logmsg("OpenXR: passthrough %s", want ? "on" : "off");
    return want;
}

// settings.txt again when it changed (checked about once a second): the
// screen, the 3D, the refresh rate, the CPU boost and the draw distances can
// be set while playing.
void readSettings(bool force) {
    if (!force && ++s_xr.settingsCheck % 60) return;
    if (!force && s_xr.adjusting) return;  // what the grips set is saved when they let go
    const char* path = getenv("SMS_SETTINGS");
    struct stat st;
    if (!path || stat(path, &st) != 0) return;
    if (!force && st.st_mtime == s_xr.settingsTime) return;
    s_xr.settingsTime = st.st_mtime;
    FILE* f = fopen(path, "r");
    if (!f) return;
    const int refresh = s_xr.vr.refresh;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char* eq = strchr(line, '=');
        if (!eq || strncmp(line, "SMS_VR_", 7)) continue;
        *eq = 0;
        char* key = line;
        char* v = eq + 1;
        for (char* c = eq - 1; c >= key && (*c == ' ' || *c == '\t'); c--) *c = 0;
        while (*v == ' ' || *v == '\t') v++;
        for (char* c = v + strlen(v) - 1; c >= v && (*c == '\n' || *c == '\r' || *c == ' ' || *c == '\t'); c--) *c = 0;
        applySetting(s_xr.vr, key, v);
    }
    fclose(f);
    (void)refresh;  // the session's own settings (refresh rate, CPU boost): the XR thread, from the next slot
}

// Settings changed in the headset (the panel, the grips) into settings.txt for the next time: their `name = value`
// lines changed in place (added at the end when there are none), every other line kept as it is. Written beside it
// and renamed over it, so the game and the launcher never read half a file.
void saveSettings(const std::vector<std::pair<std::string, std::string>>& kv) {
    const char* path = getenv("SMS_SETTINGS");
    if (!path || kv.empty()) return;
    std::vector<bool> done(kv.size(), false);
    std::vector<std::string> lines;
    if (FILE* f = fopen(path, "r")) {
        char buf[1024];
        while (fgets(buf, sizeof buf, f)) lines.push_back(buf);
        fclose(f);
    }
    for (std::string& l : lines) {
        const size_t a = l.find_first_not_of(" \t");
        if (a == std::string::npos || l[a] == '#') continue;
        const size_t eq = l.find('=', a);
        if (eq == std::string::npos) continue;
        size_t b = eq;
        while (b > a && (l[b - 1] == ' ' || l[b - 1] == '\t')) b--;
        const std::string key = l.substr(a, b - a);
        for (size_t i = 0; i < kv.size(); i++)
            if (key == kv[i].first) {
                l = key + " = " + kv[i].second + "\n";
                done[i] = true;
            }
    }
    for (size_t i = 0; i < kv.size(); i++) {
        if (done[i]) continue;
        if (!lines.empty() && !lines.back().empty() && lines.back().back() != '\n') lines.back() += "\n";
        lines.push_back(kv[i].first + " = " + kv[i].second + "\n");
    }
    const std::string tmp = std::string(path) + ".tmp";
    FILE* f = fopen(tmp.c_str(), "w");
    if (!f) {
        logmsg("OpenXR: cannot write %s", tmp.c_str());
        return;
    }
    bool written = true;
    for (const std::string& l : lines) written = written && fputs(l.c_str(), f) >= 0;
    written = fflush(f) == 0 && written;
    fsync(fileno(f));
    written = fclose(f) == 0 && written;
    if (!written || rename(tmp.c_str(), path) != 0) {
        logmsg("OpenXR: cannot save the settings to %s", path);
        remove(tmp.c_str());
        return;
    }
    struct stat st;
    if (stat(path, &st) == 0) s_xr.settingsTime = st.st_mtime;  // already applied: no need to read it again
    logmsg("OpenXR: %d setting(s) saved (%s = %s ...)", int(kv.size()), kv[0].first.c_str(), kv[0].second.c_str());
}

// A mode's place, size and world as the grips left them
void savePlace(int mode) {
    const Mode m = Mode(mode);
    std::vector<std::pair<std::string, std::string>> kv;
    for (const char* k : placeKeys(m)) kv.emplace_back(k, settingValue(s_xr.vr, k));
    saveSettings(kv);
}

// The panel's changes, on the game thread at a present: into its settings, and saved
void applyPanelChanges() {
    std::vector<std::pair<std::string, std::string>> ch;
    {
        std::lock_guard<std::mutex> lk(s_changeLock);
        ch.swap(s_changes);
    }
    if (ch.empty()) return;
    for (const auto& c : ch) applySetting(s_xr.vr, c.first.c_str(), c.second.c_str());
    saveSettings(ch);
}

// The eyes, where the runtime puts them, and the distance between them.
void updateIpd() {
    XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
    li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    li.displayTime = s_xr.gameTime;
    li.space = s_xr.space;
    XrViewState vs{XR_TYPE_VIEW_STATE};
    XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    uint32_t n = 0;
    s_xr.viewsValid = false;
    if (XR_FAILED(xrLocateViews(s_xr.session, &li, &vs, 2, &n, views)) || n != 2) return;
    if (!(vs.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT) ||
        !(vs.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT))
        return;
    s_xr.views[0] = views[0];
    s_xr.views[1] = views[1];
    s_xr.viewsValid = true;
    const XrVector3f& a = views[0].pose.position;
    const XrVector3f& b = views[1].pose.position;
    float d = sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
    if (d > 0.04f && d < 0.09f) s_xr.ipd = d;
}

// An eye's GL projection (column-major) from its field of view.
void eyeProjection(const XrFovf& fov, float nearZ, float farZ, float m[16]) {
    const float l = tanf(fov.angleLeft), r = tanf(fov.angleRight), u = tanf(fov.angleUp), d = tanf(fov.angleDown);
    memset(m, 0, 16 * sizeof(float));
    m[0] = 2.0f / (r - l);
    m[8] = (r + l) / (r - l);
    m[5] = 2.0f / (u - d);
    m[9] = (u + d) / (u - d);
    m[10] = -(farZ + nearZ) / (farZ - nearZ);
    m[14] = -2.0f * farZ * nearZ / (farZ - nearZ);
    m[11] = -1.0f;
}

// Eye-from-stage (column-major): the inverse of the eye's pose.
void eyeView(const XrPosef& pose, float m[16]) {
    const float x = pose.orientation.x, y = pose.orientation.y, z = pose.orientation.z, w = pose.orientation.w;
    // the pose's rotation R (rows)
    const float R[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                           {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                           {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
    const float p[3] = {pose.position.x, pose.position.y, pose.position.z};
    memset(m, 0, 16 * sizeof(float));
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) m[j * 4 + i] = R[j][i];  // R^T
        m[12 + i] = -(R[0][i] * p[0] + R[1][i] * p[1] + R[2][i] * p[2]);
    }
    m[15] = 1.0f;
}

// The tabletop: an eye's field of view just around the table (its top, what
// shows below it and room above for Mario's world) or the bubble (the box
// around it), so the whole picture is spent on it; the eye's own if it is
// beside or behind the eye. eyeView: eye-from-stage.
void tableFov(const float eyeView[16], const VrParams& p, XrFovf& fov) {
    float l = 1e9f, r = -1e9f, d = 1e9f, u = -1e9f;
    // room above: as high as the table is wide (Gelato Beach's tower and the bird over it were cut at 0.6)
    float yLow = -p.height - p.below, yHigh = -p.height + 1.0f * std::max(p.halfX, p.halfZ);
    if (p.sphere) {
        yLow = -p.height - p.drop - p.halfX;
        yHigh = -p.height - p.drop + p.halfX;
    }
    for (int i = 0; i < 8; i++) {
        const float sx = (i & 1 ? p.halfX : -p.halfX);
        const float sy = i & 2 ? yHigh : yLow;
        const float sz = -p.distance + (i & 4 ? p.halfZ : -p.halfZ);
        const float x = eyeView[0] * sx + eyeView[4] * sy + eyeView[8] * sz + eyeView[12];
        const float y = eyeView[1] * sx + eyeView[5] * sy + eyeView[9] * sz + eyeView[13];
        const float z = eyeView[2] * sx + eyeView[6] * sy + eyeView[10] * sz + eyeView[14];
        if (z > -0.05f) return;  // a corner beside or behind the eye: its whole view
        l = std::min(l, x / -z);
        r = std::max(r, x / -z);
        d = std::min(d, y / -z);
        u = std::max(u, y / -z);
    }
    // a margin for the head moving before the frame is shown, and never wider than the eye sees
    const float mx = 0.06f * (r - l), my = 0.08f * (u - d);
    l = std::max(l - mx, tanf(fov.angleLeft));
    r = std::min(r + mx, tanf(fov.angleRight));
    d = std::max(d - my, tanf(fov.angleDown));
    u = std::min(u + my, tanf(fov.angleUp));
    if (r - l < 0.05f || u - d < 0.05f) return;  // the table is out of sight: the eye's view
    fov.angleLeft = atanf(l);
    fov.angleRight = atanf(r);
    fov.angleDown = atanf(d);
    fov.angleUp = atanf(u);
}

// The window: an eye's field of view just around the window (its four corners; what comes out of it is in front
// of them, inside the same lines of sight), with the eye's own orientation; the eye's own if a corner is beside or
// behind it. eyeView: eye-from-window (the window's middle at the origin, +z toward the player).
void windowFov(const float eyeView[16], const float half[2], float popout, XrFovf& fov) {
    float l = 1e9f, r = -1e9f, d = 1e9f, u = -1e9f;
    // its corners, and the pop-out's half cylinder every 30 degrees
    const int n = popout > 0.0f ? 14 : 4;
    for (int i = 0; i < n; i++) {
        const float sy = i & 1 ? half[1] : -half[1];
        float sx, sz = 0.0f;
        if (i < 4) {
            sx = i & 2 ? half[0] : -half[0];
        } else {
            const float a = float((i - 4) / 2 + 1) * 0.5235988f;
            sx = half[0] * cosf(a);
            sz = popout * sinf(a);
        }
        const float x = eyeView[0] * sx + eyeView[4] * sy + eyeView[8] * sz + eyeView[12];
        const float y = eyeView[1] * sx + eyeView[5] * sy + eyeView[9] * sz + eyeView[13];
        const float z = eyeView[2] * sx + eyeView[6] * sy + eyeView[10] * sz + eyeView[14];
        if (z > -0.05f) return;
        l = std::min(l, x / -z);
        r = std::max(r, x / -z);
        d = std::min(d, y / -z);
        u = std::max(u, y / -z);
    }
    const float mx = 0.04f * (r - l), my = 0.04f * (u - d);
    l = std::max(l - mx, tanf(fov.angleLeft));
    r = std::min(r + mx, tanf(fov.angleRight));
    d = std::max(d - my, tanf(fov.angleDown));
    u = std::min(u + my, tanf(fov.angleUp));
    if (r - l < 0.02f || u - d < 0.02f) return;  // out of sight: the eye's view (all of it masked)
    fov.angleLeft = atanf(l);
    fov.angleRight = atanf(r);
    fov.angleDown = atanf(d);
    fov.angleUp = atanf(u);
}

// The diorama's HUD panel: a swapchain the size of the HUD target.
bool initHudSwapchain(int w, int h) {
    if (s_xr.hudSwapchain) return true;
    XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
    sc.format = s_xr.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
    sc.sampleCount = 1;
    sc.width = uint32_t(w);
    sc.height = uint32_t(h);
    sc.faceCount = 1;
    sc.arraySize = 1;
    sc.mipCount = 1;
    if (!ok(xrCreateSwapchain(s_xr.session, &sc, &s_xr.hudSwapchain), "xrCreateSwapchain (HUD)")) return false;
    uint32_t n = 0;
    xrEnumerateSwapchainImages(s_xr.hudSwapchain, 0, &n, nullptr);
    s_xr.hudImages.assign(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(s_xr.hudSwapchain, n, &n, (XrSwapchainImageBaseHeader*)s_xr.hudImages.data());
    s_xr.hudFbos.assign(n, 0);
    glGenFramebuffers(GLsizei(n), s_xr.hudFbos.data());
    for (uint32_t i = 0; i < n; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_xr.hudFbos[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_xr.hudImages[i].image, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    s_xr.hudW = w;
    s_xr.hudAspect = float(h) / float(w);
    s_xr.hudH = h;
    return true;
}

void pollEvents() {
    XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
    while (xrPollEvent(s_xr.instance, &ev) == XR_SUCCESS) {
        if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
            const auto& sc = *reinterpret_cast<XrEventDataSessionStateChanged*>(&ev);
            s_xr.state = sc.state;
            logmsg("OpenXR: session state %d", int(sc.state));
            switch (sc.state) {
            case XR_SESSION_STATE_READY: {
                XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                s_xr.running = ok(xrBeginSession(s_xr.session, &bi), "xrBeginSession");
                if (s_xr.running) {
                    setRefreshRate();
                    s_xr.cpuBoosted = false;  // a new session starts at the system's level
                    setCpuBoost();
                }
                break;
            }
            case XR_SESSION_STATE_STOPPING:
                xrEndSession(s_xr.session);
                s_xr.running = false;
                break;
            case XR_SESSION_STATE_EXITING:
            case XR_SESSION_STATE_LOSS_PENDING: {
                // the player quit from the headset's menu
                s_xr.running = false;
                SDL_Event quit{};
                quit.type = SDL_QUIT;
                SDL_PushEvent(&quit);
                break;
            }
            default:
                break;
            }
            s_xr.focused = sc.state == XR_SESSION_STATE_FOCUSED;
        } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
            s_xr.running = false;
        }
        ev = {XR_TYPE_EVENT_DATA_BUFFER};
    }
}

bool getBool(XrAction act) {
    XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
    gi.action = act;
    XrActionStateBoolean st{XR_TYPE_ACTION_STATE_BOOLEAN};
    return XR_SUCCEEDED(xrGetActionStateBoolean(s_xr.session, &gi, &st)) && st.isActive && st.currentState;
}
float getFloat(XrAction act) {
    XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
    gi.action = act;
    XrActionStateFloat st{XR_TYPE_ACTION_STATE_FLOAT};
    return XR_SUCCEEDED(xrGetActionStateFloat(s_xr.session, &gi, &st)) && st.isActive ? st.currentState : 0.0f;
}
XrVector2f getVec2(XrAction act) {
    XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
    gi.action = act;
    XrActionStateVector2f st{XR_TYPE_ACTION_STATE_VECTOR2F};
    if (XR_SUCCEEDED(xrGetActionStateVector2f(s_xr.session, &gi, &st)) && st.isActive) return st.currentState;
    return {0.0f, 0.0f};
}
int stick(float v) { return int(v * 100.0f + (v < 0 ? -0.5f : 0.5f)); }
int trigger(float v) { return v <= 0 ? 0 : v >= 1 ? 255 : int(v * 255.0f + 0.5f); }

// A hand (the controller's grip) at the game's frame's display time; false when it is not tracked.
bool handPose(int i, XrPosef* pose) {
    XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
    if (!s_xr.handSpaces[i] || XR_FAILED(xrLocateSpace(s_xr.handSpaces[i], s_xr.space, s_xr.gameTime, &loc)) ||
        !(loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) ||
        !(loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT))
        return false;
    *pose = loc.pose;
    return true;
}

// A mode's size (what the two hands apart or together change): the window's width, the bubble's diameter or the
// table's width, the immersive world's scale.
float sizeOf(const VrSettings& vr, Mode m) {
    return m == kModeWindow ? vr.windowWidth : m == kModeTable ? (vr.sphere ? vr.bubbleSize : vr.tableWidth)
                                                               : vr.worldScale;
}
void setSize(VrSettings& vr, Mode m, float size, float depth0) {
    if (m == kModeWindow) {
        vr.windowWidth = clampf(size, 0.3f, 4.0f);
    } else if (m == kModeTable) {
        if (vr.sphere) {
            vr.bubbleSize = clampf(size, 0.3f, 4.0f);
        } else {
            const float w = clampf(size, 0.3f, 4.0f);
            vr.tableDepth = clampf(depth0 * w / std::max(0.01f, s_xr.size0), 0.3f, 4.0f);  // its shape kept
            vr.tableWidth = w;
        }
    } else if (m == kModeImmersive) {
        vr.worldScale = clampf(size, 0.1f, 10.0f);
    }
}
// The world in a mode bigger (k > 1) or smaller: the window's world, the table's (less of the level across it), the
// immersive one
void scaleWorld(VrSettings& vr, Mode m, float k) {
    if (m == kModeWindow) vr.windowScale = clampf(vr.windowScale * k, 0.1f, 10.0f);
    else if (m == kModeTable) vr.tableSpan = clampf(vr.tableSpan / k, 5.0f, 200.0f);
    else if (m == kModeImmersive) vr.worldScale = clampf(vr.worldScale * k, 0.1f, 10.0f);
}

// The grips, in the window, the tabletop and the immersive mode (the diorama shown), after Trasto's layout:
// - both grips: the hands hold it. It follows them (their middle; turned as the line between them turns, the window
//   also tilted as they tilt), and the hands apart or together make it bigger or smaller (the window's width, the
//   bubble's or the table's size, the immersive world).
// - the left grip and the right stick: the camera. Up or down, the camera higher or lower (the window: Mario lower
//   or higher in it; the table and the immersive world further below the eyes or nearer them); right or left, the
//   camera forward or back (Mario nearer or further).
// - the right grip and the right stick: up or down, the world bigger or smaller (twice or half a second at full
//   tilt); right or left, the window's pop-out further or less far toward the player.
// - both grips and both triggers: the hands hold the HUD's panel instead. It follows them as the window does
//   (moved, turned, tilted), and the hands apart or together make it bigger or smaller; it stays where it is left,
//   in the mode's frame (on the window, over the table, in the room).
// The right stick does not reach the game while a grip is held, nor the triggers while both are. Saved to
// settings.txt when both let go.
// stick: the right stick; trigL, trigR: the triggers; dt: seconds since the last input.
void placeGrips(bool gripL, bool gripR, float trigL, float trigR, XrVector2f stick, float dt, SmsXrPad& p) {
    Xr& x = s_xr;
    VrSettings& vr = x.vr;
    const Mode m = x.nextImmersive ? modeOf(vr) : kModeScreen;
    auto dead = [](float v) { return fabsf(v) > 0.2f ? (v - (v > 0 ? 0.2f : -0.2f)) / 0.8f : 0.0f; };
    if ((gripL || gripR) && m != kModeScreen && (!x.adjusting || x.adjustMode == m)) {
        const bool hudGrab = gripL && gripR && trigL > 0.5f && trigR > 0.5f;
        const int phase = hudGrab ? 4 : gripL && gripR ? 2 : gripL ? 1 : 3;
        if (!x.adjusting || x.phase != phase) {
            x.adjusting = true;
            x.adjustMode = m;
            x.phase = phase;
            x.grabbed = false;
        }
        const float sx = dead(stick.x), sy = dead(stick.y);
        if (phase == 4) {
            XrPosef hl, hr;
            if (handPose(0, &hl) && handPose(1, &hr)) {
                const XrVector3f mid = vscale(vadd(hl.position, hr.position), 0.5f);
                const XrVector3f v = vsub(hr.position, hl.position);
                const float dist = sqrtf(vdot(v, v)), lineYaw = atan2f(-v.z, v.x);
                float yl = 0.0f, pl = 0.0f, yr = 0.0f, pr = 0.0f;
                yawPitchOf(hl.orientation, &yl, &pl);
                yawPitchOf(hr.orientation, &yr, &pr);
                const XrPosef frame = hudFrame(vr, m, nullptr);
                if (!x.grabbed) {
                    // where the HUD is now, in the room
                    XrPosef head{{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}};
                    if (x.viewsValid)
                        head.position = vscale(vadd(x.views[0].pose.position, x.views[1].pose.position), 0.5f);
                    float wh[2];
                    windowHalf(vr, wh);
                    XrPosef local;
                    float w = 1.1f;
                    hudLocal(vr, m, inFrame(frame, head).position, x.hudAspect, wh, &local, &w);
                    x.place0 = fromFrame(frame, local);
                    x.size0 = w;
                    x.hand0.position = mid;
                    x.lineYaw0 = lineYaw;
                    x.handPitch0 = 0.5f * (pl + pr);
                    x.dist0 = std::max(dist, 0.02f);
                    x.grabbed = true;
                } else {
                    const float dyaw = remainderf(lineYaw - x.lineYaw0, 2.0f * 3.14159265f);
                    float yaw0 = 0.0f, pitch0 = 0.0f;
                    yawPitchOf(x.place0.orientation, &yaw0, &pitch0);
                    const float pitch = clampf(pitch0 + 0.5f * (pl + pr) - x.handPitch0, -1.55f, 1.55f);
                    XrPosef np;
                    np.orientation = qmul(qyaw(yaw0 + dyaw), qpitch(pitch));
                    np.position = vadd(mid, qrot(qyaw(dyaw), vsub(x.place0.position, x.hand0.position)));
                    const XrPosef local = inFrame(frame, np);
                    float ly = 0.0f, lp = 0.0f;
                    yawPitchOf(local.orientation, &ly, &lp);
                    VrSettings::HudPlace& h = vr.hud[m];
                    h.set = true;
                    h.x = clampf(local.position.x, -10.0f, 10.0f);
                    h.y = clampf(local.position.y, -10.0f, 10.0f);
                    h.z = clampf(local.position.z, -10.0f, 10.0f);
                    h.yaw = ly / kDeg;
                    h.pitch = clampf(lp / kDeg, -89.0f, 89.0f);
                    h.w = clampf(x.size0 * dist / x.dist0, 0.1f, 6.0f);
                }
            }
        } else if (phase == 2) {
            XrPosef hl, hr;
            if (handPose(0, &hl) && handPose(1, &hr)) {
                const XrVector3f mid = vscale(vadd(hl.position, hr.position), 0.5f);
                const XrVector3f v = vsub(hr.position, hl.position);
                const float dist = sqrtf(vdot(v, v)), lineYaw = atan2f(-v.z, v.x);
                float yl = 0.0f, pl = 0.0f, yr = 0.0f, pr = 0.0f;
                yawPitchOf(hl.orientation, &yl, &pl);
                yawPitchOf(hr.orientation, &yr, &pr);
                if (!x.grabbed) {
                    x.hand0.position = mid;
                    x.lineYaw0 = lineYaw;
                    x.handPitch0 = 0.5f * (pl + pr);
                    x.place0 = placeOf(vr, m);
                    x.dist0 = std::max(dist, 0.02f);
                    x.size0 = sizeOf(vr, m);
                    x.depth0 = vr.tableDepth;
                    x.grabbed = true;
                } else {
                    const float dyaw = remainderf(lineYaw - x.lineYaw0, 2.0f * 3.14159265f);
                    float yaw0 = 0.0f, pitch0 = 0.0f;
                    yawPitchOf(x.place0.orientation, &yaw0, &pitch0);
                    const float pitch = m == kModeWindow ? clampf(pitch0 + 0.5f * (pl + pr) - x.handPitch0, -1.55f, 1.55f)
                                                         : 0.0f;
                    XrPosef np;
                    np.orientation = qmul(qyaw(yaw0 + dyaw), qpitch(pitch));
                    np.position = vadd(mid, qrot(qyaw(dyaw), vsub(x.place0.position, x.hand0.position)));
                    setPlace(vr, m, np);
                    setSize(vr, m, x.size0 * dist / x.dist0, x.depth0);
                }
            }
        } else if (phase == 1) {
            // the camera: up or down (half a metre a second), forward or back
            const float up = 0.5f * sy * dt, fwd = 0.5f * sx * dt;
            if (m == kModeWindow) {
                vr.windowLift = clampf(vr.windowLift + up, -2.0f, 2.0f);
                vr.windowDepth = clampf(vr.windowDepth - fwd, -2.0f, 3.0f);
            } else if (m == kModeTable) {
                vr.tableHeight = clampf(vr.tableHeight + up, -2.0f, 3.0f);
                vr.tableDistance = clampf(vr.tableDistance - fwd, -10.0f, 10.0f);
            } else if (m == kModeImmersive) {
                vr.dioramaHeight = clampf(vr.dioramaHeight + up, -3.0f, 3.0f);
                vr.dioramaDistance = clampf(vr.dioramaDistance - fwd, -10.0f, 10.0f);
            }
        } else {
            // the world's size; the window's pop-out (half a metre a second)
            if (sy != 0.0f) scaleWorld(vr, m, exp2f(sy * dt));
            if (sx != 0.0f && m == kModeWindow) vr.windowPopout = clampf(vr.windowPopout + 0.5f * sx * dt, 0.0f, 2.0f);
        }
    } else if (x.adjusting && !gripL && !gripR) {
        x.adjusting = false;
        savePlace(x.adjustMode);
    }
    // 2.2: the immersive mode without the grips: the right stick up and down raises and lowers the view (as the left
    // grip's, half a metre a second), not the game camera's pitch (the diorama keeps only its yaw); kept once let go.
    // 2.3.2: the window's too, and never under the ground: Mario at least kLiftFloor below the eyes (the window's
    // middle), so the view does not go through the floor; lowering stops there (a setting already under it stays).
    // With SMS_VR_STICK_CAMERA = juego the stick is the game camera's, and the world follows its pitch (gx_vr).
    // Not in the first-person view while it aims with the hand (2.3): the stick stays the game's there.
    if (!x.adjusting && (m == kModeImmersive || m == kModeWindow) && vr.stickLift && !vrAiming()) {
        const float kLiftFloor = 0.1f;
        const float sy = dead(stick.y);
        if (sy != 0.0f) {
            const float up = 0.5f * sy * dt;
            if (m == kModeImmersive) {
                const float lo = std::min(vr.dioramaHeight, kLiftFloor);
                vr.dioramaHeight = clampf(std::max(vr.dioramaHeight + up, lo), -3.0f, 3.0f);
            } else {
                float half[2];
                windowHalf(vr, half);
                // Mario's height under the window's middle is 0.25 of its half height plus the lift (the VrParams)
                const float lo = std::min(vr.windowLift, kLiftFloor - 0.25f * half[1]);
                vr.windowLift = clampf(std::max(vr.windowLift + up, lo), -2.0f, 2.0f);
            }
            x.lifting = true;
            x.liftMode = m;
        } else if (x.lifting) {
            x.lifting = false;
            savePlace(Mode(x.liftMode));
        }
        p.substickY = 0;
    } else if (x.lifting) {
        x.lifting = false;
        savePlace(Mode(x.liftMode));
    }
    if (x.adjusting) p.substickX = p.substickY = 0;
    if (x.adjusting && gripL && gripR) p.triggerLeft = p.triggerRight = 0;  // no water while both hands hold
}

// The tabletop: the main stick pushed up takes Mario away from the player, wherever the table has been turned
// (the grips) or the player walked around it. The game reads the stick from its camera, whose forward is the
// table's (-Z of its place); the stick is turned by the angle from the table's forward to the player's way to it
// (from the head to Mario's anchor, flat: not the head's turning, which would swing it with every look around).
void tableStick(SmsXrPad& p) {
    Xr& x = s_xr;
    // 2.2: the immersive world turned by the grips too (its anchor, Mario, where the player is going)
    const Mode m = x.nextImmersive ? modeOf(x.vr) : kModeScreen;
    if ((m != kModeTable && m != kModeImmersive) || (!p.stickX && !p.stickY) || !x.viewSpace) return;
    const XrTime time = x.gameTime;
    if (!time) return;
    XrSpaceLocation head{XR_TYPE_SPACE_LOCATION};
    if (XR_FAILED(xrLocateSpace(x.viewSpace, x.space, time, &head)) ||
        !(head.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT))
        return;
    const XrPosef place = placeOf(x.vr, m);
    const float dx = place.position.x - head.pose.position.x, dz = place.position.z - head.pose.position.z;
    float tableYaw = 0.0f, pitch = 0.0f;
    yawPitchOf(place.orientation, &tableYaw, &pitch);
    // the player's way, from the world's forward (to the left): toward the table, or the immersive anchor; with the
    // anchor about the player (immersive, nearer than 30 cm), the room's forward
    float a;
    if (dx * dx + dz * dz >= (m == kModeImmersive ? 0.09f : 1e-4f)) a = atan2f(-dx, -dz) - tableYaw;
    else if (m == kModeImmersive) a = -tableYaw;
    else return;
    const float sx = float(p.stickX), sy = float(p.stickY), ca = cosf(a), sa = sinf(a);
    p.stickX = int(clampf(sx * ca - sy * sa, -100.0f, 100.0f) + (sx * ca - sy * sa < 0 ? -0.5f : 0.5f));
    p.stickY = int(clampf(sx * sa + sy * ca, -100.0f, 100.0f) + (sx * sa + sy * ca < 0 ? -0.5f : 0.5f));
}

void endAdjusting() {
    if (!s_xr.adjusting) return;
    s_xr.adjusting = false;
    savePlace(s_xr.adjustMode);
}

void updateInput() {
    if (!s_xr.focused) {
        s_xr.pad = {};
        endAdjusting();  // the headset's menu took the controllers: what was set is kept
        return;
    }
    XrActiveActionSet active{s_xr.actionSet, XR_NULL_PATH};
    XrActionsSyncInfo si{XR_TYPE_ACTIONS_SYNC_INFO};
    si.countActiveActionSets = 1;
    si.activeActionSets = &active;
    if (XR_FAILED(xrSyncActions(s_xr.session, &si))) return;
    SmsXrPad p{};
    const XrVector2f m = getVec2(s_xr.move), c = getVec2(s_xr.camera);
    p.stickX = stick(m.x);
    p.stickY = stick(m.y);
    p.substickX = stick(c.x);
    p.substickY = stick(c.y);
    const float trigL = getFloat(s_xr.trigL), trigR = getFloat(s_xr.trigR);
    p.triggerLeft = trigger(trigL);
    p.triggerRight = trigger(trigR);
    p.a = getBool(s_xr.a);
    p.b = getBool(s_xr.b);
    p.x = getBool(s_xr.x);
    p.y = getBool(s_xr.y);
    p.z = getBool(s_xr.thumbR);  // R3: Z (the map); the grips are the window's, the table's, the world's
    p.start = getBool(s_xr.start);
    const bool gripL = getBool(s_xr.gripL), gripR = getBool(s_xr.z);
    // L3: the panel
    const bool combo = getBool(s_xr.thumbL);
    if (combo && !s_xr.comboWas) s_panelToggle = true;
    s_xr.comboWas = combo;
    // seconds since the last input (the frames' display times), for the sticks' adjustments
    const XrTime now = s_xr.gameTime;
    const float dt = s_xr.inputTime && now > s_xr.inputTime ? std::min(float(now - s_xr.inputTime) * 1e-9f, 0.1f) : 0.0f;
    s_xr.inputTime = now;
    if (s_panelOpen) {
        // the controllers are the panel's: nothing reaches the game
        {
            std::lock_guard<std::mutex> lk(s_changeLock);
            s_panelIn.trig[0] = trigL;
            s_panelIn.trig[1] = trigR;
            s_panelIn.a = p.a;
            s_panelIn.b = p.b;
            s_panelIn.lx = m.x;
            s_panelIn.ly = m.y;
            s_panelIn.rx = c.x;
        }
        endAdjusting();
        s_xr.afterPanel = true;
        s_xr.pad = {};
        return;
    }
    if (s_xr.afterPanel) {
        // the buttons and triggers held as the panel closed reach the game once let go
        if (p.a || p.b || p.z || trigL > 0.1f || trigR > 0.1f) {
            p.a = p.b = p.z = 0;
            p.triggerLeft = p.triggerRight = 0;
        } else {
            s_xr.afterPanel = false;
        }
    }
    // 2.1: the right trigger on the update letter is the letter's, not the game's (held until let go)
    {
        const bool down = trigR > (s_xr.cardTrigWas ? 0.4f : 0.6f);
        if (down && !s_xr.cardTrigWas && s_cardAimed && !gripR) {
            s_xr.cardTrigHold = true;
            s_cardPress = true;
            s_cardBump = true;
            logmsg("update letter: pressed");
        }
        s_xr.cardTrigWas = down;
        if (s_xr.cardTrigHold && trigR < 0.2f) s_xr.cardTrigHold = false;
    }
    const bool cardTrig = s_xr.cardTrigHold || s_cardAimed;
    if (cardTrig) p.triggerRight = 0;
    placeGrips(gripL, gripR, trigL, cardTrig ? 0.0f : trigR, c, dt, p);
    // 2.3: the right hand's ray in the diorama's stage space, for the first-person view's aim (gx_vr)
    {
        bool aimOk = false;
        float stageDir[3] = {0.0f, 0.0f, -1.0f};
        XrSpaceLocation aim{XR_TYPE_SPACE_LOCATION};
        if (s_xr.nextImmersive && s_xr.aimSpaces[1] && s_xr.gameTime &&
            XR_SUCCEEDED(xrLocateSpace(s_xr.aimSpaces[1], s_xr.space, s_xr.gameTime, &aim)) &&
            (aim.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)) {
            const XrPosef place = placeOf(s_xr.vr, modeOf(s_xr.vr));
            const XrVector3f d = qrot(qconj(place.orientation), qrot(aim.pose.orientation, {0.0f, 0.0f, -1.0f}));
            stageDir[0] = d.x;
            stageDir[1] = d.y;
            stageDir[2] = d.z;
            aimOk = true;
        }
        vrSetAim(aimOk, stageDir);
    }
    // 2.5.1: on the coaster in the first person the left stick turns the player in the cart (smooth or 30 degree
    // steps), only
    if (vrCoasterStick(p.stickX)) p.stickX = p.stickY = 0;
    tableStick(p);
    s_xr.pad = p;
}

// ---- the XR thread ----------------------------------------------------------------------------------------------
// The headset's frames (xrWaitFrame ... xrEndFrame) at its refresh rate, on a thread of their own with a context
// shared with the game's (high priority where the driver has it). At every present the game copies its frame into
// a free slot (the eyes' colour as the swapchain gets it, the HUD, the eyes' depth, the eyes it was drawn for),
// fences it and goes on; at every headset frame the XR thread takes the newest slot handed over, if any, copies it
// to the swapchains and shows it, the diorama reprojected for where the eyes are now. Three slots: the one shown,
// the one handed over and the one being written (a handed-over slot not yet taken is written over: the newest
// wins). Before, the game's thread waited for a headset frame at every present and the diorama was shown as drawn.

const int kSlots = 3;
const int kDepthEyeW = 960, kDepthEyeH = 540;  // the eyes' depth (gx_render's eyeDepth), each eye

enum SlotState { kFree, kGame, kPending, kShown };
struct Slot {
    SlotState state = kFree;
    GLuint color = 0, depth = 0, hud = 0;       // shared textures
    int hudW = 0, hudH = 0;
    GLuint fbo = 0, depthFbo = 0, hudFbo = 0;   // the game's context's
    GLsync ready = nullptr;     // the game's writes, waited for by the XR thread
    GLsync released = nullptr;  // the XR thread's last reads, waited for by the game before it writes again
    uint32_t tag = 0;
    bool immersive = false, table = false, hasDepth = false, hasHud = false;
    bool window = false;  // the window's frame: its pose and half size (its mask)
    XrPosef windowPose{{0, 0, 0, 1}, {0, 0, 0}};
    float windowHalf[2] = {0.5f, 0.3f};
    int eyes = 1;
    XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};  // the eyes it was drawn for (the diorama)
    // the diorama's rig as the frame was drawn (gx_vr's vrDrawnMotion) and the stage's place, for the reprojection's
    // motion between game frames
    bool motionOk = false;
    float stageFromWorld[16];
    float marioStage[3];
    XrPosef place{{0, 0, 0, 1}, {0, 0, 0}};
    VrSettings vr;
};

struct Thread {
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    std::thread thread;
    std::mutex m;
    std::condition_variable cv;
    int init = 0;  // the XR thread's start: 1 the session made, -1 failed
    int go = 0;    // the game's answer: 1 run, -1 give up
    Slot slots[kSlots];
    VrSettings vr;                         // the newest settings handed over (under m)
    std::atomic_bool rendering{false};     // the headset shows the app's frames
    std::atomic<int64_t> displayTime{0};   // the newest headset frame's predicted display time
    std::atomic<uint32_t> shown{0};        // slots taken by the XR thread
    // the game's
    uint32_t tag = 0;
    GLuint depthReadFbo = 0;
    // the XR thread's
    GLuint readFbo = 0;
    int held = -1;  // the slot shown
    bool imageValid = false, hudValid = false;
};
Thread s_t;

double monotonicSeconds() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

GLuint makeTexture(GLenum internal, int w, int h) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}

GLuint makeFbo(GLuint tex) {
    GLuint f = 0;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    return f;
}

// The game's thread, once the session is made (the swapchains' format known): the slots' colour and depth.
bool initSlots() {
    const GLenum fmt = s_xr.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
    bool complete = true;
    for (Slot& s : s_t.slots) {
        s.color = makeTexture(fmt, 2 * s_eyeW, s_eyeH);
        s.fbo = makeFbo(s.color);
        complete = complete && glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (stereoAvailable()) {
            s.depth = makeTexture(GL_RGBA8, 2 * kDepthEyeW, kDepthEyeH);
            glBindTexture(GL_TEXTURE_2D, s.depth);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            s.depthFbo = makeFbo(s.depth);
        }
    }
    glGenFramebuffers(1, &s_t.depthReadFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glcInvalidate();
    return complete;
}

// The game's thread: the XR thread's context, shared with the game's (the SDL window's, current here).
bool initThreadContext() {
    Thread& t = s_t;
    t.display = eglGetCurrentDisplay();
    EGLContext game = eglGetCurrentContext();
    EGLint configId = 0, n = 0;
    EGLConfig config = nullptr;
    if (game == EGL_NO_CONTEXT) return false;
    eglQueryContext(t.display, game, EGL_CONFIG_ID, &configId);
    const EGLint attr[] = {EGL_CONFIG_ID, configId, EGL_NONE};
    if (!eglChooseConfig(t.display, attr, &config, 1, &n) || n < 1) return false;
    const char* exts = eglQueryString(t.display, EGL_EXTENSIONS);
    const bool priority = exts && strstr(exts, "EGL_IMG_context_priority");
    const EGLint high[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_CONTEXT_PRIORITY_LEVEL_IMG, EGL_CONTEXT_PRIORITY_HIGH_IMG,
                           EGL_NONE};
    const EGLint plain[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    t.context = priority ? eglCreateContext(t.display, config, game, high) : EGL_NO_CONTEXT;
    bool highPriority = false;
    if (t.context != EGL_NO_CONTEXT) {
        EGLint level = 0;
        eglQueryContext(t.display, t.context, EGL_CONTEXT_PRIORITY_LEVEL_IMG, &level);
        highPriority = level == EGL_CONTEXT_PRIORITY_HIGH_IMG;
    } else {
        t.context = eglCreateContext(t.display, config, game, plain);
    }
    if (t.context == EGL_NO_CONTEXT) {
        logmsg("OpenXR: no context for the XR thread (0x%x)", eglGetError());
        return false;
    }
    if (!(exts && strstr(exts, "EGL_KHR_surfaceless_context"))) {
        const EGLint pb[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
        t.surface = eglCreatePbufferSurface(t.display, config, pb);
        if (t.surface == EGL_NO_SURFACE) {
            logmsg("OpenXR: no surface for the XR thread (0x%x)", eglGetError());
            eglDestroyContext(t.display, t.context);
            t.context = EGL_NO_CONTEXT;
            return false;
        }
    }
    logmsg("OpenXR: the XR thread's context (%s priority, %s)", highPriority ? "high" : "the driver's",
           t.surface == EGL_NO_SURFACE ? "surfaceless" : "pbuffer");
    return true;
}

// Blits a texture (its whole w x h) into a framebuffer's w2 x h2.
void blitTexture(GLuint tex, int w, int h, GLuint drawFbo, int w2, int h2) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_t.readFbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, drawFbo);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBlitFramebuffer(0, 0, w, h, 0, 0, w2, h2, GL_COLOR_BUFFER_BIT, w == w2 && h == h2 ? GL_NEAREST : GL_LINEAR);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
}

// The XR thread: the newest slot handed over, if any, into the swapchains and the reprojection.
void takeNewest() {
    Thread& t = s_t;
    Xr& x = s_xr;
    int take = -1;
    {
        std::lock_guard<std::mutex> lk(t.m);
        for (int i = 0; i < kSlots; i++)
            if (t.slots[i].state == kPending) {
                take = i;
                t.slots[i].state = kShown;
            }
    }
    if (take < 0) return;
    Slot& s = t.slots[take];
    if (s.ready) {
        glWaitSync(s.ready, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(s.ready);
        s.ready = nullptr;
    }
    XrSwapchainImageAcquireInfo acq{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wait.timeout = XR_INFINITE_DURATION;
    XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    uint32_t idx = 0;
    if (ok(xrAcquireSwapchainImage(x.swapchain, &acq, &idx), "xrAcquireSwapchainImage")) {
        if (ok(xrWaitSwapchainImage(x.swapchain, &wait), "xrWaitSwapchainImage")) {
            blitTexture(s.color, 2 * s_eyeW, s_eyeH, x.imageFbos[idx], 2 * s_eyeW, s_eyeH);
            t.imageValid = true;
        }
        xrReleaseSwapchainImage(x.swapchain, &rel);
    }
    if (s.immersive && s.hasHud && s.hud && initHudSwapchain(s.hudW, s.hudH)) {
        uint32_t hi = 0;
        if (ok(xrAcquireSwapchainImage(x.hudSwapchain, &acq, &hi), "xrAcquireSwapchainImage (HUD)")) {
            if (ok(xrWaitSwapchainImage(x.hudSwapchain, &wait), "xrWaitSwapchainImage (HUD)")) {
                blitTexture(s.hud, s.hudW, s.hudH, x.hudFbos[hi], x.hudW, x.hudH);
                t.hudValid = true;
            }
            xrReleaseSwapchainImage(x.hudSwapchain, &rel);
        }
    }
    if (s.immersive && s.hasDepth && reproj::mode() > 0) {
        const XrPosef poses[2] = {s.views[0].pose, s.views[1].pose};
        const XrFovf fovs[2] = {s.views[0].fov, s.views[1].fov};
        reproj::commit(s.color, s_eyeW, s_eyeH, s.depth, 2 * kDepthEyeW, kDepthEyeH, poses, fovs, s.tag,
                       s.window ? &s.windowPose : nullptr, s.windowHalf[0], s.windowHalf[1]);
        reproj::commitMotion(s.motionOk, s.stageFromWorld, s.marioStage, s.place);
    } else {
        reproj::forget();
    }
    // the slot shown until now: free once this thread's reads of it are done
    if (t.held >= 0) {
        GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        std::lock_guard<std::mutex> lk(t.m);
        t.slots[t.held].released = f;
        t.slots[t.held].state = kFree;
    } else {
        glFlush();
    }
    t.held = take;
    t.shown.fetch_add(1);
}

// ---- the XR thread's own pictures: the window's frame, the panel's ray and cursor --------------------------------

// Static swapchains drawn once by a shader: the cursor (a soft white disc), the ray (white, fading along it) and the
// window's frame (after WakerQuest's: a band of red leather with brass tacks, our own procedural art: a pebbled
// grain, a rounded cel-shaded profile, a stitched seam along each edge and round tacks; y = 1 is the outer edge).
const uint32_t kFrameTexW = 3456, kFrameTexH = 64;
XrSwapchain makeStaticTexture(uint32_t w, uint32_t h, int mode) {
    static GLuint prog = 0;
    static GLint uMode = -1, uSize = -1, uLinear = -1;
    if (!prog) {
        static const char* vs = R"(#version 300 es
uniform vec2 u_size;
out vec2 v_uv;
out vec2 v_px;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    v_px = p * u_size;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
        static const char* fs = R"(#version 300 es
precision highp float;
uniform int u_mode;
uniform int u_linear;
in vec2 v_uv;
in vec2 v_px;
out vec4 o_color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    if (u_mode == 2) {
        float x = v_px.x, a = v_px.y / 64.0;  // a: 0 at the picture, 1 at the outer edge
        vec3 leather = vec3(0.58, 0.07, 0.06);
        vec3 c = leather;
        if (a < 0.25) c = leather * 0.68;
        if (a > 0.62 && a < 0.80) c = mix(leather, vec3(0.92, 0.32, 0.26), 0.45);
        vec2 cell = floor(v_px / 5.0);
        c *= 0.93 + 0.12 * hash(cell);
        float sx = mod(x, 12.0);
        if ((abs(a - 0.13) < 0.035 || abs(a - 0.87) < 0.035) && sx > 2.0 && sx < 8.0) c = vec3(0.86, 0.80, 0.62);
        // brass tacks every 64 px, with a dark rim and a highlight
        float k = mod(x + 32.0, 64.0) - 32.0;
        float r = length(vec2(k, (a - 0.5) * 64.0));
        if (r < 13.0) c = r > 11.0 ? vec3(0.22, 0.12, 0.03)
                     : length(vec2(k + 3.0, (a - 0.5) * 64.0 - 3.5)) < 3.5 ? vec3(1.0, 0.96, 0.74)
                     : r < 7.0 ? vec3(0.95, 0.76, 0.30) : vec3(0.80, 0.58, 0.18);
        if (a < 0.05 || a > 0.95) c = vec3(0.14, 0.02, 0.02);
        if (u_linear != 0) c = pow(c, vec3(2.2));
        o_color = vec4(c, 1.0);
        return;
    }
    if (u_mode == 3) {  // 2.5.1: the crosshair: a white ring and dot, outlined in black
        float r = length(v_uv - 0.5) * 2.0;
        float white = (1.0 - smoothstep(0.08, 0.16, r)) + smoothstep(0.52, 0.6, r) * (1.0 - smoothstep(0.72, 0.8, r));
        float shape = (1.0 - smoothstep(0.22, 0.3, r)) + smoothstep(0.38, 0.46, r) * (1.0 - smoothstep(0.86, 0.94, r));
        white = min(white, 1.0);
        shape = max(min(shape, 1.0), white);
        o_color = vec4(vec3(white), shape) * 0.9;  // premultiplied: white over a dark rim
        return;
    }
    float a;
    if (u_mode == 0) {
        float r = length(v_uv - 0.5) * 2.0;
        a = 1.0 - smoothstep(0.75, 1.0, r);
    } else {
        float across = 1.0 - smoothstep(0.3, 1.0, abs(v_uv.y - 0.5) * 2.0);
        a = across * (1.0 - v_uv.x) * 0.8;
    }
    o_color = vec4(a, a, a, a);  // premultiplied white
}
)";
        GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
        prog = glCreateProgram();
        glAttachShader(prog, v);
        glAttachShader(prog, f);
        glLinkProgram(prog);
        glDeleteShader(v);
        glDeleteShader(f);
        GLint linked = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &linked);
        if (!linked) {
            logmsg("OpenXR: the static pictures' program did not link");
            glDeleteProgram(prog);
            prog = 0;
            return XR_NULL_HANDLE;
        }
        uMode = glGetUniformLocation(prog, "u_mode");
        uSize = glGetUniformLocation(prog, "u_size");
        uLinear = glGetUniformLocation(prog, "u_linear");
    }
    XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    sc.createFlags = XR_SWAPCHAIN_CREATE_STATIC_IMAGE_BIT;
    sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
    sc.format = s_xr.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
    sc.sampleCount = 1;
    sc.width = w;
    sc.height = h;
    sc.faceCount = 1;
    sc.arraySize = 1;
    sc.mipCount = 1;
    XrSwapchain chain = XR_NULL_HANDLE;
    if (!ok(xrCreateSwapchain(s_xr.session, &sc, &chain), "xrCreateSwapchain (static)")) return XR_NULL_HANDLE;
    uint32_t n = 0;
    xrEnumerateSwapchainImages(chain, 0, &n, nullptr);
    std::vector<XrSwapchainImageOpenGLESKHR> images(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(chain, n, &n, (XrSwapchainImageBaseHeader*)images.data());
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo acq{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wait.timeout = XR_INFINITE_DURATION;
    if (XR_SUCCEEDED(xrAcquireSwapchainImage(chain, &acq, &idx)) && XR_SUCCEEDED(xrWaitSwapchainImage(chain, &wait))) {
        GLuint fbo = 0;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, images[idx].image, 0);
        glViewport(0, 0, GLsizei(w), GLsizei(h));
        glDisable(GL_BLEND);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glBindVertexArray(0);
        glUseProgram(prog);
        glUniform1i(uMode, mode);
        glUniform2f(uSize, float(w), float(h));
        glUniform1i(uLinear, s_xr.srgb ? 1 : 0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        xrReleaseSwapchainImage(chain, &rel);
    }
    return chain;
}

// The frame's four bars around the window (its pose and size): top and bottom as wide as the frame, the sides
// between them, each turned in its plane so the band's outer edge faces out. Returns the layers written.
int frameLayers(const XrPosef& pose, float width, float height, XrCompositionLayerQuad* out) {
    Xr& x = s_xr;
    if (!x.frameSwapchain) {
        if (x.frameTried) return 0;
        x.frameTried = true;
        x.frameSwapchain = makeStaticTexture(kFrameTexW, kFrameTexH, 2);
        if (!x.frameSwapchain) return 0;
        logmsg("OpenXR: the window's frame drawn");
    }
    const float t = 0.025f * width;  // the bar's thickness
    const float hw = 0.5f * width, hh = 0.5f * height;
    struct Bar {
        float x, y, len, roll;
    } bars[4] = {
        {0.0f, hh + 0.5f * t, width + 2.0f * t, 0.0f},
        {0.0f, -hh - 0.5f * t, width + 2.0f * t, 3.14159265f},
        {-hw - 0.5f * t, 0.0f, height, 1.5707963f},
        {hw + 0.5f * t, 0.0f, height, -1.5707963f},
    };
    for (int i = 0; i < 4; i++) {
        const Bar& b = bars[i];
        XrCompositionLayerQuad& q = out[i];
        q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
        q.space = x.space;
        q.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
        q.subImage.swapchain = x.frameSwapchain;
        const int32_t w = int32_t(std::min(float(kFrameTexW), roundf(float(kFrameTexH) * b.len / t)));
        q.subImage.imageRect = {{0, 0}, {std::max(w, 1), int32_t(kFrameTexH)}};
        const XrQuaternionf roll{0.0f, 0.0f, sinf(0.5f * b.roll), cosf(0.5f * b.roll)};
        q.pose.orientation = qmul(pose.orientation, roll);
        q.pose.position = vadd(pose.position, qrot(pose.orientation, {b.x, b.y, 0.0f}));
        q.size = {b.len, t};
    }
    return 4;
}

// A ray from o along d, `len` long: a thin strip turned to face the head.
void rayLayer(XrVector3f o, XrVector3f d, float len, XrVector3f head, XrCompositionLayerQuad* out) {
    const XrVector3f mid = vadd(o, vscale(d, 0.5f * len));
    XrVector3f z = vsub(head, mid);
    z = vnorm(vsub(z, vscale(d, vdot(z, d))));
    const XrVector3f y = vcross(z, d);
    *out = {XR_TYPE_COMPOSITION_LAYER_QUAD};
    out->layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
    out->space = s_xr.space;
    out->eyeVisibility = XR_EYE_VISIBILITY_BOTH;
    out->subImage.swapchain = s_xr.raySwapchain;
    out->subImage.imageRect = {{0, 0}, {256, 16}};
    out->pose.orientation = qfromAxes(d, y, z);
    out->pose.position = mid;
    out->size = {len, 0.004f};
}

// The panel this headset frame (opened and closed, pointed at, worked with the sticks): its layer, the active hand's
// ray and the cursor where it meets it. Returns the layers written.
int panelLayers(XrCompositionLayerQuad* out) {
    Xr& x = s_xr;
    const XrTime time = x.frame.predictedDisplayTime;
    // the head, for opening the panel before it and turning the ray to it
    XrSpaceLocation head{XR_TYPE_SPACE_LOCATION};
    const bool headValid = x.viewSpace && XR_SUCCEEDED(xrLocateSpace(x.viewSpace, x.space, time, &head)) &&
                           (head.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
                           (head.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT);
    if (s_panelToggle.exchange(false)) {
        if (panel::isOpen()) {
            panel::close();
        } else if (headValid) {
            float yaw = 0.0f, pitch = 0.0f;
            yawPitchOf(head.pose.orientation, &yaw, &pitch);
            const XrQuaternionf q = qyaw(yaw);
            XrPosef at;
            at.orientation = q;
            at.position = vadd(head.pose.position, qrot(q, {0.0f, -0.12f, -0.75f}));
            panel::open(at);
        }
    }
    const bool open = panel::isOpen();
    s_panelOpen = open;
    if (!open) return 0;
    PanelInput in;
    {
        std::lock_guard<std::mutex> lk(s_changeLock);
        in = s_panelIn;
    }
    // the hand that points: the last to pull its trigger
    bool down[2];
    for (int h = 0; h < 2; h++) {
        down[h] = in.trig[h] > (x.trigWas[h] ? 0.4f : 0.6f);
        if (down[h] && !x.trigWas[h]) x.activeHand = h;
        x.trigWas[h] = down[h];
    }
    bool tick = false;
    panel::nav(in.lx, in.ly, in.rx, in.a, in.b, &tick);
    int n = 0;
    if (!panel::layer(x.space, &out[n])) return 0;
    n++;
    const int h = x.activeHand;
    XrSpaceLocation aim{XR_TYPE_SPACE_LOCATION};
    if (!x.aimSpaces[h] || XR_FAILED(xrLocateSpace(x.aimSpaces[h], x.space, time, &aim)) ||
        !(aim.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) ||
        !(aim.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT))
        return n;
    const XrVector3f o = aim.pose.position, d = vnorm(qrot(aim.pose.orientation, {0.0f, 0.0f, -1.0f}));
    bool hovering = false, pointTick = false;
    const float t = panel::pointer(o, d, down[h], &pointTick, &hovering);
    if ((tick || pointTick) && x.rumble) {
        XrHapticActionInfo hi{XR_TYPE_HAPTIC_ACTION_INFO};
        hi.action = x.rumble;
        hi.subactionPath = x.hands[h];
        XrHapticVibration v{XR_TYPE_HAPTIC_VIBRATION};
        v.amplitude = down[h] ? 0.5f : 0.15f;
        v.duration = 15000000;  // 15 ms: a tick
        v.frequency = XR_FREQUENCY_UNSPECIFIED;
        xrApplyHapticFeedback(x.session, &hi, (const XrHapticBaseHeader*)&v);
    }
    if (!x.raySwapchain) x.raySwapchain = makeStaticTexture(256, 16, 1);
    if (!x.cursorSwapchain) x.cursorSwapchain = makeStaticTexture(64, 64, 0);
    const XrVector3f headPos = headValid ? head.pose.position : XrVector3f{0.0f, 0.0f, 0.0f};
    if (x.raySwapchain) rayLayer(o, d, t > 0.0f ? t : 2.0f, headPos, &out[n++]);
    if (t > 0.0f && x.cursorSwapchain) {
        const XrQuaternionf& q = panel::pose().orientation;
        XrCompositionLayerQuad& c = out[n++];
        c = {XR_TYPE_COMPOSITION_LAYER_QUAD};
        c.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
        c.space = x.space;
        c.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
        c.subImage.swapchain = x.cursorSwapchain;
        c.subImage.imageRect = {{0, 0}, {64, 64}};
        c.pose.orientation = q;
        c.pose.position = vadd(vadd(o, vscale(d, t)), vscale(qrot(q, {0.0f, 0.0f, 1.0f}), 0.003f));
        const float size = hovering ? 0.022f : 0.014f;
        c.size = {size, size};
    }
    return n;
}

// ---- 2.1: the update letter ---------------------------------------------------------------------------------------
// After WakerQuest's: when Updates.java finds a newer version on GitHub as the game starts, a letter (a sheet of paper
// and a wax seal, drawn here) is pinned at the top right corner of the screen or the window, "Update" on it and the
// version; the right hand's laser and its trigger on it download it (the percentage on the letter) and install it
// (Android's installer asks; the saves and the settings stay). None on the tabletop or in the immersive world, nor with
// the panel open.

const float kCardW = 0.30f;  // m across, on a 1.2 m wide screen or window (smaller ones: their share)
const int kCardTexW = 512, kCardTexH = 340;

// The letter's picture into its swapchain, again only when its line changes. False: none to show.
bool drawCard(const std::string& line) {
    Xr& x = s_xr;
    if (!x.cardSwapchain) {
        if (x.cardTried) return false;
        x.cardTried = true;
        XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        sc.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT |
                        XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
        sc.format = x.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
        sc.sampleCount = 1;
        sc.width = kCardTexW;
        sc.height = kCardTexH;
        sc.faceCount = 1;
        sc.arraySize = 1;
        sc.mipCount = 1;
        if (!ok(xrCreateSwapchain(x.session, &sc, &x.cardSwapchain), "xrCreateSwapchain (update letter)")) {
            x.cardSwapchain = XR_NULL_HANDLE;
            return false;
        }
        x.cardDrawn.clear();
    }
    if (line == x.cardDrawn) return true;
    ui::initFonts();
    ui::Canvas c;
    c.init(kCardTexW, kCardTexH);
    const float W = kCardTexW, H = kCardTexH;
    // a soft shadow, the paper, a darker rim, the fold's line, the wax seal at the top
    c.roundRect(10, 14, W - 4, H - 2, 18, ui::rgb(0, 0, 0, 0.30f));
    c.roundRect(4, 4, W - 10, H - 12, 16, ui::rgb(196, 170, 120));
    c.roundRect(10, 10, W - 16, H - 18, 12, ui::rgb(244, 232, 200));
    c.roundRect(30, 96, W - 36, 99, 1.5f, ui::rgb(200, 180, 140, 0.8f));
    c.circle(W * 0.5f - 3, 52, 34, ui::rgb(120, 22, 26));
    c.circle(W * 0.5f - 3, 52, 26, ui::rgb(168, 36, 40));
    c.circle(W * 0.5f - 3, 52, 9, ui::rgb(120, 22, 26));
    c.text(W * 0.5f - 3, 200, ui::kFontLarge, "Update", ui::rgb(70, 46, 24), 1);
    c.text(W * 0.5f - 3, 268, ui::kFontSmall, line.c_str(), ui::rgb(96, 70, 40), 1);
    uint32_t n = 0;
    xrEnumerateSwapchainImages(x.cardSwapchain, 0, &n, nullptr);
    std::vector<XrSwapchainImageOpenGLESKHR> images(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(x.cardSwapchain, n, &n, (XrSwapchainImageBaseHeader*)images.data());
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo acq{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wait.timeout = XR_INFINITE_DURATION;
    if (n == 0 || XR_FAILED(xrAcquireSwapchainImage(x.cardSwapchain, &acq, &idx))) return !x.cardDrawn.empty();
    if (XR_SUCCEEDED(xrWaitSwapchainImage(x.cardSwapchain, &wait))) {
        std::vector<uint32_t> flipped(c.px.size());
        for (int y = 0; y < kCardTexH; y++)  // GL's row 0 is the bottom one
            memcpy(&flipped[size_t(y) * kCardTexW], &c.px[size_t(kCardTexH - 1 - y) * kCardTexW], kCardTexW * 4);
        glBindTexture(GL_TEXTURE_2D, images[idx].image);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, kCardTexW, kCardTexH, GL_RGBA, GL_UNSIGNED_BYTE, flipped.data());
        glBindTexture(GL_TEXTURE_2D, 0);
        x.cardDrawn = line;
    }
    XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    xrReleaseSwapchainImage(x.cardSwapchain, &rel);
    return !x.cardDrawn.empty();
}

// Where the ray from o along d meets the quad (pose, size; its face toward +z): its distance, or 0.
float rayOnQuad(XrVector3f o, XrVector3f d, const XrPosef& pose, XrExtent2Df size) {
    const XrQuaternionf inv{-pose.orientation.x, -pose.orientation.y, -pose.orientation.z, pose.orientation.w};
    const XrVector3f lo = qrot(inv, vsub(o, pose.position)), ld = qrot(inv, d);
    if (ld.z >= -1e-4f || lo.z <= 0.0f) return 0.0f;
    const float t = -lo.z / ld.z;
    const float hx = lo.x + ld.x * t, hy = lo.y + ld.y * t;
    return fabsf(hx) <= 0.5f * size.width && fabsf(hy) <= 0.5f * size.height ? t : 0.0f;
}

// The letter for this headset frame at the corner `at` (the frame's orientation; `width`: the screen's or the
// window's), the right hand's ray when it is on it. Returns the layers written (at most 2).
int cardLayers(bool show, const XrPosef& at, float width, XrCompositionLayerQuad* out) {
    Xr& x = s_xr;
    std::string kind, line;
    {
        std::lock_guard<std::mutex> lk(s_cardLock);
        kind = s_cardKind;
        line = s_cardLine;
    }
    if (!show || kind.empty() || panel::isOpen() || !drawCard(line)) {
        s_cardAimed = false;
        return 0;
    }
    const double now = monotonicSeconds();
    if (s_cardBump.exchange(false)) {
        x.cardBumpAt = now;
        if (x.rumble) {
            XrHapticActionInfo hi{XR_TYPE_HAPTIC_ACTION_INFO};
            hi.action = x.rumble;
            hi.subactionPath = x.hands[1];
            XrHapticVibration v{XR_TYPE_HAPTIC_VIBRATION};
            v.amplitude = 0.5f;
            v.duration = 15000000;  // 15 ms: a tick
            v.frequency = XR_FREQUENCY_UNSPECIFIED;
            xrApplyHapticFeedback(x.session, &hi, (const XrHapticBaseHeader*)&v);
        }
    }
    // pinned at an angle, swaying a little; a small bump when pressed
    const float press = std::min(std::max(1.0f - float(now - x.cardBumpAt) / 0.25f, 0.0f), 1.0f);
    const float roll = (-7.0f + 1.5f * sinf(float(fmod(now, 1000.0)) * 2.2f)) * 0.0174532925f;
    const float w = kCardW * std::min(1.0f, width / 1.2f) * (1.0f + 0.06f * press);
    XrCompositionLayerQuad& q = out[0];
    q = {XR_TYPE_COMPOSITION_LAYER_QUAD};
    q.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
    q.space = x.space;
    q.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
    q.subImage.swapchain = x.cardSwapchain;
    q.subImage.imageRect = {{0, 0}, {kCardTexW, kCardTexH}};
    q.pose.orientation = qmul(at.orientation, {0.0f, 0.0f, sinf(0.5f * roll), cosf(0.5f * roll)});
    q.pose.position = at.position;
    q.size = {w, w * float(kCardTexH) / float(kCardTexW)};
    x.cardPose = q.pose;
    x.cardSize = q.size;
    int layers = 1;
    // the right hand's ray on it
    const XrTime time = x.frame.predictedDisplayTime;
    XrSpaceLocation aim{XR_TYPE_SPACE_LOCATION};
    float t = 0.0f;
    XrVector3f o{}, d{};
    if (x.aimSpaces[1] && XR_SUCCEEDED(xrLocateSpace(x.aimSpaces[1], x.space, time, &aim)) &&
        (aim.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
        (aim.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)) {
        o = aim.pose.position;
        d = vnorm(qrot(aim.pose.orientation, {0.0f, 0.0f, -1.0f}));
        t = rayOnQuad(o, d, x.cardPose, x.cardSize);
    }
    s_cardAimed = t > 0.0f;
    if (t > 0.0f) {
        if (!x.raySwapchain) x.raySwapchain = makeStaticTexture(256, 16, 1);
        XrSpaceLocation head{XR_TYPE_SPACE_LOCATION};
        const bool headValid = x.viewSpace && XR_SUCCEEDED(xrLocateSpace(x.viewSpace, x.space, time, &head)) &&
                               (head.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT);
        if (x.raySwapchain)
            rayLayer(o, d, t, headValid ? head.pose.position : XrVector3f{0.0f, 0.0f, 0.0f}, &out[layers++]);
    }
    return layers;
}

// The XR thread: one headset frame.
void threadFrame() {
    Thread& t = s_t;
    Xr& x = s_xr;
    pollEvents();
    {
        std::lock_guard<std::mutex> lk(t.m);
        x.tvr = t.vr;
    }
    if (!x.running) {
        t.rendering = false;
        usleep(10000);
        return;
    }
    if (x.tvr.refresh != x.appliedRefresh) setRefreshRate();
    setCpuBoost();
    reproj::configure(x.session, x.tvr.reproj, x.tvr.reprojRefine, x.tvr.reprojEdges, x.tvr.reprojGrid,
                      x.tvr.reprojMotion);
    XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
    x.frame = {XR_TYPE_FRAME_STATE};
    if (!ok(xrWaitFrame(x.session, &wi, &x.frame), "xrWaitFrame")) {
        usleep(5000);
        return;
    }
    XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
    if (!ok(xrBeginFrame(x.session, &bi), "xrBeginFrame")) return;
    t.displayTime.store(x.frame.predictedDisplayTime);
    XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
    ei.displayTime = x.frame.predictedDisplayTime;
    ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    if (!x.frame.shouldRender) {
        t.rendering = false;
        xrEndFrame(x.session, &ei);
        return;
    }
    t.rendering = true;
    takeNewest();
    const Slot* cur = t.held >= 0 ? &t.slots[t.held] : nullptr;
    const bool haveImage = cur && t.imageValid;
    const bool immersive = haveImage && cur->immersive;
    const VrSettings& vr = x.tvr;

    XrCompositionLayerQuad quads[2];
    XrCompositionLayerProjection proj{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    XrCompositionLayerProjectionView projViews[2] = {{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
                                                     {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
    XrCompositionLayerQuad hud{XR_TYPE_COMPOSITION_LAYER_QUAD};
    XrCompositionLayerQuad extra[10];  // the window's frame, the panel, its ray and cursor, the coaster's crosshair
    int extraCount = 0;
    // 2.1: the update letter at the top right corner of the window or the screen (cardAt's orientation is theirs)
    XrCompositionLayerQuad cardQuads[2];
    bool cardShow = false;
    XrPosef cardAt{{0, 0, 0, 1}, {0, 0, 0}};
    float cardWidth = 1.2f;
    const XrCompositionLayerBaseHeader* layers[16];
    uint32_t layerCount = 0;
    XrCompositionLayerPassthroughFB room{XR_TYPE_COMPOSITION_LAYER_PASSTHROUGH_FB};
    if (updatePassthrough()) {  // the room first, the screen over it
        room.layerHandle = x.passthroughLayer;
        layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&room;
    }
    if (immersive) {
        // the diorama: each eye's picture drawn again for where the eye is now (the reprojection), or where its
        // eye was when it was drawn
        // the window where it is now (the grips move it at the game's presents), its mask done again for it;
        // without the reprojection, where the frame had it
        XrPosef winPose = cur->windowPose;
        float winHalf[2] = {cur->windowHalf[0], cur->windowHalf[1]};
        if (cur->window && modeOf(vr) == kModeWindow) {
            winPose = placeOf(vr, kModeWindow);
            windowHalf(vr, winHalf);
        }
        const bool reprojected =
            cur->hasDepth && reproj::render(x.session, x.space, x.frame.predictedDisplayTime, cur->tag, x.srgb,
                                            cur->window ? &winPose : nullptr, winHalf[0], winHalf[1], projViews);
        if (!reprojected) {
            winPose = cur->windowPose;
            winHalf[0] = cur->windowHalf[0];
            winHalf[1] = cur->windowHalf[1];
        }
        if (!reprojected) {
            for (int eye = 0; eye < 2; eye++) {
                projViews[eye] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
                projViews[eye].pose = cur->views[eye].pose;
                projViews[eye].fov = cur->views[eye].fov;
                projViews[eye].subImage.swapchain = x.swapchain;
                projViews[eye].subImage.imageRect = {{eye * s_eyeW, 0}, {s_eyeW, s_eyeH}};
            }
        }
        proj.space = x.space;
        if (cur->table || cur->window)  // the room around the table, or the window
            proj.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
        proj.viewCount = 2;
        proj.views = projViews;
        // Meta Quest Super Resolution: the compositor's upscaling and sharpening of the eye images, on the tabletop
        // and the immersive world (as GalaxyQuest, only where the eye layer holds the level: around the window it
        // is the room, and the filter would cost the compositor its time for little)
        static XrCompositionLayerSettingsFB superRes{XR_TYPE_COMPOSITION_LAYER_SETTINGS_FB};
        if (x.hasLayerSettings && vr.superRes && !cur->window) {
            superRes.layerFlags = XR_COMPOSITION_LAYER_SETTINGS_QUALITY_SHARPENING_BIT_FB;
            proj.next = &superRes;
        }
        // Meta's recommended resolution for the eye layer, asked each frame (it opens the top GPU level), logged
        if (x.getRecommendedRes) {
            XrRecommendedLayerResolutionGetInfoMETA ri{XR_TYPE_RECOMMENDED_LAYER_RESOLUTION_GET_INFO_META};
            ri.layer = (const XrCompositionLayerBaseHeader*)&proj;
            ri.predictedDisplayTime = x.frame.predictedDisplayTime;
            XrRecommendedLayerResolutionMETA rr{XR_TYPE_RECOMMENDED_LAYER_RESOLUTION_META};
            if (XR_SUCCEEDED(x.getRecommendedRes(x.session, &ri, &rr)) && rr.isValid) {
                const int w = int(rr.recommendedImageDimensions.width);
                x.recMinW = x.recValid ? std::min(w, x.recMinW) : w;
                x.recMaxW = x.recValid ? std::max(w, x.recMaxW) : w;
                x.recValid++;
            }
            x.recSamples++;
            if (x.frame.predictedDisplayTime - x.recLogAt > 10000000000ll) {
                if (x.recLogAt && x.recBaseW)
                    logmsg("OpenXR: the runtime recommends eye widths %d-%d (%.2f-%.2f of the headset's; %d of %d "
                           "frames)", x.recMinW, x.recMaxW, float(x.recMinW) / float(x.recBaseW),
                           float(x.recMaxW) / float(x.recBaseW), x.recValid, x.recSamples);
                x.recLogAt = x.frame.predictedDisplayTime;
                x.recValid = x.recSamples = 0;
            }
        }
        if (cur->window) {  // the frame first: what comes out of the window is drawn over it
            const int bars = frameLayers(winPose, 2.0f * winHalf[0], 2.0f * winHalf[1], &extra[extraCount]);
            for (int i = 0; i < bars; i++)
                layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&extra[extraCount + i];
            extraCount += bars;
        }
        layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&proj;
        if (cur->window) {  // the letter half off the frame's top right corner, over the top bar
            const float k = std::min(1.0f, winHalf[0] / 0.6f);
            const float top = winHalf[1] + 0.025f * 2.0f * winHalf[0];
            cardShow = true;
            cardWidth = 2.0f * winHalf[0];
            cardAt.orientation = winPose.orientation;
            cardAt.position = vadd(winPose.position, qrot(winPose.orientation, {winHalf[0] - 0.10f * k, top - 0.02f, 0.012f}));
        }
        if (cur->hasHud && t.hudValid) {  // the HUD and menus on a panel before you, a little low
            hud.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            hud.space = x.space;
            hud.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            hud.subImage.swapchain = x.hudSwapchain;
            hud.subImage.imageRect = {{0, 0}, {x.hudW, x.hudH}};
            // where the grips and the triggers left it in the mode's frame, or the mode's own place for it
            const Mode hm = cur->table ? kModeTable : cur->window ? kModeWindow : kModeImmersive;
            const XrPosef frame = hudFrame(vr, hm, cur->window ? &winPose : nullptr);
            XrPosef mid = cur->views[0].pose;
            mid.position = vscale(vadd(cur->views[0].pose.position, cur->views[1].pose.position), 0.5f);
            const float aspect = float(x.hudH) / float(x.hudW);
            XrPosef local;
            float w = 1.1f;
            hudLocal(vr, hm, inFrame(frame, mid).position, aspect, winHalf, &local, &w);
            hud.pose = fromFrame(frame, local);
            hud.size = {w, w * aspect};
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&hud;
        }
    }
    // the screen, tilted up around the player's head by the tilt setting
    const float tilt = vr.tilt * 3.14159265f / 180.0f;
    const int eyes = cur ? cur->eyes : 1;
    for (int eye = 0; eye < eyes && haveImage && !immersive; eye++) {
        XrCompositionLayerQuad& quad = quads[eye];
        quad = {XR_TYPE_COMPOSITION_LAYER_QUAD};
        quad.space = x.space;
        quad.eyeVisibility = eyes == 1 ? XR_EYE_VISIBILITY_BOTH : eye == 0 ? XR_EYE_VISIBILITY_LEFT : XR_EYE_VISIBILITY_RIGHT;
        quad.subImage.swapchain = x.swapchain;
        quad.subImage.imageRect = {{eye * s_eyeW, s_scrY}, {s_scrW, s_scrH}};
        quad.pose.orientation = {sinf(tilt / 2), 0.0f, 0.0f, cosf(tilt / 2)};
        quad.pose.position = {0.0f, vr.height + vr.distance * sinf(tilt), -vr.distance * cosf(tilt)};
        quad.size = {vr.width, vr.width * float(s_scrH) / float(s_scrW)};
        if (modeOf(vr) == kModeWindow) {
            // 2.1: the window mode's flat pictures (the movies, the title and the menus) in the window's frame,
            // where the game is played, not on the far screen over black
            float half[2];
            windowHalf(vr, half);
            quad.pose = placeOf(vr, kModeWindow);
            quad.size = {2.0f * half[0], 2.0f * half[1]};
            if (eye == 0) {
                const int bars = frameLayers(quad.pose, quad.size.width, quad.size.height, &extra[extraCount]);
                for (int i = 0; i < bars; i++)
                    layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&extra[extraCount + i];
                extraCount += bars;
            }
        }
        // Meta's supersampling filter, as GalaxyQuest's screen: against the flicker of more texels than the
        // display has pixels for the screen
        static XrCompositionLayerSettingsFB screenSs[2] = {{XR_TYPE_COMPOSITION_LAYER_SETTINGS_FB},
                                                           {XR_TYPE_COMPOSITION_LAYER_SETTINGS_FB}};
        if (x.hasLayerSettings) {
            screenSs[eye].layerFlags = XR_COMPOSITION_LAYER_SETTINGS_NORMAL_SUPER_SAMPLING_BIT_FB;
            quad.next = &screenSs[eye];
        }
        layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&quad;
        if (eye == 0) {  // the letter at the screen's top right corner
            const float k = std::min(1.0f, vr.width / 1.2f);
            cardShow = true;
            cardWidth = vr.width;
            cardAt.orientation = quad.pose.orientation;
            cardAt.position = vadd(quad.pose.position, qrot(quad.pose.orientation, {0.5f * quad.size.width - 0.10f * k,
                                                                                    0.5f * quad.size.height - 0.02f, 0.012f}));
        }
    }
    {
        const int cl = cardLayers(cardShow, cardAt, cardWidth, cardQuads);
        for (int i = 0; i < cl && layerCount < 16; i++)
            layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&cardQuads[i];
    }
    // 2.5.1: on the coaster in the first person, a small crosshair 12 m from the eyes along the right hand's ray (the
    // shots' way: the hand is the nozzle's angle, and the shots leave from Mario, where the eyes are), facing the
    // head, over everything
    if (s_coasterSight && !s_panelOpen && x.aimSpaces[1]) {
        if (!x.sightSwapchain) x.sightSwapchain = makeStaticTexture(64, 64, 3);
        XrSpaceLocation aim{XR_TYPE_SPACE_LOCATION}, head{XR_TYPE_SPACE_LOCATION};
        const XrTime time = x.frame.predictedDisplayTime;
        if (x.sightSwapchain && x.viewSpace && XR_SUCCEEDED(xrLocateSpace(x.aimSpaces[1], x.space, time, &aim)) &&
            XR_SUCCEEDED(xrLocateSpace(x.viewSpace, x.space, time, &head)) &&
            (aim.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
            (aim.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) &&
            (head.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT)) {
            const XrVector3f d = vnorm(qrot(aim.pose.orientation, {0.0f, 0.0f, -1.0f}));
            const XrVector3f p = vadd(head.pose.position, vscale(d, 12.0f));
            const XrVector3f z = vnorm(vsub(head.pose.position, p));
            XrVector3f xa = vcross({0.0f, 1.0f, 0.0f}, z);
            if (vdot(xa, xa) < 1e-6f) xa = {1.0f, 0.0f, 0.0f};
            xa = vnorm(xa);
            XrCompositionLayerQuad& c = extra[extraCount++];
            c = {XR_TYPE_COMPOSITION_LAYER_QUAD};
            c.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            c.space = x.space;
            c.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            c.subImage.swapchain = x.sightSwapchain;
            c.subImage.imageRect = {{0, 0}, {64, 64}};
            c.pose.orientation = qfromAxes(xa, vcross(z, xa), z);
            c.pose.position = p;
            c.size = {0.27f, 0.27f};  // about 1.3 degrees
            if (layerCount < 16) layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&c;
        }
    }
    const int panelFirst = extraCount;
    extraCount += panelLayers(&extra[extraCount]);
    for (int i = panelFirst; i < extraCount && layerCount < 16; i++)
        layers[layerCount++] = (const XrCompositionLayerBaseHeader*)&extra[i];
    ei.layerCount = layerCount;
    ei.layers = layers;
    ok(xrEndFrame(x.session, &ei), "xrEndFrame");
}

void threadMain() {
    Thread& t = s_t;
    pthread_setname_np(pthread_self(), "sms-xr");
    bool made = eglMakeCurrent(t.display, t.surface, t.surface, t.context) && initSession();
    if (made) {
        reproj::init();
        glGenFramebuffers(1, &t.readFbo);
        XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
        rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
        rs.poseInReferenceSpace.orientation.w = 1.0f;
        if (!ok(xrCreateReferenceSpace(s_xr.session, &rs, &s_xr.viewSpace), "xrCreateReferenceSpace (view)"))
            s_xr.viewSpace = XR_NULL_HANDLE;
        panel::init({panelGet, panelSet, panelAction}, s_xr.session, s_xr.srgb);
    }
    {
        std::unique_lock<std::mutex> lk(t.m);
        t.init = made ? 1 : -1;
        t.cv.notify_all();
        if (made) t.cv.wait(lk, [&] { return t.go != 0; });
    }
    if (!made || t.go < 0) {
        eglMakeCurrent(t.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        return;
    }
    logmsg("OpenXR: the XR thread runs the headset's frames");
    for (;;) threadFrame();
}

}  // namespace

bool xrInit() {
    const char* e = getenv("SMS_XR");
    if (e && !strcmp(e, "0")) return false;
    for (const char* key : kSettingKeys)
        if (const char* v = getenv(key)) applySetting(s_xr.vr, key, v);
    readSettings(true);
    s_xr.tvr = s_t.vr = s_xr.vr;
    bool started = false, ready = initInstance() && initThreadContext();
    if (ready) {
        // the session and its swapchains on the XR thread, with its context current
        s_t.thread = std::thread(threadMain);
        started = true;
        std::unique_lock<std::mutex> lk(s_t.m);
        s_t.cv.wait(lk, [] { return s_t.init != 0; });
        ready = s_t.init > 0;
    }
    ready = ready && initActions() && initCopy() && initSlots();
    if (started) {
        {
            std::lock_guard<std::mutex> lk(s_t.m);
            s_t.go = ready ? 1 : -1;
        }
        s_t.cv.notify_all();
        if (ready) s_t.thread.detach();
        else s_t.thread.join();
    }
    if (!ready) {
        logmsg("OpenXR: not available, presenting to the window");
        if (s_xr.session) xrDestroySession(s_xr.session);
        if (s_xr.instance) xrDestroyInstance(s_xr.instance);
        s_xr.session = XR_NULL_HANDLE;
        s_xr.instance = XR_NULL_HANDLE;
        if (s_t.context != EGL_NO_CONTEXT) eglDestroyContext(s_t.display, s_t.context);
        if (s_t.surface != EGL_NO_SURFACE) eglDestroySurface(s_t.display, s_t.surface);
        s_t.context = EGL_NO_CONTEXT;
        s_t.surface = EGL_NO_SURFACE;
        s_xr.active = false;
        return false;
    }
    s_xr.active = true;
    drawDistSetXr(true);  // the adaptive draw distance works on the headset only
    logmsg("OpenXR: screen %.1f m wide, %.1f m away; 3D %s (depth %.2f, far %.2f); reprojection %d", s_xr.vr.width,
           s_xr.vr.distance, s_xr.vr.stereo && stereoAvailable() ? "on" : "off", s_xr.vr.depth, s_xr.vr.far,
           s_xr.vr.reproj);
    return true;
}

bool xrActive() { return s_xr.active; }

bool xrBeginFrame(unsigned fbo[2], int* w, int* h) {
    if (!s_xr.active) return false;
    // the game's frame period (its presents): how much later than the headset's newest frame its next is shown
    const double now = monotonicSeconds();
    if (s_xr.lastPresent > 0.0) {
        const double dt = now - s_xr.lastPresent;
        if (dt > 0.005 && dt < 0.1) s_xr.presentPeriod += (dt - s_xr.presentPeriod) * 0.1;
    }
    s_xr.lastPresent = now;
    const float hz = s_refreshHz.exchange(0.0f);
    if (hz > 0.0f) drawDistSetRefresh(hz);
    const XrTime shownAt = s_t.displayTime.load();
    if (!s_xr.running || !s_t.rendering || !shownAt) {
        if (!s_xr.focused) s_xr.pad = {};
        return false;
    }
    s_xr.gameTime = shownAt + XrTime(s_xr.presentPeriod * 1e9);
    updateInput();
    applyPanelChanges();
    readSettings(false);
    updateIpd();
    // The frame being presented was drawn as set at the last present: the
    // diorama with the eyes located then, or the screen.
    s_xr.frameImmersive = s_xr.nextImmersive;
    s_xr.frameTable = s_xr.nextTable;
    s_xr.frameWindow = s_xr.nextWindow;
    s_xr.frameWindowPose = s_xr.nextWindowPose;
    s_xr.frameWindowHalf[0] = s_xr.nextWindowHalf[0];
    s_xr.frameWindowHalf[1] = s_xr.nextWindowHalf[1];
    s_xr.frameViews[0] = s_xr.nextViews[0];
    s_xr.frameViews[1] = s_xr.nextViews[1];
    // The next frame: the diorama (it needs both eyes' EFBs) or the screen,
    // in 3D or not.
    const VrSettings& vr = s_xr.vr;
    const Mode mode = modeOf(vr);
    bool imm = false, fp = false;
    XrView drawViews[2] = {s_xr.views[0], s_xr.views[1]};
    // where the mode's world is in the room: the eyes are given in its frame (its anchor at the origin, or the
    // window's middle)
    XrPosef place = placeOf(vr, mode);
    float winHalf[2];
    windowHalf(vr, winHalf);
    if (s_xr.pictureFbo[1] && s_xr.viewsValid) {
        float proj[2][16], view[2][16];
        VrParams p;
        p.scale = vr.worldScale / 500.0f;
        p.distance = vr.dioramaDistance;
        p.height = vr.dioramaHeight;
        if (vr.table) {
            p.table = true;
            p.halfX = 0.5f * vr.tableWidth;
            p.halfZ = 0.5f * vr.tableDepth;
            p.below = 0.25f * std::min(vr.tableWidth, vr.tableDepth);
            p.fade = 0.08f * std::min(vr.tableWidth, vr.tableDepth);
            p.scale = vr.tableWidth / (vr.tableSpan * 100.0f);  // a game unit is a centimetre
            p.distance = 0.0f;  // the anchor is the table's place
            p.height = 0.0f;
            if (vr.sphere) {
                // the bubble: Mario where the table's middle was, the centre a little below him
                // (more of the ground and the water's bottom under him), the span across its diameter
                p.sphere = true;
                p.halfX = p.halfZ = 0.5f * vr.bubbleSize;
                p.drop = 0.2f * p.halfX;
                p.below = p.halfX + p.drop;
                p.fade = 0.08f * vr.bubbleSize;  // 0.16 of the radius, as the world's shader fades the alpha
                p.scale = vr.bubbleSize / (vr.tableSpan * 100.0f);
            }
        } else if (mode == kModeWindow) {
            // the window: Mario windowDepth behind its middle, a little low
            p.scale = vr.windowScale / 500.0f;
            p.distance = vr.windowDepth;
            p.height = 0.25f * winHalf[1] + vr.windowLift;
            p.window = true;
            p.winHalfW = winHalf[0];
            p.winHalfH = winHalf[1];
            p.popout = vr.windowPopout;
        } else {
            p.distance = 0.0f;  // the anchor is the world's place
            p.height = 0.0f;
        }
        // 2.3.2: the right stick's up and down left to the game camera: the world turns with its pitch too
        p.followPitch = !vr.stickLift && !vr.table && (mode == kModeWindow || mode == kModeImmersive);
        // 2.5: the hose's first person (gx_vr): the eyes' height above the floor sets its scale; the window's tilt
        // is undone in it; from the move in to the end of the move out the world is not cut by the table or the
        // window, and the eyes see all of it
        p.hose = vr.hose;
        p.seeThrough = vr.seeThrough;
        p.coasterSnap = vr.coasterSnap;
        p.level = mode == kModeWindow ? -vr.windowPitch * kDeg : 0.0f;
        if (s_xr.stageSpace && s_xr.viewSpace && s_xr.gameTime) {
            XrSpaceLocation head{XR_TYPE_SPACE_LOCATION};
            if (XR_SUCCEEDED(xrLocateSpace(s_xr.viewSpace, s_xr.stageSpace, s_xr.gameTime, &head)) &&
                (head.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT))
                p.eyeHeight = head.pose.position.y;
        }
        fp = vrFirstPerson() > 0.0f;
        if (fp) p.table = p.sphere = p.window = false;
        for (int e = 0; e < 2; e++) {
            XrFovf& f = drawViews[e].fov;
            eyeView(inFrame(place, s_xr.views[e].pose), view[e]);
            if (fp) {
                const float k = vr.dioramaFov;
                f.angleLeft = atanf(tanf(f.angleLeft) * k);
                f.angleRight = atanf(tanf(f.angleRight) * k);
                f.angleUp = atanf(tanf(f.angleUp) * k);
                f.angleDown = atanf(tanf(f.angleDown) * k);
            } else if (vr.table) {
                // the table only: all the picture's pixels on it, wherever it is in the view
                tableFov(view[e], p, f);
            } else if (mode == kModeWindow) {
                // the window only
                windowFov(view[e], winHalf, vr.windowPopout, f);
            } else {
                // the middle of the view only: the picture's pixels over fewer degrees (the rest stays dark)
                const float k = vr.dioramaFov;
                f.angleLeft = atanf(tanf(f.angleLeft) * k);
                f.angleRight = atanf(tanf(f.angleRight) * k);
                f.angleUp = atanf(tanf(f.angleUp) * k);
                f.angleDown = atanf(tanf(f.angleDown) * k);
            }
            eyeProjection(f, 0.05f, 2000.0f, proj[e]);
        }
        // the movies on the flat screen, the VR mode again once they end
        imm = vrConfigure(mode != kModeScreen && !moviePlaying(), proj, view, p);
    } else {
        float none[2][16] = {};
        vrConfigure(false, none, none, VrParams());
    }
    s_xr.nextImmersive = imm;
    s_coasterSight = imm && vrCoasterSight();
    s_xr.nextTable = imm && vr.table && !fp;
    s_xr.nextWindow = imm && mode == kModeWindow && !fp;
    s_xr.nextWindowPose = place;
    s_xr.nextWindowHalf[0] = winHalf[0];
    s_xr.nextWindowHalf[1] = winHalf[1];
    s_xr.nextViews[0] = drawViews[0];
    s_xr.nextViews[1] = drawViews[1];
    s_xr.frameScreen3d = s_xr.nextScreen3d;
    s_xr.nextScreen3d = vr.stereo && mode == kModeScreen;
    s_xr.stereo = (s_xr.frameScreen3d || s_xr.frameImmersive) && s_xr.pictureFbo[1];
    // a bigger world looks nearer to the eyes: less separation
    stereoConfigure((s_xr.nextScreen3d || imm) && s_xr.pictureFbo[1], s_xr.ipd / vr.width / vr.worldScale, vr.depth, vr.far);
    // the next frame's eyes' depth, for the reprojection (the diorama's only)
    eyeDepthRequest(imm && s_xr.pictureFbo[1] && vr.reproj > 0, kDepthEyeW, kDepthEyeH, 0.05f, 2000.0f,
                    reproj::kDepthRef);
    g_presentStretch = s_xr.frameImmersive;  // each eye's picture fills its image
    fbo[0] = s_xr.pictureFbo[0];
    fbo[1] = s_xr.stereo ? s_xr.pictureFbo[1] : 0;
    // the VR modes fill the eye's image; the screen its 16:9 part
    s_xr.picW = s_xr.frameImmersive ? s_eyeW : s_scrW;
    s_xr.picH = s_xr.frameImmersive ? s_eyeH : s_scrH;
    *w = s_xr.picW;
    *h = s_xr.picH;
    s_xr.inFrame = true;
    return true;
}

void xrEndFrame() {
    if (!s_xr.inFrame) return;
    s_xr.inFrame = false;
    g_presentStretch = 0;
    Thread& t = s_t;
    // a slot to write: a free one, else the one handed over and not yet taken (the newest frame wins)
    int w = -1;
    {
        std::lock_guard<std::mutex> lk(t.m);
        for (int i = 0; i < kSlots && w < 0; i++)
            if (t.slots[i].state == kFree) w = i;
        for (int i = 0; i < kSlots && w < 0; i++)
            if (t.slots[i].state == kPending) w = i;
        if (w >= 0) t.slots[w].state = kGame;
    }
    if (w < 0) return;
    Slot& s = t.slots[w];
    if (s.released) {  // the XR thread's last reads of it
        glWaitSync(s.released, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(s.released);
        s.released = nullptr;
    }
    if (s.ready) {  // handed over before and never taken
        glDeleteSync(s.ready);
        s.ready = nullptr;
    }
    const int eyes = s_xr.stereo ? 2 : 1;
    glcInvalidate();
    glBindFramebuffer(GL_FRAMEBUFFER, s.fbo);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(s_xr.copyProg);
    glUniform1i(s_xr.copyULinear, s_xr.srgb ? 1 : 0);
    glUniform1i(s_xr.copyUFlip, 0);
    glUniform1i(s_xr.copyUAlpha, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindSampler(0, 0);
    glBindVertexArray(0);
    float bg[3];
    const bool masked = s_xr.frameTable && vrTableMaskTexture(0, bg);
    glUniform1i(s_xr.copyUMasked, masked ? 1 : 0);
    if (masked) glUniform3f(s_xr.copyUBg, bg[0], bg[1], bg[2]);
    const bool win = s_xr.frameWindow && eyes == 2;
    float winBg[3];
    const bool winMasked = win && vrTableMaskTexture(0, winBg);
    glUniform1i(s_xr.copyUWindow, win ? (winMasked ? 2 : 1) : 0);
    for (int eye = 0; eye < eyes; eye++) {  // left half, right half
        glViewport(eye * s_eyeW, s_xr.frameImmersive ? 0 : s_scrY, s_xr.picW, s_xr.picH);
        glUniform2f(s_xr.copyUSrc, float(s_xr.picW) / float(s_eyeW), float(s_xr.picH) / float(s_eyeH));
        if (win) {
            // the eye's lines of sight in the window's space: (u, v) of its picture to its frustum's tangents,
            // turned from the eye to the window
            const XrView& v = s_xr.frameViews[eye];
            const XrPosef we = inFrame(s_xr.frameWindowPose, v.pose);
            const float tl = tanf(v.fov.angleLeft), tr = tanf(v.fov.angleRight);
            const float td = tanf(v.fov.angleDown), tu = tanf(v.fov.angleUp);
            const float K[3][3] = {{tr - tl, 0.0f, tl}, {0.0f, tu - td, td}, {0.0f, 0.0f, -1.0f}};
            const XrVector3f cx = qrot(we.orientation, {1, 0, 0}), cy = qrot(we.orientation, {0, 1, 0}),
                             cz = qrot(we.orientation, {0, 0, 1});
            const float R[3][3] = {{cx.x, cy.x, cz.x}, {cx.y, cy.y, cz.y}, {cx.z, cy.z, cz.z}};
            float M[9];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) M[c * 3 + r] = R[r][0] * K[0][c] + R[r][1] * K[1][c] + R[r][2] * K[2][c];
            glUniformMatrix3fv(s_xr.copyUWinM, 1, GL_FALSE, M);
            glUniform3f(s_xr.copyUWinO, we.position.x, we.position.y, we.position.z);
            glUniform2f(s_xr.copyUWinHalf, s_xr.frameWindowHalf[0], s_xr.frameWindowHalf[1]);
            if (winMasked) {
                glActiveTexture(GL_TEXTURE1);
                glBindSampler(1, 0);
                glBindTexture(GL_TEXTURE_2D, vrTableMaskTexture(eye, winBg));
                glActiveTexture(GL_TEXTURE0);
            }
        }
        if (masked) {
            glActiveTexture(GL_TEXTURE1);
            glBindSampler(1, 0);
            glBindTexture(GL_TEXTURE_2D, vrTableMaskTexture(eye, bg));
            glActiveTexture(GL_TEXTURE0);
        }
        glBindTexture(GL_TEXTURE_2D, s_xr.pictureTex[eye]);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glUniform1i(s_xr.copyUMasked, 0);
    glUniform1i(s_xr.copyUWindow, 0);

    // the diorama's HUD panel: the frame's HUD and 2D, premultiplied
    int hw = 0, hh = 0;
    const GLuint hudTex = s_xr.frameImmersive ? vrHudTexture(&hw, &hh) : 0;
    s.hasHud = hudTex && hw > 0 && hh > 0;
    if (s.hasHud) {
        if (s.hudW != hw || s.hudH != hh) {
            if (s.hudFbo) glDeleteFramebuffers(1, &s.hudFbo);
            if (s.hud) glDeleteTextures(1, &s.hud);
            s.hud = makeTexture(s_xr.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8, hw, hh);
            s.hudFbo = makeFbo(s.hud);
            s.hudW = hw;
            s.hudH = hh;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, s.hudFbo);
        glViewport(0, 0, hw, hh);
        glUniform1i(s_xr.copyUFlip, 1);
        glUniform1i(s_xr.copyUAlpha, 1);
        glBindTexture(GL_TEXTURE_2D, hudTex);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glUniform1i(s_xr.copyUFlip, 0);
        glUniform1i(s_xr.copyUAlpha, 0);
    }

    // the eyes' depth of this frame (gx_render drew it at the display copy), for the reprojection
    bool fresh = false;
    const GLuint depthTex = eyeDepthTake(&fresh);
    s.hasDepth = fresh && depthTex && s.depth && s_xr.frameImmersive && eyes == 2;
    if (s.hasDepth) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, t.depthReadFbo);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, depthTex, 0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s.depthFbo);
        glBlitFramebuffer(0, 0, 2 * kDepthEyeW, kDepthEyeH, 0, 0, 2 * kDepthEyeW, kDepthEyeH, GL_COLOR_BUFFER_BIT,
                          GL_NEAREST);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glcInvalidate();

    s.tag = ++t.tag;
    s.immersive = s_xr.frameImmersive;
    s.table = s_xr.frameTable;
    s.window = win;
    s.windowPose = s_xr.frameWindowPose;
    s.windowHalf[0] = s_xr.frameWindowHalf[0];
    s.windowHalf[1] = s_xr.frameWindowHalf[1];
    s.eyes = eyes;
    s.views[0] = s_xr.frameViews[0];
    s.views[1] = s_xr.frameViews[1];
    // (vrFrame took them at this frame's display copy; the place is the one its eyes were given in)
    s.motionOk = s.hasDepth && vrDrawnMotion(s.stageFromWorld, s.marioStage);
    s.place = s_xr.frameWindowPose;
    s.vr = s_xr.vr;
    s.ready = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    {
        std::lock_guard<std::mutex> lk(t.m);
        for (Slot& o : t.slots)
            if (o.state == kPending) o.state = kFree;  // not taken: this one is newer
        s.state = kPending;
        t.vr = s_xr.vr;
    }

    // the internal resolution for the next frame (gx_dynres.h)
    const float share = dynresFrame(t.rendering.load() && s_xr.focused, t.shown.load());
    // under the mode's own top (the panel's Resolución máxima)
    const Mode m = s_xr.nextImmersive ? modeOf(s_xr.vr) : kModeScreen;
    const float r = m == kModeWindow ? s_xr.vr.resWindow : m == kModeTable ? s_xr.vr.resTable
                  : m == kModeImmersive ? s_xr.vr.resImmersive : 0.0f;
    const float top = r > 0.0f ? std::min(r, renderScaleMax()) : renderScaleMax();
    setRenderScale(top * share);
}

void xrRumble(int strength) {
    if (!s_xr.active || !s_xr.running) return;
    if (strength == s_xr.rumbleNow) return;
    s_xr.rumbleNow = strength;
    for (XrPath hand : s_xr.hands) {
        XrHapticActionInfo hi{XR_TYPE_HAPTIC_ACTION_INFO};
        hi.action = s_xr.rumble;
        hi.subactionPath = hand;
        if (strength <= 0) {
            xrStopHapticFeedback(s_xr.session, &hi);
            continue;
        }
        XrHapticVibration v{XR_TYPE_HAPTIC_VIBRATION};
        v.amplitude = float(strength) / 65535.0f;
        v.duration = 5000000000LL;  // 5 s, as for SDL controllers: platform/pad stops it
        v.frequency = XR_FREQUENCY_UNSPECIFIED;
        xrApplyHapticFeedback(s_xr.session, &hi, (const XrHapticBaseHeader*)&v);
    }
}

}  // namespace gx

// 2.1: the update letter's state, from Updates.java (any thread), and its presses, taken by it
extern "C" JNIEXPORT void JNICALL Java_io_github_them3dium_mareshine_Updates_nativeUpdateState(JNIEnv* env, jclass,
                                                                                               jstring kind, jstring line) {
    auto str = [env](jstring j) {
        std::string out;
        if (!j) return out;
        const char* c = env->GetStringUTFChars(j, nullptr);
        if (c) out = c, env->ReleaseStringUTFChars(j, c);
        return out;
    };
    std::lock_guard<std::mutex> lk(gx::s_cardLock);
    gx::s_cardKind = str(kind);
    gx::s_cardLine = str(line);
}

extern "C" JNIEXPORT jboolean JNICALL Java_io_github_them3dium_mareshine_Updates_nativeUpdateTakePress(JNIEnv*, jclass) {
    return gx::s_cardPress.exchange(false) ? JNI_TRUE : JNI_FALSE;
}

extern "C" int sms_gx_xr_pad(struct SmsXrPad* out) {
    if (!gx::s_xr.active || !gx::s_xr.focused) return 0;
    *out = gx::s_xr.pad;
    return 1;
}
