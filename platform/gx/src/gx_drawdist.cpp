// Draw distances changed while playing, and the adaptive draw distance (see
// gx_drawdist.h).
//
// The game on the Quest is held back by the CPU sending draws, not by the GPU,
// so what helps is drawing fewer objects: when a second after another runs
// slow (3 s), the share of the draw distance drops 0.1, down to
// SMS_VR_ADAPTIVE_MIN; after 10 s at full speed it grows 0.1 again, the last
// step back to 1 after 30 s. A step up that does not hold (a drop within
// 20 s) makes the next one wait twice as long, up to 8 times. Each stage
// starts again at full distance.
//
// Slow is below 28 fps and full speed 29.5 fps or more, for the game's 30 fps
// (the frame rate mod's 60 alike, doubled), but no more than the headset can
// show: at 72 Hz a frame lasts 3 refreshes, 24 fps, so 93% and 98% of that.
//
// Only ordinary play on the headset counts: talks and cutscenes draw at full
// distance, and the pause menu, menus and loading neither count nor change
// anything. Distances never drop below 25 m, and Mario is never cut (the
// decomp's distance tests leave him out).
#include "gx_drawdist.h"
#include "gx_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// the game's frame rate (platform/port_framerate), 30 when not set
extern "C" __attribute__((weak)) int port_active_frame_rate;

namespace gx {
namespace {

struct DrawDist {
    bool init = false;
    float npc = -1.0f;    // cm, SMS_VR_NPC_DISTANCE (0 no limit, below 0 not set)
    float actor = -1.0f;  // cm, SMS_VR_ACTOR_DISTANCE (0 or less: not set)
    bool adaptive = true;
    int minStep = 5;      // SMS_VR_ADAPTIVE_MIN in tenths
    int step = 10;        // the share now, in tenths
    bool xr = false;      // the headset's session exists
    float refresh = 0;    // Hz, the headset's (0: not known)
    // what the game is doing: GXPC_SetPlayState, -1 when it did not say this frame
    int play = 0, reported = -1;
    // frames counted in the current second
    double secondStart = 0, last = 0;
    int frames = 0;
    int lowSeconds = 0, highSeconds = 0;
    double lastUp = -1, lastDown = -1;
    int upWait = 1;  // the next step up waits this many times longer
};
DrawDist s_dd;

const double kLowFps = 28.0, kHighFps = 29.5;  // for 30 fps
const int kDownAfter = 3, kUpAfter = 10, kLastUpAfter = 30;
const float kFloor = 2500.0f;  // cm: no distance from the camera drops below 25 m

bool isOn(const char* v) {
    return !(!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "no") || !strcmp(v, "false"));
}

// Full distance again, and the counts with it.
void reset(const char* why) {
    if (s_dd.step != 10) logmsg("[adaptive] scale 1.0 (%s)", why);
    s_dd.step = 10;
    s_dd.upWait = 1;
    s_dd.lastUp = s_dd.lastDown = -1;
    s_dd.lowSeconds = s_dd.highSeconds = 0;
}

bool apply(const char* key, const char* v) {
    float f = (float)atof(v);
    if (!strcmp(key, "SMS_VR_NPC_DISTANCE")) {
        s_dd.npc = f <= 0.0f ? 0.0f : (f < 5.0f ? 5.0f : f > 500.0f ? 500.0f : f) * 100.0f;
    } else if (!strcmp(key, "SMS_VR_ACTOR_DISTANCE")) {
        s_dd.actor = f <= 0.0f ? -1.0f : (f < 10.0f ? 10.0f : f > 500.0f ? 500.0f : f) * 100.0f;
    } else if (!strcmp(key, "SMS_VR_ADAPTIVE")) {
        s_dd.adaptive = isOn(v);
        if (!s_dd.adaptive) reset("off");
    } else if (!strcmp(key, "SMS_VR_ADAPTIVE_MIN")) {
        int m = (int)lroundf(f * 10.0f);
        s_dd.minStep = m < 3 ? 3 : m > 10 ? 10 : m;
        if (s_dd.step < s_dd.minStep) s_dd.step = s_dd.minStep;
    } else {
        return false;
    }
    return true;
}

void ensureInit() {
    if (s_dd.init) return;
    s_dd.init = true;
    const char* keys[] = {"SMS_VR_NPC_DISTANCE", "SMS_VR_ACTOR_DISTANCE", "SMS_VR_ADAPTIVE", "SMS_VR_ADAPTIVE_MIN"};
    for (const char* key : keys)
        if (const char* v = getenv(key)) apply(key, v);
}

// A new second starts at `now`; the counts of seconds in a row too when `all`.
void restart(double now, bool all) {
    s_dd.secondStart = now;
    s_dd.frames = 0;
    if (all) s_dd.lowSeconds = s_dd.highSeconds = 0;
}

}  // namespace

bool drawDistSetting(const char* key, const char* value) {
    ensureInit();
    return apply(key, value);
}

void drawDistSetXr(bool active) {
    s_dd.xr = active;
    if (!active) reset("no headset");
}

void drawDistSetRefresh(float hz) { s_dd.refresh = hz; }

void drawDistFrame(double now) {
    ensureInit();
    const bool playing = s_dd.reported == 1;
    s_dd.play = s_dd.reported < 0 ? 0 : s_dd.reported;
    s_dd.reported = -1;
    const double gap = now - s_dd.last;
    s_dd.last = now;
    if (!s_dd.adaptive || !s_dd.xr || !playing) {
        restart(now, true);
        return;
    }
    if (gap > 0.5) {  // a hitch (loading, the headset taken off): not the game's pace
        restart(now, false);
        return;
    }
    s_dd.frames++;
    const double span = now - s_dd.secondStart;
    if (span < 1.0) return;
    const double fps = s_dd.frames / span;
    restart(now, false);

    // the game's frame rate, and what the headset can show of it: each frame
    // a whole number of refreshes
    const double target = &port_active_frame_rate && port_active_frame_rate > 0 ? port_active_frame_rate : 30;
    const double cap = s_dd.refresh > 0 ? s_dd.refresh / ceil(s_dd.refresh / target - 0.01) : target;
    const double low = fmin(kLowFps * target / 30.0, 0.93 * cap);
    const double high = fmin(kHighFps * target / 30.0, 0.98 * cap);
    if (fps < low) {
        s_dd.lowSeconds++;
        s_dd.highSeconds = 0;
    } else if (fps >= high) {
        s_dd.highSeconds++;
        s_dd.lowSeconds = 0;
    } else {
        s_dd.lowSeconds = s_dd.highSeconds = 0;
    }
    // a step up that has held a minute: the next one waits as usual again
    if (s_dd.upWait > 1 && s_dd.lastUp > s_dd.lastDown && now - s_dd.lastUp > 60.0) s_dd.upWait = 1;

    if (s_dd.lowSeconds >= kDownAfter && s_dd.step > s_dd.minStep) {
        if (s_dd.lastUp >= 0 && now - s_dd.lastUp < 20.0 && s_dd.upWait < 8) s_dd.upWait *= 2;
        s_dd.step--;
        s_dd.lastDown = now;
        s_dd.lowSeconds = s_dd.highSeconds = 0;
        logmsg("[adaptive] scale %.1f (fps %.1f)", s_dd.step / 10.0, fps);
    } else if (s_dd.step < 10) {
        const int need = (s_dd.step == 9 ? kLastUpAfter : kUpAfter) * s_dd.upWait;
        if (s_dd.highSeconds >= need) {
            s_dd.step++;
            s_dd.lastUp = now;
            s_dd.lowSeconds = s_dd.highSeconds = 0;
            logmsg("[adaptive] scale %.1f (fps %.1f)", s_dd.step / 10.0, fps);
        }
    }
}

}  // namespace gx

using namespace gx;

extern "C" float GXPC_NpcDrawDistance(float fallback) {
    ensureInit();
    return s_dd.npc >= 0.0f ? s_dd.npc : fallback;
}

extern "C" float GXPC_ActorDrawDistance(float fallback) {
    ensureInit();
    return s_dd.actor > 0.0f ? s_dd.actor : fallback;
}

extern "C" float GXPC_AdaptiveDrawDistance(float dist) {
    // talks and cutscenes: their cameras start far from what they show
    if (dist <= 0.0f || s_dd.step >= 10 || s_dd.play == 2) return dist;
    const float minDist = dist < kFloor ? dist : kFloor;
    const float d = dist * (s_dd.step / 10.0f);
    return d > minDist ? d : minDist;
}

extern "C" void GXPC_SetPlayState(int state) {
    s_dd.reported = state;
    s_dd.play = state;
}

extern "C" void GXPC_DrawDistanceNewStage(void) { reset("new stage"); }

// 1 during talks and cutscenes (their cameras start far from what they show), else 0.
extern "C" int GXPC_InCutscene(void) { return s_dd.play == 2 ? 1 : 0; }
