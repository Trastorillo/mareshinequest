// Dynamic resolution and the thermal cap on the headset (see gx_dynres.h). Ported from WakerQuest's
// native/src/pc/game_hooks/pc_vr_dynres.cpp (Trasto's), with these differences:
// - A step changes gx_render's scale (a smaller corner of the same EFB), not the EFB's size: no hitch, so the 2 s
//   after a step only wait for the rate to settle.
// - The rate: the lower of the game's frames (one per present) and the frames the XR thread took (gx_xr's slots),
//   over windows of 1 s; a second with none taken (the headset not rendering) is not counted.
// - The game here is often held back by the CPU (draws sent), not the GPU: a step down that does not raise the
//   rate by 1 fps while the GPU is not busy (under 90 %, or unreadable) holds further steps down for 30 s.
//
// The policy (WakerQuest 2.2's): down one step after SMS_VR_DYNRES_DOWN_S windows (1) under SMS_VR_DYNRES_LOW_FPS
// (27), two under SMS_VR_DYNRES_DROP2_FPS (20); up one after SMS_VR_DYNRES_UP_S windows (10) at
// SMS_VR_DYNRES_HIGH_FPS (29.5) or more with the headset showing most of the game's frames. A step up that drops
// again within 20 s doubles the next wait (up to 120 s); a minute at a level resets it. Never under
// SMS_VR_DYNRES_MIN (0.7). With the frame rate mod at 60 fps the thresholds double.
//
// The thermal cap (SMS_VR_THERMAL): on a thread of its own every 5 s, AThermal's headroom forecast for 10 s ahead
// (1.0 = severe throttling) and its status; hot (headroom at SMS_VR_THERMAL_HIGH, 0.85, or more, or the status
// moderate or worse): a step down at once and another every 20 s while hot, never under SMS_VR_THERMAL_MIN (0.6);
// cool (headroom under SMS_VR_THERMAL_LOW, 0.7) for 60 s: a step up. The lower of the two caps is drawn.
#include "gx_dynres.h"
#include "gx_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <thread>

#ifdef __ANDROID__
#include <dlfcn.h>
#endif

// the game's frame rate (platform/port_framerate), 30 when not set
extern "C" __attribute__((weak)) int port_active_frame_rate;

namespace gx {
namespace {

const float kFactors[] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f};
const int kLevels = int(sizeof(kFactors) / sizeof(kFactors[0]));
const uint64_t kSecondNs = 1000000000ull;
const uint64_t kLongFrameNs = 250000000ull;  // a load or a hitch: not counted
const uint64_t kHitchNs = 100000000ull;      // a frame this long in a window: one step down at most
const unsigned kUpWindowsMax = 120;
const uint64_t kSettleNs = 2 * kSecondNs;       // after a step: the rate to settle
const uint64_t kUnstableNs = 20 * kSecondNs;    // a step down this soon after a step up
const uint64_t kStableNs = 60 * kSecondNs;      // a level held this long: the wait back to the usual
const uint64_t kNoGainHoldNs = 30 * kSecondNs;  // no gain from a step down: no more for this long

uint64_t monotonicNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * kSecondNs + uint64_t(ts.tv_nsec);
}

float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
bool isOn(const char* v) {
    return !(!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "no") || !strcmp(v, "false"));
}

struct Settings {
    bool dynres = true;
    float minFraction = 0.7f;
    float lowFps = 27.0f, highFps = 29.5f, drop2Fps = 20.0f;
    float downS = 1.0f, upS = 10.0f;
    bool thermal = true;
    float thermalMin = 0.6f, thermalHigh = 0.85f, thermalLow = 0.7f;
};
Settings s_set;
bool s_setInit = false;

bool apply(const char* key, const char* v) {
    const float f = float(atof(v));
    Settings& s = s_set;
    if (!strcmp(key, "SMS_VR_DYNRES")) s.dynres = isOn(v);
    else if (!strcmp(key, "SMS_VR_DYNRES_MIN")) s.minFraction = clampf(f, 0.5f, 1.0f);
    else if (!strcmp(key, "SMS_VR_DYNRES_LOW_FPS")) s.lowFps = clampf(f, 5.0f, 60.0f);
    else if (!strcmp(key, "SMS_VR_DYNRES_HIGH_FPS")) s.highFps = clampf(f, 5.0f, 60.0f);
    else if (!strcmp(key, "SMS_VR_DYNRES_DROP2_FPS")) s.drop2Fps = clampf(f, 0.0f, 60.0f);
    else if (!strcmp(key, "SMS_VR_DYNRES_DOWN_S")) s.downS = clampf(f, 1.0f, 30.0f);
    else if (!strcmp(key, "SMS_VR_DYNRES_UP_S")) s.upS = clampf(f, 1.0f, 120.0f);
    else if (!strcmp(key, "SMS_VR_THERMAL")) s.thermal = isOn(v);
    else if (!strcmp(key, "SMS_VR_THERMAL_MIN")) s.thermalMin = clampf(f, 0.5f, 1.0f);
    else if (!strcmp(key, "SMS_VR_THERMAL_HIGH")) s.thermalHigh = clampf(f, 0.3f, 1.5f);
    else if (!strcmp(key, "SMS_VR_THERMAL_LOW")) s.thermalLow = clampf(f, 0.1f, 1.4f);
    else return false;
    if (s.highFps < s.lowFps + 1.0f) s.highFps = s.lowFps + 1.0f;
    if (s.thermalLow > s.thermalHigh - 0.05f) s.thermalLow = s.thermalHigh - 0.05f;
    return true;
}

void ensureInit() {
    if (s_setInit) return;
    s_setInit = true;
    const char* keys[] = {"SMS_VR_DYNRES", "SMS_VR_DYNRES_MIN", "SMS_VR_DYNRES_LOW_FPS", "SMS_VR_DYNRES_HIGH_FPS",
                          "SMS_VR_DYNRES_DROP2_FPS", "SMS_VR_DYNRES_DOWN_S", "SMS_VR_DYNRES_UP_S", "SMS_VR_THERMAL",
                          "SMS_VR_THERMAL_MIN", "SMS_VR_THERMAL_HIGH", "SMS_VR_THERMAL_LOW"};
    for (const char* key : keys)
        if (const char* v = getenv(key)) apply(key, v);
}

// The lowest level a fraction of the scale allows
int floorLevelOf(float minFraction) {
    int level = 0;
    while (level + 1 < kLevels && kFactors[level + 1] >= minFraction - 0.001f) level++;
    return level;
}

// The GPU's load in percent (Adreno's kgsl), -1 when it cannot be read (the app's SELinux domain may not)
float gpuBusy() {
    static bool readable = true;
    if (!readable) return -1.0f;
    FILE* f = fopen("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage", "r");
    if (!f) {
        readable = false;
        return -1.0f;
    }
    float v = -1.0f;
    if (fscanf(f, "%f", &v) != 1) v = -1.0f;
    fclose(f);
    return v;
}

// ---- the thermal cap ------------------------------------------------------------------------------------------

#ifdef __ANDROID__
// AThermal (API 30 and 31), looked up at run time: the app's minimum is older
struct AThermalManager;
typedef AThermalManager* (*AcquireFn)();
typedef int (*StatusFn)(AThermalManager*);
typedef float (*HeadroomFn)(AThermalManager*, int);
enum { kStatusError = -1, kStatusNone = 0, kStatusLight, kStatusModerate, kStatusSevere, kStatusCritical,
       kStatusEmergency, kStatusShutdown };
#endif

const uint64_t kThermalPollNs = 5 * kSecondNs;
const uint64_t kThermalDownNs = 20 * kSecondNs;
const uint64_t kThermalUpNs = 60 * kSecondNs;
const uint64_t kThermalLogNs = 30 * kSecondNs;

std::atomic_bool s_thermalOn{false};
std::atomic<float> s_thermalHigh{0.85f}, s_thermalLow{0.7f};
std::atomic_int s_thermalFloor{4};
std::atomic_int s_thermalLevel{0};  // set by the thermal thread

const char* statusName(int status) {
    static const char* names[] = {"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"};
    return status >= 0 && status <= 6 ? names[status] : "unknown";
}

void thermalThread() {
#ifdef __ANDROID__
    void* lib = dlopen("libandroid.so", RTLD_NOW);
    AcquireFn acquire = lib ? (AcquireFn)dlsym(lib, "AThermal_acquireManager") : nullptr;
    StatusFn status = lib ? (StatusFn)dlsym(lib, "AThermal_getCurrentThermalStatus") : nullptr;
    HeadroomFn headroomFn = lib ? (HeadroomFn)dlsym(lib, "AThermal_getThermalHeadroom") : nullptr;
    AThermalManager* manager = acquire ? acquire() : nullptr;
    logmsg("[thermal] on (%s%s; down at headroom %.2f or status moderate, up after 60 s under %.2f, down to %.2f)",
           manager ? "AThermal" : "no AThermal manager: off", manager && !headroomFn ? ", status only" : "",
           s_thermalHigh.load(), s_thermalLow.load(), kFactors[s_thermalFloor.load()]);
    if (!manager || !status) return;
    int level = 0;
    uint64_t stepNs = 0, coolSince = 0, logNs = 0;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(kThermalPollNs));
        if (!s_thermalOn.load()) {
            if (level != 0) logmsg("[thermal] off: the cap lifted");
            level = 0;
            s_thermalLevel.store(0);
            coolSince = stepNs = 0;
            continue;
        }
        const uint64_t now = monotonicNs();
        const float headroom = headroomFn ? headroomFn(manager, 10) : NAN;
        const int st = status(manager);
        const bool hasHeadroom = std::isfinite(headroom);
        const bool hasStatus = st >= kStatusNone;
        const float high = s_thermalHigh.load(), low = s_thermalLow.load();
        bool hot = false, cool = false;
        if (hasHeadroom || hasStatus) {
            hot = (hasHeadroom && headroom >= high) || (hasStatus && st >= kStatusModerate);
            cool = !hot && (!hasStatus || st < kStatusModerate) && (hasHeadroom ? headroom < low : st == kStatusNone);
        }
        const int floor = s_thermalFloor.load();
        int next = std::min(level, floor);
        const char* why = nullptr;
        if (hot) {
            coolSince = 0;
            if (next < floor && (next == 0 || now - stepNs >= kThermalDownNs)) {
                next++;
                why = "hot";
            }
        } else if (cool) {
            if (coolSince == 0) coolSince = now;
            if (next > 0 && now - coolSince >= kThermalUpNs) {
                next--;
                coolSince = now;
                why = "cool";
            }
        } else {
            coolSince = 0;
        }
        if (next != level) {
            logmsg("[thermal] %s (headroom %.2f, status %s): scale %.2f -> %.2f", why ? why : "thermal_min raised",
                   headroom, statusName(st), kFactors[level], kFactors[next]);
            level = next;
            stepNs = now;
            s_thermalLevel.store(level);
            logNs = now;
        } else if (now - logNs >= kThermalLogNs) {
            logmsg("[thermal] headroom %.2f, status %s; cap %.2f", headroom, statusName(st), kFactors[level]);
            logNs = now;
        }
    }
#endif
}

int thermalLevel() {
    static bool started = false;
    s_thermalOn.store(s_set.thermal);
    s_thermalHigh.store(s_set.thermalHigh);
    s_thermalLow.store(s_set.thermalLow);
    s_thermalFloor.store(floorLevelOf(s_set.thermalMin));
    if (!s_set.thermal) return 0;
    if (!started) {
        started = true;
        std::thread(thermalThread).detach();
    }
    return std::min(s_thermalLevel.load(), s_thermalFloor.load());
}

// ---- the frame rate's level -----------------------------------------------------------------------------------

struct State {
    bool on = false;
    int level = 0;
    uint64_t lastNs = 0;
    uint64_t winNs = 0;
    unsigned winFrames = 0;
    bool winHitch = false;
    uint64_t winHitchNs = 0;
    unsigned winHitchFrames = 0;
    uint64_t winStartNs = 0;
    uint32_t winShownStart = 0;
    unsigned low = 0, high = 0;
    unsigned upWait = 10;
    uint64_t changeNs = 0, upNs = 0, holdDownUntil = 0;
    float fpsBeforeDown = 0.0f;
};
State s;

void resetCount() {
    s.lastNs = s.winNs = s.winStartNs = s.winHitchNs = 0;
    s.winFrames = s.winHitchFrames = 0;
    s.winHitch = false;
    s.low = s.high = 0;
}

int dynresLevel(bool counting, uint32_t shown, int therm) {
    const Settings& set = s_set;
    const unsigned downWindows = unsigned(std::max(1L, lroundf(set.downS)));
    const unsigned upWindows = unsigned(std::max(1L, lroundf(set.upS)));
    if (set.dynres != s.on) {
        s.on = set.dynres;
        logmsg("[dynres] %s (the frames the headset shows: down under %.1f fps for %u s, two steps under %.1f, up at "
               "%.1f for %u s, down to %.2f of the scale)",
               s.on ? "on" : "off", set.lowFps, downWindows, set.drop2Fps, set.highFps, upWindows, set.minFraction);
        s.level = 0;
        s.upWait = upWindows;
        resetCount();
    }
    if (!s.on) return 0;
    const int floorLevel = floorLevelOf(set.minFraction);
    if (s.level > floorLevel) s.level = floorLevel;
    if (!counting) {
        resetCount();
        return s.level;
    }
    const uint64_t now = monotonicNs();
    const uint64_t dt = s.lastNs ? now - s.lastNs : 0;
    s.lastNs = now;
    if (dt == 0 || now - s.changeNs < kSettleNs) return s.level;
    if (dt > kLongFrameNs) {  // a load or a hitch: the window starts over
        s.winNs = s.winStartNs = s.winHitchNs = 0;
        s.winFrames = s.winHitchFrames = 0;
        s.winHitch = false;
        return s.level;
    }
    if (dt > kHitchNs) {
        s.winHitch = true;
        s.winHitchNs += dt;
        s.winHitchFrames++;
    }
    if (s.winStartNs == 0) {
        s.winStartNs = now;
        s.winShownStart = shown;
    }
    s.winNs += dt;
    s.winFrames++;
    if (s.winNs < kSecondNs) return s.level;
    const float gameFps = float(s.winFrames * 1e9 / double(s.winNs));
    const bool noneShown = shown == s.winShownStart;
    const float shownFps = now > s.winStartNs ? float((shown - s.winShownStart) * 1e9 / double(now - s.winStartNs)) : gameFps;
    const bool hitch = s.winHitch;
    const float steadyFps = hitch && s.winNs > s.winHitchNs + kSecondNs / 4
                                ? float((s.winFrames - s.winHitchFrames) * 1e9 / double(s.winNs - s.winHitchNs))
                                : 0.0f;
    s.winNs = s.winStartNs = s.winHitchNs = 0;
    s.winFrames = s.winHitchFrames = 0;
    s.winHitch = false;
    if (noneShown) {  // the headset not rendering (taken off, its menu): not a slow GPU
        s.low = s.high = 0;
        return s.level;
    }
    const float fps = std::min(gameFps, shownFps * 1.1f + 1.0f);
    const bool showsMost = shownFps >= 0.8f * gameFps;
    const float busy = gpuBusy();
    const float scale = &port_active_frame_rate && port_active_frame_rate >= 60 ? 2.0f : 1.0f;
    const float lowFps = set.lowFps * scale, highFps = set.highFps * scale, drop2Fps = set.drop2Fps * scale;
    if (s.upWait < upWindows) s.upWait = upWindows;

    if (s.fpsBeforeDown > 0.0f) {  // the first window after a step down: did it help?
        if (fps < s.fpsBeforeDown + 1.0f && fps < lowFps && busy < 90.0f) {
            s.holdDownUntil = now + kNoGainHoldNs;
            logmsg("[dynres] %.1f fps after the step down (%.1f before), GPU %.0f%%: not the GPU; no further step down "
                   "for 30 s", fps, s.fpsBeforeDown, busy);
        }
        s.fpsBeforeDown = 0.0f;
    }
    if (fps < lowFps && hitch && steadyFps >= lowFps) {
        s.low = s.high = 0;  // a hitch in an otherwise steady second
    } else if (fps < lowFps) {
        s.high = 0;
        s.low++;
    } else if (fps >= highFps && showsMost) {
        s.low = 0;
        s.high++;
    } else {
        s.low = s.high = 0;
    }
    if (s.level > 0 && s.upWait > upWindows && now - s.changeNs >= kStableNs) s.upWait = upWindows;

    int next = s.level;
    const char* why = nullptr;
    if (s.low >= downWindows && std::max(s.level, therm) < floorLevel && now >= s.holdDownUntil) {
        const bool two = fps < drop2Fps && !hitch;
        next = std::min(floorLevel, std::max(s.level, therm) + (two ? 2 : 1));
        why = two ? "far under" : hitch ? "low, a hitch in the second" : "low";
        if (s.upNs && now - s.upNs < kUnstableNs) s.upWait = std::min(s.upWait * 2, kUpWindowsMax);
        s.fpsBeforeDown = fps;
    } else if (s.high >= s.upWait && s.level > 0) {
        next = s.level - 1;
        why = "steady";
        s.upNs = now;
    }
    if (next != s.level) {
        logmsg("[dynres] %.1f fps (%s; game %.1f, shown %.1f, GPU %.0f%%): scale %.2f -> %.2f%s", fps, why, gameFps,
               shownFps, busy, kFactors[std::max(s.level, therm)], kFactors[std::max(next, therm)],
               next < s.level && s.upWait > upWindows ? "; next step up after a longer wait" : "");
        s.level = next;
        s.changeNs = now;
        s.low = s.high = 0;
        s.lastNs = 0;
    }
    return s.level;
}

}  // namespace

bool dynresSetting(const char* key, const char* value) {
    ensureInit();
    return apply(key, value);
}

float dynresFrame(bool counting, uint32_t shown) {
    ensureInit();
    const int therm = thermalLevel();
    const int level = std::max(dynresLevel(counting, shown, therm), therm);
    static int drawn = 0;
    if (level != drawn) {  // any step (the thermal cap's too): the rate settles before it counts
        s.changeNs = monotonicNs();
        s.lastNs = 0;
        drawn = level;
    }
    return kFactors[level];
}

}  // namespace gx
