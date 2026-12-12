// Immersive VR: the diorama's rig and matrices (see gx_vr.h).  The rig is a
// flat-ground version of GalaxyQuest's vr_rig.cpp: Sunshine's up is always
// the world's +Y, so only Mario's position and the camera's yaw are followed.
#include "gx_vr.h"
#include "gx_internal.h"
#include "sms_gx/gx_pc.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace gx {
namespace {

// 4x4 matrices, GL column-major: m[col * 4 + row].
struct M4 {
    float m[16];
};

M4 identity() {
    M4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

M4 mul(const M4& a, const M4& b) {
    M4 r;
    for (int c = 0; c < 4; c++)
        for (int row = 0; row < 4; row++) {
            float s = 0.0f;
            for (int k = 0; k < 4; k++) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    return r;
}

void xform(const M4& a, const float p[3], float out[3]) {
    for (int row = 0; row < 3; row++) out[row] = a.m[row] * p[0] + a.m[4 + row] * p[1] + a.m[8 + row] * p[2] + a.m[12 + row];
}

// The inverse of a general 4x4 (cofactors); identity if singular.
M4 inverse(const M4& a) {
    const float* m = a.m;
    M4 r;
    float* o = r.m;
    o[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    o[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    o[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    o[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    o[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    o[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    o[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    o[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    o[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    o[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    o[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    o[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    o[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    o[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    o[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    o[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    const float det = m[0] * o[0] + m[1] * o[4] + m[2] * o[8] + m[3] * o[12];
    if (fabsf(det) < 1e-30f) return identity();
    for (int i = 0; i < 16; i++) o[i] /= det;
    return r;
}

float blend(double dt, float halfLife) { return halfLife > 0.0f ? float(1.0 - exp2(-dt / halfLife)) : 1.0f; }

// Rig tunables (GalaxyQuest's RigParams, in game units for Sunshine).
const float kSnapDistance = 3000.0f;   // farther: a cut, the world jumps instead of gliding
const float kFollowDeadZone = 100.0f;  // along the ground before the world follows
const float kJumpDeadZone = 350.0f;    // up and down before the world follows (jumps hold still)
const float kPosHalfLife = 0.12f, kRiseHalfLife = 0.25f, kYawHalfLife = 0.35f;
// 2.5: the first person (VrParams::hose)
const float kFpTime = 0.3f;      // seconds of the move in (and out)
const float kMarioEyes = 120.0f; // Mario's eyes above his feet, game units (he is about 160 tall)
const float kHideMarioAt = 0.6f; // his model left out past this share of the move (the eyes nearly in his head)
const float kCoasterScale = 0.75f;  // 2.5.1: the coaster's first person: the world a quarter smaller (the player bigger)
const float kSnapTurn = 0.5235988f; // 2.5.1: the coaster's turn with the left stick (30 degrees)
const int kSnapPush = 60, kSnapRearm = 30;  // its stick: past this it turns, under this it may again
const int kTurnDeadZone = 15;                // 2.5.1: the smooth turn's stick: from here up to full tilt
const float kTurnSpeed = 1.5707963f;         // its speed at full tilt (90 degrees a second), in proportion
// 2.5: the see-through hole (VrParams::seeThrough), game units: its middle above Mario's feet, its radius there (the
// outer 0.3 of it dithered), how far in front of that middle the cut stops (Mario, FLUDD, the ground at his feet
// stay), and the seconds it stays after Mario was last hidden and takes to open or close
const float kSeeCentre = 80.0f, kSeeRadius = 140.0f, kSeeMargin = 120.0f, kSeeHold = 0.3f, kSeeFade = 0.15f;
const float kSeeFloor = 10.0f;  // nothing lower than this above Mario's feet is cut (the floor, the water)

float ease(float t) { return t * t * (3.0f - 2.0f * t); }
const float kWorldUp[3] = {0.0f, 1.0f, 0.0f};

struct State {
    // from the game (GXPC_SetVrScene), read at the display copy and per draw
    const float* view = nullptr;   // the game camera's view matrix (3x4 rows)
    const float* mario = nullptr;  // Mario's position (world)
    bool sceneOk = false;
    // the rig
    bool rigValid = false;
    float pivot[3] = {0, 0, 0};
    float yaw = 0.0f;  // the world's forward, as the game camera's yaw
    float pitch = 0.0f;  // 2.3.2: and its pitch (looking down, radians) when followed (VrParams::followPitch)
    VrParams params;
    M4 stageFromWorld = identity();
    // the eyes of the frame being drawn
    bool on = false;
    M4 eyeFromWorld[2];  // proj * view * stageFromWorld
    float lastView[12];  // the camera view the per-draw matrices were made for
    bool drawValid = false;
    M4 draw[2];
    // the tabletop: table coordinates from stage space, and per draw from the game view
    M4 tableFromStage = identity();
    M4 eyeClip[2];  // proj * view (stage to eye clip)
    M4 tab;
    unsigned drawId = 0;
    // culling: the head in world space (rows: right, up, back; translation) and its field of view
    bool cullOn = false;
    float head[12];
    float tanX = 1.0f, tanY = 1.0f;
    // the frame just drawn (vrDrawnMotion): its draws' stage-from-world, Mario in stage space
    bool drawnOk = false;
    M4 drawnStage = identity();
    float drawnMario[3] = {0, 0, 0};
    // 2.3: the right hand's ray (stage space), and the frames the first-person view still aims with it (the world's
    // yaw held meanwhile: turning it with the camera would turn the hand's aim with it)
    bool aimValid = false;
    float aimStage[3] = {0, 0, -1};
    int aimHold = 0;
    // the world's axes in stage space as stageFromWorld has them (rows: stage x, y, z; unscaled), and its scale
    float rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float curScale = 1.0f / 500.0f;
    // the eyes (eye-from-stage) and the head between them, in stage space and in the world, at the last vrConfigure
    M4 eyeView[2];
    bool headOk = false;
    float headStage[3] = {0, 0, 0};
    float headWorld[3] = {0, 0, 0};
    // 2.5: the first person (VrParams::hose): the frames the game's first-person view still runs (GXPC_VrAimDir),
    // the move's share (0 to 1), the head's stage place as it began (Mario's eyes land there) and its scale
    int lcamHold = 0;
    // 2.5.1: the frames Pinna Park's coaster is still aimed with the hand (GXPC_VrCoasterAim), its cart's heading
    // (yaw, as the rig's), and the rig's yaw from it while the world turns with the cart
    int coasterHold = 0;
    float cartUp[3] = {0, 1, 0};  // the cart's up (normalised): Mario's eyes are along it
    float cartFwd[3] = {0, 0, 1};  // its forward (normalised): with the up, the whole cart's turn the world takes
    // (coasterOn: kept from the first person's start on the coaster to its end, whatever the hand's frames)
    float cartYaw = 0.0f, coasterOff = 0.0f;
    bool coasterOn = false;
    bool snapArmed = true;  // the left stick's turn may go again (let back since the last)
    int turnStick = 0;      // the smooth turn's stick now (0: none)
    float fpT = 0.0f;
    float fpHead[3] = {0, 0, 0};
    float fpScale = 0.01f;
    // 2.5: the see-through hole: seconds it stays (Mario hidden, GXPC_VrSetMarioOccluded), its size now (0 to 1),
    // the eyes' cones from the game view and what they were made for (Mario's place and the size)
    float occTime = 0.0f, seeAmt = 0.0f;
    bool coneOn = false;
    M4 cone[2];
    float coneKey[4] = {0, 0, 0, 0};
};
State s;

// worldFromView: the inverse of the (rigid) game camera view
M4 worldFromView(const float* v) {
    M4 r = identity();
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r.m[j * 4 + i] = v[j * 4 + i];  // rows of R become columns: R^T
    for (int i = 0; i < 3; i++) r.m[12 + i] = -(v[0 * 4 + i] * v[3] + v[1 * 4 + i] * v[7] + v[2 * 4 + i] * v[11]);
    return r;
}

// World axes of the rig: right, up, back for stage X, Y, Z (pitch: looking down by it, about the right axis).
void axes(float yaw, float pitch, float r[3], float u[3], float b[3]) {
    const float sy = sinf(yaw), cy = cosf(yaw), sp = sinf(pitch), cp = cosf(pitch);
    r[0] = cy, r[1] = 0, r[2] = sy;                // forward x up, flat
    b[0] = -sy * cp, b[1] = sp, b[2] = cy * cp;    // -forward: forward (sy cp, -sp, -cy cp)
    u[0] = sy * sp, u[1] = cp, u[2] = -cy * sp;    // right x forward
}

// A rotation's quaternion (w, x, y, z) from its matrix (m[row * 3 + col]) and back, the same convention both ways.
void quatOf(const float* m, float q[4]) {
    const float t = m[0] + m[4] + m[8];
    if (t > 0.0f) {
        const float r = sqrtf(1.0f + t) * 2.0f;
        q[0] = 0.25f * r, q[1] = (m[7] - m[5]) / r, q[2] = (m[2] - m[6]) / r, q[3] = (m[3] - m[1]) / r;
    } else if (m[0] > m[4] && m[0] > m[8]) {
        const float r = sqrtf(1.0f + m[0] - m[4] - m[8]) * 2.0f;
        q[0] = (m[7] - m[5]) / r, q[1] = 0.25f * r, q[2] = (m[1] + m[3]) / r, q[3] = (m[2] + m[6]) / r;
    } else if (m[4] > m[8]) {
        const float r = sqrtf(1.0f + m[4] - m[0] - m[8]) * 2.0f;
        q[0] = (m[2] - m[6]) / r, q[1] = (m[1] + m[3]) / r, q[2] = 0.25f * r, q[3] = (m[5] + m[7]) / r;
    } else {
        const float r = sqrtf(1.0f + m[8] - m[0] - m[4]) * 2.0f;
        q[0] = (m[3] - m[1]) / r, q[1] = (m[2] + m[6]) / r, q[2] = (m[5] + m[7]) / r, q[3] = 0.25f * r;
    }
}

void matOf(const float q[4], float* m) {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1 - 2 * (y * y + z * z), m[1] = 2 * (x * y - z * w), m[2] = 2 * (x * z + y * w);
    m[3] = 2 * (x * y + z * w), m[4] = 1 - 2 * (x * x + z * z), m[5] = 2 * (y * z - x * w);
    m[6] = 2 * (x * z - y * w), m[7] = 2 * (y * z + x * w), m[8] = 1 - 2 * (x * x + y * y);
}

// out = the turn a part of the way t from a to b (the shorter way; 3x3, rows)
void slerpRot(const float* a, const float* b, float t, float* out) {
    float qa[4], qb[4], q[4];
    quatOf(a, qa);
    quatOf(b, qb);
    float d = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if (d < 0.0f) {
        d = -d;
        for (float& c : qb) c = -c;
    }
    float wa = 1.0f - t, wb = t;
    if (d < 0.9995f) {
        const float th = acosf(d), sn = sinf(th);
        wa = sinf((1.0f - t) * th) / sn;
        wb = sinf(t * th) / sn;
    }
    float n = 0.0f;
    for (int i = 0; i < 4; i++) q[i] = qa[i] * wa + qb[i] * wb, n += q[i] * q[i];
    n = sqrtf(n);
    for (float& c : q) c /= n;
    matOf(q, out);
}

// 2.5.1: the rig's turn fixed to the coaster's seat (the cart's whole frame: its loops, climbs and tilts): the stage's
// forward is the cart's turned by coasterOff about its up (the left stick's turns), its up the cart's; the window's
// tilt undone as in the first person (rows: the world's axes for stage X, Y, Z)
void cartRot(float* R) {
    const float* f = s.cartFwd;
    float u[3] = {s.cartUp[0], s.cartUp[1], s.cartUp[2]};
    const float fu = f[0] * u[0] + f[1] * u[1] + f[2] * u[2];
    float n = 0.0f;
    for (int i = 0; i < 3; i++) u[i] -= f[i] * fu, n += u[i] * u[i];
    n = sqrtf(n);
    if (n < 1e-4f) {  // up along forward (not a cart's): the world's
        u[0] = 0, u[1] = 1, u[2] = 0;
    } else {
        for (float& c : u) c /= n;
    }
    const float rt[3] = {f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]};
    float lr[3], lu[3], lb[3];  // in the cart's axes (right, up, back: forward is -back)
    axes(s.coasterOff, 0.0f, lr, lu, lb);
    float r[3], up[3], b[3];
    for (int i = 0; i < 3; i++) {
        r[i] = lr[0] * rt[i] + lr[1] * u[i] - lr[2] * f[i];
        up[i] = lu[0] * rt[i] + lu[1] * u[i] - lu[2] * f[i];
        b[i] = lb[0] * rt[i] + lb[1] * u[i] - lb[2] * f[i];
    }
    const float a = s.params.level, ca = cosf(a), sa = sinf(a);
    for (int c = 0; c < 3; c++) {
        R[c] = r[c];
        R[3 + c] = ca * up[c] - sa * b[c];
        R[6 + c] = sa * up[c] + ca * b[c];
    }
}

void makeStageFromWorld() {
    float r[3], u[3], b[3];
    axes(s.yaw, s.pitch, r, u, b);
    const float k0 = s.params.scale;
    const float anchor[3] = {0.0f, -s.params.height, -s.params.distance};
    // the world point `from` lands at the stage point `to`: the diorama's pivot (Mario) at its anchor
    float R[9] = {r[0], r[1], r[2], u[0], u[1], u[2], b[0], b[1], b[2]};
    float k = k0, from[3] = {s.pivot[0], s.pivot[1], s.pivot[2]}, to[3] = {anchor[0], anchor[1], anchor[2]};
    const float e = s.fpT > 0.0f ? ease(s.fpT) : 0.0f;
    if (e > 0.0f) {
        // 2.5: the first person, or the move to it: the world point the diorama has at the head's starting place
        // goes to Mario's eyes on a straight line, kept at that place, as the scale goes to the first person's (one
        // movement: the eyes fly in as the world grows about them). The yaw stays; the pitch goes flat, and the
        // window's tilt is undone (the world's up is the room's)
        const float h[3] = {s.fpHead[0] - anchor[0], s.fpHead[1] - anchor[1], s.fpHead[2] - anchor[2]};
        // (2.5.1: on the coaster along the cart's up)
        const float* up = s.coasterOn ? s.cartUp : kWorldUp;
        const float* feet = s.mario ? s.mario : s.pivot;
        const float eyes[3] = {feet[0] + up[0] * kMarioEyes, feet[1] + up[1] * kMarioEyes, feet[2] + up[2] * kMarioEyes};
        for (int i = 0; i < 3; i++) {
            const float hw = s.pivot[i] + (r[i] * h[0] + u[i] * h[1] + b[i] * h[2]) / k0;
            from[i] = hw + (eyes[i] - hw) * e;
            to[i] = s.fpHead[i];
        }
        k = k0 * powf(s.fpScale * (s.coasterOn ? kCoasterScale : 1.0f) / k0, e);
        axes(s.yaw, s.pitch * (1.0f - e), r, u, b);
        const float a = s.params.level * e, ca = cosf(a), sa = sinf(a);
        for (int c = 0; c < 3; c++) {
            R[c] = r[c];
            R[3 + c] = ca * u[c] - sa * b[c];
            R[6 + c] = sa * u[c] + ca * b[c];
        }
        // 2.5.1: on the coaster the turn goes over to the seat's as the eyes fly in (and back as they fly out)
        if (s.coasterOn) {
            float C[9];
            cartRot(C);
            slerpRot(R, C, e, R);
        }
    }
    M4 m = identity();
    for (int c = 0; c < 3; c++)
        for (int row = 0; row < 3; row++) m.m[c * 4 + row] = R[row * 3 + c] * k;
    for (int row = 0; row < 3; row++)
        m.m[12 + row] = to[row] - (m.m[row] * from[0] + m.m[4 + row] * from[1] + m.m[8 + row] * from[2]);
    s.stageFromWorld = m;
    memcpy(s.rot, R, sizeof s.rot);
    s.curScale = k;
}

// The game camera's yaw, from its view matrix (the back axis is row 2).
float cameraYaw(const float* v) {
    float fx = -v[8], fz = -v[10];
    if (fx * fx + fz * fz < 1e-6f) {  // looking straight down: the picture's top
        fx = v[4];
        fz = v[6];
    }
    return atan2f(fx, -fz);
}

// 2.3.2: the game camera's pitch (looking down, radians), from its back axis (row 2), kept off the vertical
float cameraPitch(const float* v) {
    const float b = std::max(-1.0f, std::min(1.0f, v[9]));
    return std::max(-1.2f, std::min(1.2f, asinf(b)));
}

}  // namespace

bool vrImmersive() { return s.on; }
bool vrTable() { return s.on && s.params.table; }
bool vrWindow() { return s.on && s.params.window && !s.params.table; }
int vrMaskShape() { return s.params.table ? (s.params.sphere ? 1 : 0) : 2; }

bool vrDrawnMotion(float stageFromWorld[16], float marioStage[3]) {
    if (!s.drawnOk) return false;
    memcpy(stageFromWorld, s.drawnStage.m, sizeof s.drawnStage.m);
    memcpy(marioStage, s.drawnMario, sizeof s.drawnMario);
    return true;
}

bool vrAiming() { return s.aimHold > 0; }

bool vrCoasterSight() { return s.on && s.params.hose && s.coasterHold > 0 && s.fpT >= 1.0f; }

bool vrCoasterStick(int stickX) {
    s.turnStick = 0;
    if (!(s.on && s.params.hose && s.coasterHold > 0 && s.coasterOn)) {
        s.snapArmed = true;
        return false;
    }
    if (!s.params.coasterSnap) {
        s.turnStick = stickX;
        s.snapArmed = true;
        return true;
    }
    const int a = stickX < 0 ? -stickX : stickX;
    if (a < kSnapRearm) s.snapArmed = true;
    else if (a > kSnapPush && s.snapArmed) {
        // right: the world's forward goes 30 degrees to the right (the rig's yaw grows toward its right axis)
        s.coasterOff += stickX > 0 ? kSnapTurn : -kSnapTurn;
        if (s.coasterOff > 3.14159265f) s.coasterOff -= 6.28318531f;
        if (s.coasterOff < -3.14159265f) s.coasterOff += 6.28318531f;
        s.snapArmed = false;
    }
    return true;
}

float vrFirstPerson() { return s.fpT; }

const float* vrConeMatrix(int eye) {
    static const float kZero[16] = {};
    return s.coneOn && s.drawValid ? s.cone[eye].m : kZero;
}

void vrSetAim(bool valid, const float stageDir[3]) {
    s.aimValid = valid;
    if (valid) memcpy(s.aimStage, stageDir, sizeof s.aimStage);
}

void vrFrame(double dt) {
    if (s.aimHold > 0) s.aimHold--;
    if (s.lcamHold > 0) s.lcamHold--;
    if (s.coasterHold > 0) s.coasterHold--;
    // 2.5: the see-through hole opens while Mario is hidden (a little after), and closes
    {
        const float step = float(std::min(dt, 0.1)) / kSeeFade;
        s.occTime -= float(dt);
        const float want = s.params.seeThrough && s.occTime > 0.0f && s.fpT <= 0.0f ? 1.0f : 0.0f;
        s.seeAmt += std::max(-step, std::min(step, want - s.seeAmt));
    }
    // the frame being finished was drawn with the stage-from-world of now (vrConfigure's, before the rig moves on)
    s.drawnOk = s.on && s.sceneOk && s.view && s.mario && s.rigValid;
    if (s.drawnOk) {
        s.drawnStage = s.stageFromWorld;
        xform(s.stageFromWorld, s.mario, s.drawnMario);
    }
    if (!s.sceneOk || !s.view || !s.mario) {
        s.rigValid = false;
        s.fpT = 0.0f;
        return;
    }
    const float m[3] = {s.mario[0], s.mario[1], s.mario[2]};
    const float camYaw = cameraYaw(s.view);
    const float camPitch = s.params.followPitch ? cameraPitch(s.view) : 0.0f;
    float d[3] = {m[0] - s.pivot[0], m[1] - s.pivot[1], m[2] - s.pivot[2]};
    const bool cut = !s.rigValid || d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > kSnapDistance * kSnapDistance;
    if (cut) {
        memcpy(s.pivot, m, sizeof m);
        s.yaw = camYaw;
        s.pitch = camPitch;
        s.rigValid = true;
    } else {
        if (dt > 0.25) dt = 0.25;
        // along the ground, once Mario is past the dead zone
        float n = sqrtf(d[0] * d[0] + d[2] * d[2]);
        if (n > kFollowDeadZone) {
            float k = blend(dt, kPosHalfLife) * (1.0f - kFollowDeadZone / n);
            s.pivot[0] += d[0] * k;
            s.pivot[2] += d[2] * k;
        }
        // up and down: jumps leave the world still
        float h = fabsf(d[1]);
        if (h > kJumpDeadZone) s.pivot[1] += d[1] * (1.0f - kJumpDeadZone / h) * blend(dt, kPosHalfLife);
        else s.pivot[1] += d[1] * blend(dt, kRiseHalfLife) * (h / kJumpDeadZone);
        // the yaw follows the game camera's (the controls stay as they are); not while the hand aims (2.3), nor in the
        // first person or the moves in and out of it (2.5: the horizon stays still)
        const bool hold = s.aimHold > 0 || s.fpT > 0.0f;
        float dy = hold ? 0.0f : camYaw - s.yaw;
        while (dy > 3.14159265f) dy -= 6.28318531f;
        while (dy < -3.14159265f) dy += 6.28318531f;
        s.yaw += dy * blend(dt, kYawHalfLife);
        // 2.3.2: the pitch as the yaw (back to flat when not followed); held too while the hand aims
        if (!hold) s.pitch += (camPitch - s.pitch) * blend(dt, kYawHalfLife);
    }
    // 2.5.1: on the coaster in the first person the world turns with the cart (its own frame, never Mario's turn in
    // it: the cart stays still about the player), at once: its whole turn, loops too (cartRot, makeStageFromWorld),
    // from the heading it had, plus the left stick's turns about its up (coasterOff, vrCoasterStick). The yaw here
    // is the heading's (kept while the cart is steep or upside down), for the moves in and out. Kept to the first
    // person's end (a frame without the hand's call does not let the world go)
    if (s.fpT > 0.0f && (s.coasterOn || s.coasterHold > 0)) {
        if (!s.coasterOn) s.coasterOff = s.yaw - s.cartYaw;
        s.coasterOn = true;
        const int a = s.turnStick < 0 ? -s.turnStick : s.turnStick;
        if (a > kTurnDeadZone) {
            const float t = float(std::min(a, 100) - kTurnDeadZone) / float(100 - kTurnDeadZone);
            s.coasterOff += (s.turnStick > 0 ? t : -t) * kTurnSpeed * float(std::min(dt, 0.1));
            if (s.coasterOff > 3.14159265f) s.coasterOff -= 6.28318531f;
            if (s.coasterOff < -3.14159265f) s.coasterOff += 6.28318531f;
        }
        s.yaw = s.cartYaw + s.coasterOff;
    } else {
        s.coasterOn = false;
    }
    // 2.5: the first person while the game's first-person view runs (the hose), in over kFpTime and out the same way.
    // Its scale puts Mario's eyes at the player's height above the floor (a game unit is about a centimetre; 1.55 m
    // when the floor is not known), so the world's ground is about the room's floor
    if (!s.on) {
        s.fpT = 0.0f;
    } else {
        const bool want = s.params.hose && s.lcamHold > 0 && s.headOk;
        if (want && s.fpT <= 0.0f) {
            memcpy(s.fpHead, s.headStage, sizeof s.fpHead);
            const float eyes = s.params.eyeHeight > 0.0f ? std::max(0.9f, std::min(2.1f, s.params.eyeHeight)) : 1.55f;
            s.fpScale = eyes / kMarioEyes;
        }
        const float step = float(std::min(dt, 0.1)) / kFpTime;
        s.fpT = std::max(0.0f, std::min(1.0f, s.fpT + (want ? step : -step)));
    }
    makeStageFromWorld();
}

bool vrConfigure(bool wanted, const float eyeProj[2][16], const float eyeView[2][16], const VrParams& params) {
    s.params = params;
    const bool on = wanted && s.sceneOk && s.view && s.mario && s.rigValid;
    s.on = on;
    s.drawValid = false;
    s.cullOn = on;
    if (!on) return false;
    makeStageFromWorld();
    for (int e = 0; e < 2; e++) {
        M4 p, v;
        memcpy(p.m, eyeProj[e], sizeof p.m);
        memcpy(v.m, eyeView[e], sizeof v.m);
        s.eyeView[e] = v;
        s.eyeClip[e] = mul(p, v);
        s.eyeFromWorld[e] = mul(s.eyeClip[e], s.stageFromWorld);
    }
    // the table: its middle at the anchor (under Mario), x and z to +-1 at its edges, y -1 at the cut below;
    // the bubble: its centre `drop` under the anchor, 1 at its edge
    if (s.params.table && s.params.sphere) {
        M4 t = identity();
        const float ir = 1.0f / s.params.halfX;
        t.m[0] = t.m[5] = t.m[10] = ir;
        t.m[13] = (s.params.height + s.params.drop) * ir;
        t.m[14] = s.params.distance * ir;
        s.tableFromStage = t;
    } else if (s.params.window) {
        M4 t = identity();
        t.m[0] = 1.0f / s.params.winHalfW;
        t.m[5] = 1.0f / s.params.winHalfH;
        t.m[10] = 1.0f / std::max(s.params.popout, 1e-3f);
        s.tableFromStage = t;
    } else if (s.params.table) {
        M4 t = identity();
        const float ix = 1.0f / s.params.halfX, iz = 1.0f / s.params.halfZ, ib = 1.0f / s.params.below;
        t.m[0] = ix;
        t.m[5] = ib;
        t.m[10] = iz;
        t.m[12] = 0.0f;
        t.m[13] = s.params.height * ib;
        t.m[14] = s.params.distance * iz;
        s.tableFromStage = t;
    }
    // The head (between the eyes) in world space, for the game's culling (and the see-through's test):
    // worldFromStage = (stageFromWorld)^-1, a scaled rotation plus offset.
    const float* R = s.rot;
    float hp[3];  // the head's stage position: between the eyes (view = eye-from-stage)
    for (int i = 0; i < 3; i++) {
        float sum = 0.0f;
        for (int e = 0; e < 2; e++) {
            const float* v = eyeView[e];
            // eye position = -R^T t
            sum += -(v[i * 4 + 0] * v[12] + v[i * 4 + 1] * v[13] + v[i * 4 + 2] * v[14]);
        }
        hp[i] = sum * 0.5f;
    }
    float hw[3];
    xform(inverse(s.stageFromWorld), hp, hw);
    memcpy(s.headStage, hp, sizeof hp);
    memcpy(s.headWorld, hw, sizeof hw);
    s.headOk = true;
    // the head's axes in stage space are the rows of eyeView[0]'s rotation
    const float* v0 = eyeView[0];
    for (int a = 0; a < 3; a++) {  // a: right, up, back
        float st[3] = {v0[0 * 4 + a], v0[1 * 4 + a], v0[2 * 4 + a]};
        for (int i = 0; i < 3; i++) s.head[a * 4 + i] = R[i] * st[0] + R[3 + i] * st[1] + R[6 + i] * st[2];
        s.head[a * 4 + 3] = -(s.head[a * 4 + 0] * hw[0] + s.head[a * 4 + 1] * hw[1] + s.head[a * 4 + 2] * hw[2]);
    }
    // the widest tangents of the two eyes, plus a margin for the head turning
    float tx = 0.0f, ty = 0.0f;
    for (int e = 0; e < 2; e++) {
        const float* p = eyeProj[e];
        // x_ndc = (p0 * x + p8 * z) / -z: the edges are at tan = (+-1 + p8) / p0
        tx = fmaxf(tx, fmaxf(fabsf((1.0f + p[8]) / p[0]), fabsf((-1.0f + p[8]) / p[0])));
        ty = fmaxf(ty, fmaxf(fabsf((1.0f + p[9]) / p[5]), fabsf((-1.0f + p[9]) / p[5])));
    }
    s.tanX = tx * 1.35f;
    s.tanY = ty * 1.35f;
    return true;
}

// 2.5: the see-through cones: for each eye, from its place toward Mario's middle, kSeeRadius wide there (times the
// hole's size), cut kSeeMargin in front of it: cone space x, y (within +-z inside) and z (0 at the eye, 1 at the cut)
// from the game view (w). None in the first person, or with the eye too near Mario.
bool coneMoved() {
    float key[4] = {0, 0, 0, 0};
    if (s.mario && s.seeAmt > 0.02f && s.fpT <= 0.0f) {
        key[0] = s.mario[0];
        key[1] = s.mario[1];
        key[2] = s.mario[2];
        key[3] = s.seeAmt;
    }
    if (!memcmp(key, s.coneKey, sizeof key)) return false;
    memcpy(s.coneKey, key, sizeof key);
    return true;
}

void makeCones(const M4& w) {
    s.coneOn = false;
    if (s.coneKey[3] <= 0.0f) return;
    const float c[3] = {s.coneKey[0], s.coneKey[1] + kSeeCentre, s.coneKey[2]};
    const float k = s.curScale;
    for (int e = 0; e < 2; e++) {
        const M4 E = mul(s.eyeView[e], s.stageFromWorld);
        float p[3];
        xform(E, c, p);
        const float dist = sqrtf(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        const float cut = dist - kSeeMargin * k, radius = kSeeRadius * k * s.coneKey[3];
        if (cut < 0.02f || radius <= 0.0f) return;
        const float a[3] = {p[0] / dist, p[1] / dist, p[2] / dist};
        // two axes across the cone: from the eye's up (or right, looking straight up or down)
        float ref[3] = {0.0f, 1.0f, 0.0f};
        if (fabsf(a[1]) > 0.9f) ref[0] = 1.0f, ref[1] = 0.0f;
        float x[3] = {ref[1] * a[2] - ref[2] * a[1], ref[2] * a[0] - ref[0] * a[2], ref[0] * a[1] - ref[1] * a[0]};
        const float n = sqrtf(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        for (int i = 0; i < 3; i++) x[i] /= n;
        const float y[3] = {a[1] * x[2] - a[2] * x[1], a[2] * x[0] - a[0] * x[2], a[0] * x[1] - a[1] * x[0]};
        const float sxy = dist / (radius * cut), sz = 1.0f / cut;  // across: 1 at tan = radius / dist, at the cut
        M4 B = identity();
        for (int i = 0; i < 3; i++) {
            B.m[i * 4 + 0] = x[i] * sxy;
            B.m[i * 4 + 1] = y[i] * sxy;
            B.m[i * 4 + 2] = a[i] * sz;
        }
        s.cone[e] = mul(mul(B, E), w);
        // w: the world's height above Mario's feet (+ kSeeFloor), from the game view
        for (int col = 0; col < 4; col++) s.cone[e].m[col * 4 + 3] = w.m[col * 4 + 1];
        s.cone[e].m[15] -= s.coneKey[1] + kSeeFloor;
    }
    s.coneOn = true;
}

const float* vrDrawMatrix(int eye, unsigned* id) {
    if (!s.view) {  // the scene went away mid-frame (a cut, a stage ending): the last view stays
        if (!s.drawValid) {
            static const float kZero[16] = {};
            *id = 0;
            return kZero;
        }
    } else if (coneMoved() | !s.drawValid || memcmp(s.lastView, s.view, sizeof s.lastView) != 0) {
        memcpy(s.lastView, s.view, sizeof s.lastView);
        const M4 w = worldFromView(s.lastView);
        makeCones(w);
        s.draw[0] = mul(s.eyeFromWorld[0], w);
        s.draw[1] = mul(s.eyeFromWorld[1], w);
        if (s.params.table || s.params.window) {
            s.tab = mul(mul(s.tableFromStage, s.stageFromWorld), w);
            // w (the shader's v_tab.w): 1 the table, 2 the bubble, 3 the window
            s.tab.m[3] = s.tab.m[7] = s.tab.m[11] = 0.0f;
            s.tab.m[15] = s.params.table ? (s.params.sphere ? 2.0f : 1.0f) : 3.0f;
        }
        s.drawValid = true;
        s.drawId += 2;
    }
    *id = s.drawId + unsigned(eye);
    return s.draw[eye].m;
}

bool vrMirrorMatrices(int eye, const float view[12], float pass[16], float tex[16]) {
    if (!s.on) return false;
    unsigned id;
    vrDrawMatrix(eye, &id);
    if (!s.drawValid) return false;
    // the mirror camera's view is D * gameView * reflection (D: y turned over, the game's upright look-at), so
    // the reflected world point of a point in the mirror's view space v is worldFromView(gameView) * D * v, and
    // draw (eye clip from the game view) * D takes it to the eye. Turned over once more in clip space (y), the
    // winding is the game's own for its mirror drawing.
    M4 d = identity();
    d.m[5] = -1.0f;
    const M4 p = mul(mul(d, s.draw[eye]), d);
    M4 u = identity();
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++) u.m[c * 4 + r] = view[r * 4 + c];
    const M4 t = mul(p, mul(u, worldFromView(s.lastView)));
    memcpy(pass, p.m, sizeof p.m);
    memcpy(tex, t.m, sizeof t.m);
    return true;
}

const float* vrTableMatrix() {
    static const float kZero[16] = {};
    if (!(s.params.table || s.params.window) || !s.drawValid) return kZero;
    return s.tab.m;
}

void vrTableMask(int eye, float tableFromNdc[16], float fade[2], bool* sphere) {
    const M4 m = mul(s.tableFromStage, inverse(s.eyeClip[eye]));
    memcpy(tableFromNdc, m.m, sizeof m.m);
    fade[0] = s.params.fade / s.params.halfX;
    fade[1] = s.params.fade / s.params.halfZ;
    *sphere = s.params.sphere;
}

}  // namespace gx

using namespace gx;

extern "C" void GXPC_SetVrScene(const float* viewMtx, const float* marioPos, int ok) {
    s.view = viewMtx;
    s.mario = marioPos;
    s.sceneOk = ok != 0 && viewMtx && marioPos;
    if (!s.sceneOk) {  // the game's camera or Mario went away: no more culling from the headset
        s.view = nullptr;
        s.mario = nullptr;
        s.cullOn = false;
    }
}

// 2.3: the right hand's ray in the world, for the first-person view (the decomp's ctrlLButtonCamera_, every frame
// it runs): only with the diorama on (window, immersive, tabletop: the world fixed in the room)
// 2.5: 2 with the hose (VrParams::hose: the nozzle takes the hand's angle at once, decomp-patches/zzzzzz-vr-15), 1 as
// 2.4; and the first person follows the game's first-person view (its frames, even when the hand is not tracked)
extern "C" int GXPC_VrAimDir(float out[3]) {
    if (!s.on || !s.rigValid) return 0;
    s.lcamHold = 3;
    if (!s.aimValid) return 0;
    const float* R = s.rot;  // stage from world: the world's ray is R^T d
    const float* d = s.aimStage;
    for (int i = 0; i < 3; i++) out[i] = R[i] * d[0] + R[3 + i] * d[1] + R[6 + i] * d[2];
    s.aimHold = 3;
    return s.params.hose ? 2 : 1;
}

// 2.5.1: the hose on Pinna Park's coaster (decomp-patches/zzzzzz-vr-16): as GXPC_VrAimDir, with the cart's forward
// (its heading turns the world in the first person) and up (Mario's eyes are along it); only with the hose (0
// otherwise: the coaster as 2.5)
extern "C" int GXPC_VrCoasterAim(const float cartForward[3], const float cartUp[3], float out[3]) {
    if (!s.on || !s.rigValid || !s.params.hose) return 0;
    s.lcamHold = 3;
    s.coasterHold = 3;
    const float n = sqrtf(cartUp[0] * cartUp[0] + cartUp[1] * cartUp[1] + cartUp[2] * cartUp[2]);
    if (n > 1e-6f)
        for (int i = 0; i < 3; i++) s.cartUp[i] = cartUp[i] / n;
    const float nf2 = cartForward[0] * cartForward[0] + cartForward[1] * cartForward[1] + cartForward[2] * cartForward[2];
    if (nf2 > 1e-12f) {
        const float nf = sqrtf(nf2);
        for (int i = 0; i < 3; i++) s.cartFwd[i] = cartForward[i] / nf;
        // the heading: only while the cart is not steep nor upside down (it flips in a loop)
        if (cartForward[0] * cartForward[0] + cartForward[2] * cartForward[2] > 0.09f * nf2 && s.cartUp[1] > 0.0f)
            s.cartYaw = atan2f(cartForward[0], -cartForward[2]);
    }
    if (!s.aimValid) return 0;
    const float* R = s.rot;
    const float* d = s.aimStage;
    for (int i = 0; i < 3; i++) out[i] = R[i] * d[0] + R[3 + i] * d[1] + R[6 + i] * d[2];
    s.aimHold = 3;
    return 1;
}

// 2.5.1: the hand turns Mario on the coaster this frame (TMario::thinkTorocco leaves the stick's turn)
extern "C" int GXPC_VrCoasterHand(void) {
    return s.on && s.params.hose && s.coasterHold > 0 && s.aimHold > 0 ? 1 : 0;
}

// 2.5: Mario's model left out (decomp-patches/zzzzzz-vr-15, TMario::perform): the eyes are in his head
extern "C" int GXPC_VrHideMario(void) { return s.on && s.params.hose && ease(s.fpT) > kHideMarioAt ? 1 : 0; }

// 2.5: the see-through hole: where the game's test of what stands between the eyes and Mario starts (`mario`: his
// middle; platform/vr/vr_game.cpp), in the world; 0: no test (the hole is off, the eyes are in the first person, or
// in the window Mario is out in front of it). The head; in the window, where the line from it goes in through the
// window's plane (what is between the head and the window is not drawn)
extern "C" int GXPC_VrHeadWorld(const float mario[3], float out[3]) {
    if (!s.on || !s.params.seeThrough || s.fpT > 0.0f || !s.headOk || !s.rigValid) return 0;
    memcpy(out, s.headWorld, sizeof s.headWorld);
    if (s.params.window) {
        float m[3];
        xform(s.stageFromWorld, mario, m);
        const float* h = s.headStage;
        if (m[2] >= 0.0f || h[2] <= 0.0f) return 0;
        const float t = h[2] / (h[2] - m[2]);
        const float in[3] = {h[0] + (m[0] - h[0]) * t, h[1] + (m[1] - h[1]) * t, 0.0f};
        xform(inverse(s.stageFromWorld), in, out);
    }
    return 1;
}

// 2.5: the game is in its first-person view (platform/vr/vr_game.cpp, every frame of a stage being played, paused
// too: the pause menu does not run the camera, and would take the eyes out of Mario's head)
extern "C" void GXPC_VrLButtonCamera(int on) {
    if (on && s.on && s.rigValid) s.lcamHold = 3;
}

extern "C" void GXPC_VrSetMarioOccluded(int hidden) {
    if (hidden) s.occTime = kSeeHold;
}

extern "C" int GXPC_VrCullSphere(const float* p, float radius, float farClip) {
    if (!s.cullOn) return -1;
    const float* h = s.head;
    const float x = h[0] * p[0] + h[1] * p[1] + h[2] * p[2] + h[3];
    const float y = h[4] * p[0] + h[5] * p[1] + h[6] * p[2] + h[7];
    const float z = -(h[8] * p[0] + h[9] * p[1] + h[10] * p[2] + h[11]);  // ahead of the head
    if (z < -radius || z > farClip + radius) return 0;
    if (fabsf(x) - s.tanX * z > radius * sqrtf(1.0f + s.tanX * s.tanX)) return 0;
    if (fabsf(y) - s.tanY * z > radius * sqrtf(1.0f + s.tanY * s.tanY)) return 0;
    if (s.params.table) {  // off the table (or out of the bubble): cut away anyway
        const M4& t = s.tableFromStage;
        const M4& w = s.stageFromWorld;
        float st[3], tb[3];
        xform(w, p, st);
        xform(t, st, tb);
        const float r = radius * s.params.scale;
        if (s.params.sphere) {
            if (sqrtf(tb[0] * tb[0] + tb[1] * tb[1] + tb[2] * tb[2]) - r / s.params.halfX > 1.0f) return 0;
        } else if (fabsf(tb[0]) - r / s.params.halfX > 1.0f || fabsf(tb[2]) - r / s.params.halfZ > 1.0f ||
                   tb[1] + r / s.params.below < -1.0f) {
            return 0;
        }
    }
    return 1;
}

// 1 while immersive VR culls the world from the headset (GXPC_VrCullSphere answers), else 0.
extern "C" int GXPC_VrCullActive() { return s.cullOn ? 1 : 0; }
