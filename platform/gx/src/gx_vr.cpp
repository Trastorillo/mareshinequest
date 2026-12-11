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

void makeStageFromWorld() {
    float r[3], u[3], b[3];
    axes(s.yaw, s.pitch, r, u, b);
    const float k = s.params.scale;
    M4 m = identity();
    for (int c = 0; c < 3; c++) {
        m.m[c * 4 + 0] = r[c] * k;
        m.m[c * 4 + 1] = u[c] * k;
        m.m[c * 4 + 2] = b[c] * k;
    }
    // the pivot (Mario) lands at the anchor
    const float anchor[3] = {0.0f, -s.params.height, -s.params.distance};
    for (int row = 0; row < 3; row++)
        m.m[12 + row] = anchor[row] - (m.m[row] * s.pivot[0] + m.m[4 + row] * s.pivot[1] + m.m[8 + row] * s.pivot[2]);
    s.stageFromWorld = m;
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

void vrSetAim(bool valid, const float stageDir[3]) {
    s.aimValid = valid;
    if (valid) memcpy(s.aimStage, stageDir, sizeof s.aimStage);
}

void vrFrame(double dt) {
    if (s.aimHold > 0) s.aimHold--;
    // the frame being finished was drawn with the stage-from-world of now (vrConfigure's, before the rig moves on)
    s.drawnOk = s.on && s.sceneOk && s.view && s.mario && s.rigValid;
    if (s.drawnOk) {
        s.drawnStage = s.stageFromWorld;
        xform(s.stageFromWorld, s.mario, s.drawnMario);
    }
    if (!s.sceneOk || !s.view || !s.mario) {
        s.rigValid = false;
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
        // the yaw follows the game camera's (the controls stay as they are); not while the hand aims (2.3)
        float dy = s.aimHold > 0 ? 0.0f : camYaw - s.yaw;
        while (dy > 3.14159265f) dy -= 6.28318531f;
        while (dy < -3.14159265f) dy += 6.28318531f;
        s.yaw += dy * blend(dt, kYawHalfLife);
        // 2.3.2: the pitch as the yaw (back to flat when not followed); held too while the hand aims
        if (s.aimHold <= 0) s.pitch += (camPitch - s.pitch) * blend(dt, kYawHalfLife);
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
    // The head (between the eyes) in world space, for the game's culling:
    // worldFromStage = (stageFromWorld)^-1 for a scaled rotation plus offset.
    float r[3], u[3], b[3];
    axes(s.yaw, s.pitch, r, u, b);
    const float inv = 1.0f / s.params.scale;
    const float anchor[3] = {0.0f, -s.params.height, -s.params.distance};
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
    float rel[3] = {hp[0] - anchor[0], hp[1] - anchor[1], hp[2] - anchor[2]};
    float hw[3];
    for (int i = 0; i < 3; i++) hw[i] = s.pivot[i] + (r[i] * rel[0] + u[i] * rel[1] + b[i] * rel[2]) * inv;
    // the head's axes in stage space are the rows of eyeView[0]'s rotation
    const float* v0 = eyeView[0];
    for (int a = 0; a < 3; a++) {  // a: right, up, back
        float st[3] = {v0[0 * 4 + a], v0[1 * 4 + a], v0[2 * 4 + a]};
        for (int i = 0; i < 3; i++) s.head[a * 4 + i] = r[i] * st[0] + u[i] * st[1] + b[i] * st[2];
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

const float* vrDrawMatrix(int eye, unsigned* id) {
    if (!s.view) {  // the scene went away mid-frame (a cut, a stage ending): the last view stays
        if (!s.drawValid) {
            static const float kZero[16] = {};
            *id = 0;
            return kZero;
        }
    } else if (!s.drawValid || memcmp(s.lastView, s.view, sizeof s.lastView) != 0) {
        memcpy(s.lastView, s.view, sizeof s.lastView);
        const M4 w = worldFromView(s.lastView);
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
extern "C" int GXPC_VrAimDir(float out[3]) {
    if (!s.on || !s.aimValid || !s.rigValid) return 0;
    float r[3], u[3], b[3];
    axes(s.yaw, s.pitch, r, u, b);
    const float* d = s.aimStage;
    for (int i = 0; i < 3; i++) out[i] = r[i] * d[0] + u[i] * d[1] + b[i] * d[2];
    s.aimHold = 3;
    return 1;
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
