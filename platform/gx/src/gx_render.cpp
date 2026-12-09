// OpenGL 3.3 backend: EFB as an FBO, batched primitive submission, GL state
// derived from the BP/XF registers, EFB copies (display and texture) and XFB
// presentation.
#include "gx_internal.h"
#include "gl_funcs.h"
#include "gx_glcache.h"
#include "gx_vr.h"
#include "sms_gx/gx_pc.h"

#include <math.h>
#include <algorithm>
#include <chrono>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <unordered_map>
#ifdef __ANDROID__
#include <EGL/egl.h>  // eglGetProcAddress: glBufferStorageEXT (persistent stream buffer)
#endif

namespace gx {

// Where the picture is presented: the window (0), or the headset's screen
// (gx_xr.cpp) while GXPC_Present draws for it.
GLuint g_presentFbo = 0;
int g_presentEye = 0;
int g_presentStretch = 0;
int g_stereoEye = 0;

uint32_t g_statTexUploads, g_statShaderCompiles;
uint64_t g_statTexHashBytes, g_statTexInvalidates;
namespace gl {
extern uint64_t g_statGlCalls;
void logTopCalls(uint32_t frames);
}
extern double g_decodeSeconds;
static GXPCStats s_stats;
void shaderShutdown();

// SMS_GX_STATS=n: every n display frames, log draws, uploads and the wall time
// spent inside sms_gx (flushes, texture decode, copies) against the frame time.
static double s_gxSeconds = 0, s_texSeconds = 0, s_copySeconds = 0, s_peekSeconds = 0;
double g_flushSeconds = 0;  // in flushBatch (read by the vertex loader timer)
static double s_waitSeconds = 0;  // blocked on the GPU
double g_presentSeconds = 0, g_swapSeconds = 0;  // GXPC_Present (gx_platform.cpp)
static double (*s_idleClock)(void) = nullptr;
static double nowSeconds() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
// Per-draw clocks can themselves limit mobile frame rates. Keep all GX
// timings opt-in; the normal FPS/counter overlay needs only a frame clock.
// SMS_GX_STATS or GXPC_SetDetailedTimers enables the full breakdown.
static bool statsEnv() {
    const char* e = getenv("SMS_GX_STATS");
    return e && atoi(e) > 0;
}
bool g_gxStats = statsEnv();
struct GxTimer {
    double* acc;
    double t0;
    explicit GxTimer(double* a = &s_gxSeconds) : acc(g_gxStats ? a : nullptr),
                                                 t0(acc ? nowSeconds() : 0) {}
    ~GxTimer() {
        if (acc) *acc += nowSeconds() - t0;
    }
};

enum { EFB_W = 640, EFB_H = 528 };

static float s_scale = 1.0f;
float efbScale() { return s_scale; }
// the scale the EFB was made for (the largest; gx_dynres draws below it, in its lower left corner)
static float s_scaleMax = 1.0f;

// Widescreen (GXPC_SetWidescreen): the EFB is s_efbW = 640 * s_wide wide
// while the game keeps working in 640-wide coordinates, which each draw,
// copy and peek maps into it (XMap: x' = a * x + b, clip x scaled by clip):
//   stretched (a = s_wide): the game camera, which the widescreen patch
//     widens itself, 2D that spans the whole width (fades, screen copies
//     drawn back), full-width copies and clears, peeks;
//   centred (b = s_ox): 2D and 3D that cover part of the screen (the HUD).
// A full-screen perspective draw whose projection the game did not widen
// (title, file select, cutscene overlays) is stretched with its clip x
// scaled by 1 / s_wide: its field of view widens, and what the game placed
// at x lands on x + s_ox, beside the centred HUD.
static float s_wide = 1.0f;
static int s_efbW = EFB_W, s_ox = 0;
struct XMap {
    float a = 1, b = 0, clip = 1;
};
static XMap s_xmap;
static bool s_stretch2D = false;  // GXPC_SetStretch2D: the game's faders
static bool s_wide2D = false;     // GXPC_SetWide2D: 2D the game laid out past the 4:3 edges (the map)
// SMS_WIDESCREEN_HUD=edges: while the game draws its gameplay HUD
// (GXPC_SetHud), a piece in the left third of the 4:3 frame goes to the left
// edge of the wide one and one in the right third to the right edge; the
// middle stays centred. A piece is the outermost J2D pane being drawn that
// is narrower than three quarters of the screen (wider ones are the HUD's
// screen-sized containers), with everything in it (GXPC_HudPaneBegin), or
// else a draw on its own.
static bool s_hudEdges = false, s_hud = false;
struct HudPane {
    float x1, x2;
};
static std::vector<HudPane> s_hudPanes;  // the J2D panes being drawn, outermost first
static float s_hudAnchor = -1.0f;        // the piece's centre (game x), -1 for none

static float hudOffset(float at) {
    if (at < float(EFB_W) / 3) return 0.0f;
    if (at > float(EFB_W) * 2 / 3) return float(2 * s_ox);
    return float(s_ox);
}
// the offset of a centred draw whose own centre is at game x `at`
static float centredOffset(float at) {
    if (!s_hud) return float(s_ox);
    return hudOffset(s_hudAnchor >= 0.0f ? s_hudAnchor : at);
}
// the game camera's aspect (TMarDirector: video width 660 * 0.91346 / 448)
static const float kCamAspect = 660.0f * 0.91346145f / 448.0f;
static GLuint s_efbFbo, s_efbColor, s_efbDepth;
// SMS_MSAA=n: the game draws into s_efbFbo, built from multisampled
// renderbuffers; every read of the EFB (copies, peeks) first resolves it into
// s_efbResolveFbo, which holds s_efbColor and s_efbDepth.
static int s_msaa = 0;
static GLuint s_efbResolveFbo, s_efbMsColor, s_efbMsDepth;

// Stereoscopic 3D (Meta Quest, after GalaxyQuest): every draw is made twice,
// into the EFB for the left eye and into s_efbFboR for the right, each
// shifted sideways in the vertex shader (u_stereo).  A point's separation on
// the virtual screen, in eye distances, is far - depth * (focus / its own
// depth): Mario (the focus) comes out in front of the screen, the distance
// goes to nearly infinitely far.  (Nearer points are not held back: that
// shift is linear in clip space, so big triangles such as the ground stay flat.)
// The HUD floats in front.  EFB copies get a right-eye twin (efbCopyTwin)
// that the right eye's draws sample, and the XFB a right-eye picture.  MSAA
// is off with it (the right eye has no multisampled EFB).
// Both eyes share one EFB, side by side: the right eye's half starts at
// s_eyeX pixels.  Switching between two framebuffers for every draw made the
// driver end and start a render pass each time (some 900 a frame on the
// Quest 3, most of the frame's CPU time); a viewport change does not.
// SMS_VR_STEREO_SPLIT=1 keeps the right eye in its own s_efbFboR.
static GLuint s_efbFboR, s_efbColorR, s_efbDepthR;
static int s_eyeX = 0;              // the right eye's half in s_efbFbo (0: its own s_efbFboR)
static int s_efbTexW = 0;           // the EFB textures' width, pixels (both halves side by side)
static int s_efbTexH = 0;           // and their height (the drawn part is EFB_H * s_scale of it)
static bool s_stereoReady = false;  // the right eye's EFB exists
static bool s_stereoOn = false;     // drawing both eyes now
static float s_stK = 0.0f;          // eye separation / picture width (one eye's shift is +-k * separation in NDC)
static float s_stDepth = 1.75f, s_stFar = 0.95f;
static const float kStereoNear = 2.5f;
static float s_stFocus = 1500.0f;   // Mario's depth in game units, smoothed
static volatile float s_stFocusRaw = 0.0f;  // from the game (GXPC_SetStereoFocus)
static double s_stFocusClock = 0.0;
static bool s_hudStereo = false;    // GXPC_SetHud, whatever the widescreen HUD setting
// Immersive VR (gx_vr.h): the world's draws are seen from the eyes; the HUD
// and the 2D (menus, texts, fades) go to their own target, shown on a panel.
// The HUD is drawn twice, over black and over white: what a draw does to
// each tells its true coverage whatever its blending (vrHudKey).
static GLuint s_hudFbo, s_hudTex, s_hudDepth, s_hudPic, s_hudPicFbo;
static GLuint s_hudFboW, s_hudTexW, s_hudDepthW, s_hudKeyProg;
static GLuint s_hudVeilProg, s_hudVeilTex, s_hudVeilFbo;  // the veil over the HUD (kHudVeilFs)
// The tabletop's mask, each eye's at its display copy: how much of each pixel
// is the table (the world's depth on it; its edges fade out), for gx_xr.
static GLuint s_tabMask[2], s_tabMaskProg;
static GLint s_tabMaskURect, s_tabMaskUInv, s_tabMaskUFade, s_tabMaskUHalf, s_tabMaskUSphere, s_tabMaskUOver;
static int s_tabMaskW, s_tabMaskH;
static int s_hudW, s_hudH;
static GLuint s_vao;
static GLuint s_copyProg, s_copyVao;
static GLint s_copyUMode, s_copyURect, s_copyUAlphaOne;
static GLuint s_tmpFbo;
static GLuint s_overlayTex;
static float s_overlayAlpha = 1.0f;  // GXPC_SetOverlayAlpha
static GLuint s_overlayProg;
static GLint s_overlayRect, s_overlayWindow, s_overlayColor, s_overlayUAlpha;
static GXPCStats s_lastFrameStats;
static bool s_ready = false;
static bool s_xfDirty = true;

// Append-only stream of per-draw data (vertices, indices, the XF block) in
// one GL buffer, a batch's pieces written through one unsynchronized map. The
// buffer is split into four segments; a fence marks the end of each one's use,
// and a segment is only written again once its fence has passed, so a write
// never touches data a queued draw still reads. Replaces a glBufferData
// reallocation (or a glBufferSubData into a buffer every queued draw uses) per
// batch, and a map per piece (map/unmap were half of all GL calls).
struct StreamPiece {
    const void* data;
    size_t bytes, align;
    size_t at;  // out: offset written at, a multiple of align
};
struct StreamBuffer {
    enum { kSegments = 4 };
    GLuint buf = 0;
    size_t size = 0, pos = 0;
    GLsync fence[kSegments] = {};

    uint8_t* mapped = nullptr;  // persistently mapped (SMS_GX_PERSISTENT_BUFFER), else null

    void init(size_t bytes) {
        size = bytes;
        glGenBuffers(1, &buf);
        glcBindArrayBuffer(buf);
        if (initPersistent()) return;
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(size), nullptr, GL_STREAM_DRAW);
    }
    // Experimental (Settings → OTHER, automatic on Adreno): the buffer is
    // mapped once for good (GL_EXT_buffer_storage) instead of mapped and
    // unmapped for every draw, which some drivers make slow. The segment
    // fences still keep the CPU from writing where the GPU reads.
    bool initPersistent() {
#ifdef __ANDROID__
        const char* e = getenv("SMS_GX_PERSISTENT_BUFFER");
        bool automatic = !e || !strcmp(e, "auto");
        if (automatic) {
            const char* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
            if (!renderer || !strstr(renderer, "Adreno")) return false;
        } else if (strcmp(e, "1") != 0) {
            return false;
        }
        bool ext = false;
        GLint n = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        for (GLint i = 0; i < n && !ext; i++) {
            const char* x = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, GLuint(i)));
            ext = x && !strcmp(x, "GL_EXT_buffer_storage");
        }
        typedef void (*BufferStorageFn)(GLenum, GLsizeiptr, const void*, GLbitfield);
        auto storage = ext ? reinterpret_cast<BufferStorageFn>(eglGetProcAddress("glBufferStorageEXT")) : nullptr;
        if (!storage) {
            logmsg("persistent stream buffer: not offered by the driver, using map/unmap");
            return false;
        }
        const GLbitfield kPersistent = 0x0040, kCoherent = 0x0080;  // GL_MAP_PERSISTENT/COHERENT_BIT_EXT
        storage(GL_ARRAY_BUFFER, GLsizeiptr(size), nullptr, GL_MAP_WRITE_BIT | kPersistent | kCoherent);
        mapped = static_cast<uint8_t*>(glMapBufferRange(GL_ARRAY_BUFFER, 0, GLsizeiptr(size),
                                                        GL_MAP_WRITE_BIT | kPersistent | kCoherent));
        if (!mapped) {  // immutable now: start over with a new buffer
            glDeleteBuffers(1, &buf);
            glGenBuffers(1, &buf);
            // Deletion unbound it; the driver may recycle the same name.
            g_glc.arrayBuffer = ~0u;
            glcBindArrayBuffer(buf);
            logmsg("persistent stream buffer: mapping failed, using map/unmap");
            return false;
        }
        logmsg("persistent stream buffer: on (%zu MiB)%s", size >> 20, automatic ? " [auto]" : "");
        return true;
#else
        return false;
#endif
    }
    size_t unfenced = 0;  // first segment written since the last fence

    size_t segOf(size_t p) const { return p * kSegments / size; }
    // Every draw reading what was written so far has been issued: fence the
    // segments from `unfenced` through `last`.
    void fenceThrough(size_t last) {
        for (size_t sg = unfenced; sg <= last && sg < kSegments; sg++)
            if (!fence[sg]) fence[sg] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }
    void waitSegment(size_t seg) {
        if (!fence[seg]) return;
        GxTimer tw(&s_waitSeconds);
        GLenum status = glClientWaitSync(fence[seg], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
        if (status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED) {
            // A timeout or failed wait does not retire the GPU's readers.
            logmsg("stream buffer: fence wait returned 0x%x, finishing before reuse", unsigned(status));
            glFinish();
        }
        glDeleteSync(fence[seg]);
        fence[seg] = 0;
    }
    static size_t worstCase(const StreamPiece* pc, int n) {
        size_t w = 0;
        for (int i = 0; i < n; i++) w += pc[i].bytes + pc[i].align;
        return w;
    }
    // appendAll of pieces this large starts over at the buffer's beginning
    bool wouldWrap(size_t worst) const { return pos + worst > size; }
    // A cached XF block must not outlive its segment's fence. Copy it
    // before a draw can leave that segment, including alignment padding.
    bool needsFreshXf(size_t worst, size_t xfAt) const {
        return wouldWrap(worst) || segOf(pos) != segOf(xfAt)
            || segOf(pos + worst - 1) != segOf(xfAt);
    }
    // Writes the pieces one after another (each at a multiple of its
    // alignment) and sets their offsets. Called before the draw that reads
    // them, after the previous one.
    void appendAll(StreamPiece* pc, int n) {
        size_t start = wouldWrap(worstCase(pc, n)) ? 0 : pos;
        size_t end = start;
        for (int i = 0; i < n; i++) {
            pc[i].at = (end + pc[i].align - 1) / pc[i].align * pc[i].align;
            end = pc[i].at + pc[i].bytes;
        }
        size_t first = pc[0].at;
        size_t cur = segOf(pos ? pos - 1 : 0);
        if (start == 0 && pos != 0) {  // wrap
            fenceThrough(kSegments - 1);
            unfenced = 0;
        } else if (segOf(first) != cur) {
            fenceThrough(segOf(first) - 1);
            unfenced = segOf(first);
        }
        for (size_t sg = segOf(first), last = segOf(end - 1); sg <= last; sg++) waitSegment(sg);
        if (mapped) {
            for (int i = 0; i < n; i++) memcpy(mapped + pc[i].at, pc[i].data, pc[i].bytes);
            pos = end;
            return;
        }
        glcBindArrayBuffer(buf);
        uint8_t* dst = static_cast<uint8_t*>(
            glMapBufferRange(GL_ARRAY_BUFFER, GLintptr(first), GLsizeiptr(end - first),
                             GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT | GL_MAP_INVALIDATE_RANGE_BIT));
        if (dst) {
            for (int i = 0; i < n; i++) memcpy(dst + (pc[i].at - first), pc[i].data, pc[i].bytes);
            glUnmapBuffer(GL_ARRAY_BUFFER);
        }
        pos = end;
    }
};
static StreamBuffer s_stream;
static GLint s_uboAlign = 256;

// One VAO per packed vertex format: attribute pointers into the vertex stream
// for the attributes the format holds; the others read the constant values
// set in rendererInit (matrix indices: set per batch in flushBatch).
static std::unordered_map<uint32_t, GLuint> s_fmtVaos;

static GLuint vaoForFormat(uint32_t fmt) {
    GLuint& vao = s_fmtVaos[fmt];
    if (vao) return vao;
    const VtxFmtLayout& l = vtxFmtLayout(fmt);
    glGenVertexArrays(1, &vao);
    glcBindVertexArray(vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s_stream.buf);
    glcBindArrayBuffer(s_stream.buf);
    const GLsizei st = l.stride;
    auto off = [](size_t o) { return reinterpret_cast<const void*>(o); };
    auto attr = [&](GLuint i, bool on, GLint n, GLenum type, GLboolean norm, size_t o) {
        if (!on) return;
        glVertexAttribPointer(i, n, type, norm, st, off(o));
        glEnableVertexAttribArray(i);
    };
    attr(0, true, 3, GL_FLOAT, GL_FALSE, 0);
    attr(1, fmt & VF_NRM, 3, GL_FLOAT, GL_FALSE, l.nrm);
    attr(2, (fmt & VF_NRM) && (fmt & VF_NBT), 3, GL_FLOAT, GL_FALSE, l.nrm + 12);
    attr(3, (fmt & VF_NRM) && (fmt & VF_NBT), 3, GL_FLOAT, GL_FALSE, l.nrm + 24);
    attr(4, fmt & VF_CLR0, 4, GL_UNSIGNED_BYTE, GL_TRUE, l.clr[0]);
    attr(5, fmt & (VF_CLR0 << 1), 4, GL_UNSIGNED_BYTE, GL_TRUE, l.clr[1]);
    for (int t = 0; t < 8; t++) attr(GLuint(6 + t), fmt & (VF_TEX0 << t), 2, GL_FLOAT, GL_FALSE, l.tex[t]);
    if (fmt & VF_MTX) {
        glVertexAttribIPointer(14, 3, GL_UNSIGNED_INT, st, off(l.mtx));
        glEnableVertexAttribArray(14);
    }
    return vao;
}

// The batch: packed vertices and their indices. Plain growable arrays rather
// than vectors, so growing does not zero-fill and an index is one store.
template <typename T> struct GrowBuf {
    T* data = nullptr;
    size_t size = 0, cap = 0;
    T* reserve(size_t more) {  // room for `more` past size; returns the end
        if (size + more > cap) {
            size_t c = cap ? cap : 4096;
            while (c < size + more) c *= 2;
            T* d = static_cast<T*>(realloc(data, c * sizeof(T)));
            if (!d) fatal("out of memory growing a draw batch");
            data = d;
            cap = c;
        }
        return data + size;
    }
};
static GrowBuf<uint8_t> s_bdata;  // the batch's packed vertices
static uint32_t s_bcount = 0, s_bfmt = 0, s_bstride = 12;
static GrowBuf<uint32_t> s_bidx;
static PrimClass s_bclass = PRIM_TRIS;

struct Xfb {
    GLuint tex;
    int w, h;
    GLuint texR;  // stereoscopic 3D: the right eye's picture (0: none)
    int wR, hR;   // its size (it follows the scale on its own: gx_dynres changes it)
};
static std::unordered_map<const void*, Xfb> s_xfbs;
static const void* s_lastXfb = nullptr;

void markXfMemDirty() { s_xfDirty = true; }
FILE* traceFile();
const char* traceDir();
void traceFrameAdvance();
void traceDraw(int prim, uint32_t nverts, uint32_t nidx, const HostVertex* v, int progId);
void traceCopy(bool disp, int x, int y, int w, int h, const void* dest, uint32_t ctrl);
void traceProbe();
void (*g_displayCopyHook)(const void* xfb) = nullptr;
bool rendererReady() { return s_ready; }

static GLuint compileProgram(const char* vs, const char* fs) {
    auto sh = [](GLenum t, const char* src) {
        GLuint s = glCreateShader(t);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[2048];
            glGetShaderInfoLog(s, sizeof log, nullptr, log);
            logmsg("internal shader failed: %s", log);
        }
        return s;
    };
    GLuint v = sh(GL_VERTEX_SHADER, vs), f = sh(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glBindFragDataLocation(p, 0, "o_color");
    glLinkProgram(p);
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

// EFB -> texture conversion.  The output is what sampling the GX texture of
// the copy's format would return, so later draws can use it directly.
#ifdef SMS_GLES
static const char* kCopyVs = R"(#version 300 es
precision highp float;
precision highp int;
uniform vec4 u_rect; // x, y, w, h in EFB texture coordinates (0..1)
out vec2 v_uv;
void main() {
  vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  v_uv = u_rect.xy + p * u_rect.zw;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
static const char* kCopyFs = R"(#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_color;
uniform sampler2D u_depth;
uniform int u_mode;     // bit 5: depth copy, bit 4: intensity (YUV) conversion, bits 0-3: format
uniform int u_alphaOne; // EFB pixel format has no alpha
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
float q(float v, float bits) { float m = exp2(bits) - 1.0; return floor(v * m + 0.5) / m; }
void main() {
  int f = u_mode & 15;
  if ((u_mode & 32) != 0) {
    uint z = uint(clamp(texture(u_depth, v_uv).r, 0.0, 1.0) * 16777215.0);
    float hi = float((z >> 16) & 255u) / 255.0, mid = float((z >> 8) & 255u) / 255.0, lo = float(z & 255u) / 255.0;
    if (f == 1) o_color = vec4(hi);                        // Z8
    else if (f == 11 || f == 3) o_color = vec4(mid, mid, mid, hi); // Z16 (IA8 layout)
    else if (f == 6) o_color = vec4(hi, mid, lo, 1.0);     // Z24X8
    else if (f == 0) o_color = vec4(q(hi, 4.0));           // Z4
    else if (f == 9) o_color = vec4(mid);                  // Z8M
    else if (f == 10) o_color = vec4(lo);                  // Z8L
    else if (f == 12) o_color = vec4(lo, lo, lo, mid);     // Z16L
    else o_color = vec4(hi);
    return;
  }
  vec4 c = texture(u_color, v_uv);
  if (u_alphaOne != 0) c.a = 1.0;
  if ((u_mode & 16) != 0) {
    float y = clamp(0.257 * c.r + 0.504 * c.g + 0.098 * c.b + 16.0 / 255.0, 0.0, 1.0);
    if (f == 0) o_color = vec4(q(y, 4.0));
    else if (f == 1) o_color = vec4(y);
    else if (f == 2) o_color = vec4(vec3(q(y, 4.0)), q(c.a, 4.0));
    else if (f == 3) o_color = vec4(vec3(y), c.a);
    else o_color = c;
    return;
  }
  if (f == 0) o_color = vec4(q(c.r, 4.0));                                // R4
  else if (f == 2) o_color = vec4(vec3(q(c.r, 4.0)), q(c.a, 4.0));        // RA4
  else if (f == 3) o_color = vec4(c.rrr, c.a);                            // RA8
  else if (f == 4) o_color = vec4(q(c.r, 5.0), q(c.g, 6.0), q(c.b, 5.0), 1.0); // RGB565
  else if (f == 5) o_color = c.a > 0.99 ? vec4(q(c.r, 5.0), q(c.g, 5.0), q(c.b, 5.0), 1.0)
                                        : vec4(q(c.r, 4.0), q(c.g, 4.0), q(c.b, 4.0), q(c.a, 3.0)); // RGB5A3
  else if (f == 7) o_color = vec4(c.a);                                   // A8
  else if (f == 8) o_color = vec4(c.r);                                   // R8
  else if (f == 9) o_color = vec4(c.g);                                   // G8
  else if (f == 10) o_color = vec4(c.b);                                  // B8
  else if (f == 11) o_color = vec4(c.ggg, c.r);                           // RG8 read as IA8
  else if (f == 12) o_color = vec4(c.bbb, c.g);                           // GB8 read as IA8
  else o_color = c;                                                       // RGBA8 / YUVA8
}
)";
#else
static const char* kCopyVs = R"(#version 330 core
uniform vec4 u_rect; // x, y, w, h in EFB texture coordinates (0..1)
out vec2 v_uv;
void main() {
  vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  v_uv = u_rect.xy + p * u_rect.zw;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
static const char* kCopyFs = R"(#version 330 core
uniform sampler2D u_color;
uniform sampler2D u_depth;
uniform int u_mode;     // bit 5: depth copy, bit 4: intensity (YUV) conversion, bits 0-3: format
uniform int u_alphaOne; // EFB pixel format has no alpha
in vec2 v_uv;
out vec4 o_color;
float q(float v, float bits) { float m = exp2(bits) - 1.0; return floor(v * m + 0.5) / m; }
void main() {
  int f = u_mode & 15;
  if ((u_mode & 32) != 0) {
    uint z = uint(clamp(texture(u_depth, v_uv).r, 0.0, 1.0) * 16777215.0);
    float hi = float((z >> 16) & 255u) / 255.0, mid = float((z >> 8) & 255u) / 255.0, lo = float(z & 255u) / 255.0;
    if (f == 1) o_color = vec4(hi);                        // Z8
    else if (f == 11 || f == 3) o_color = vec4(mid, mid, mid, hi); // Z16 (IA8 layout)
    else if (f == 6) o_color = vec4(hi, mid, lo, 1.0);     // Z24X8
    else if (f == 0) o_color = vec4(q(hi, 4.0));           // Z4
    else if (f == 9) o_color = vec4(mid);                  // Z8M
    else if (f == 10) o_color = vec4(lo);                  // Z8L
    else if (f == 12) o_color = vec4(lo, lo, lo, mid);     // Z16L
    else o_color = vec4(hi);
    return;
  }
  vec4 c = texture(u_color, v_uv);
  if (u_alphaOne != 0) c.a = 1.0;
  if ((u_mode & 16) != 0) {
    float y = clamp(0.257 * c.r + 0.504 * c.g + 0.098 * c.b + 16.0 / 255.0, 0.0, 1.0);
    if (f == 0) o_color = vec4(q(y, 4.0));
    else if (f == 1) o_color = vec4(y);
    else if (f == 2) o_color = vec4(vec3(q(y, 4.0)), q(c.a, 4.0));
    else if (f == 3) o_color = vec4(vec3(y), c.a);
    else o_color = c;
    return;
  }
  if (f == 0) o_color = vec4(q(c.r, 4.0));                                // R4
  else if (f == 2) o_color = vec4(vec3(q(c.r, 4.0)), q(c.a, 4.0));        // RA4
  else if (f == 3) o_color = vec4(c.rrr, c.a);                            // RA8
  else if (f == 4) o_color = vec4(q(c.r, 5.0), q(c.g, 6.0), q(c.b, 5.0), 1.0); // RGB565
  else if (f == 5) o_color = c.a > 0.99 ? vec4(q(c.r, 5.0), q(c.g, 5.0), q(c.b, 5.0), 1.0)
                                        : vec4(q(c.r, 4.0), q(c.g, 4.0), q(c.b, 4.0), q(c.a, 3.0)); // RGB5A3
  else if (f == 7) o_color = vec4(c.a);                                   // A8
  else if (f == 8) o_color = vec4(c.r);                                   // R8
  else if (f == 9) o_color = vec4(c.g);                                   // G8
  else if (f == 10) o_color = vec4(c.b);                                  // B8
  else if (f == 11) o_color = vec4(c.ggg, c.r);                           // RG8 read as IA8
  else if (f == 12) o_color = vec4(c.bbb, c.g);                           // GB8 read as IA8
  else o_color = c;                                                       // RGBA8 / YUVA8
}
)";
#endif

// ------------------------------------------------------------ post-processing
// The XFB reaches the window through up to two passes: FXAA at the XFB's own
// size (SMS_FXAA), then a scaling pass into the letterboxed viewport that also
// sharpens (SMS_SHARPEN) and applies the brightness curve (SMS_GAMMA).
// SMS_PRESENT_FILTER picks the scaler: bilinear (an area average when the
// XFB is larger than the window, so a high internal resolution supersamples),
// nearest, or sharp (bilinear only between texels: crisp pixels at any size).
// SMS_ASPECT=stretch fills the window; integer keeps whole multiples of 640x528.
#ifdef SMS_GLES
static const char* kPostVs = R"(#version 300 es
precision highp float;
precision highp int;
uniform int u_flip;
out vec2 v_uv;
void main() {
  vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  v_uv = u_flip != 0 ? vec2(p.x, 1.0 - p.y) : p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
static const char* kFxaaFs = R"(#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_tex;
uniform vec2 u_rcp;  // 1 / texture size
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
  vec3 nw = texture(u_tex, v_uv + vec2(-1.0, -1.0) * u_rcp).rgb;
  vec3 ne = texture(u_tex, v_uv + vec2( 1.0, -1.0) * u_rcp).rgb;
  vec3 sw = texture(u_tex, v_uv + vec2(-1.0,  1.0) * u_rcp).rgb;
  vec3 se = texture(u_tex, v_uv + vec2( 1.0,  1.0) * u_rcp).rgb;
  vec3 m  = texture(u_tex, v_uv).rgb;
  float lNW = luma(nw), lNE = luma(ne), lSW = luma(sw), lSE = luma(se), lM = luma(m);
  float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
  float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
  vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
  float reduce = max((lNW + lNE + lSW + lSE) * (0.25 / 8.0), 1.0 / 128.0);
  float rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * rcpMin, vec2(-8.0), vec2(8.0)) * u_rcp;
  vec3 a = 0.5 * (texture(u_tex, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                  texture(u_tex, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb);
  vec3 b = a * 0.5 + 0.25 * (texture(u_tex, v_uv - dir * 0.5).rgb + texture(u_tex, v_uv + dir * 0.5).rgb);
  float lB = luma(b);
  o_color = vec4((lB < lMin || lB > lMax) ? a : b, 1.0);
}
)";
static const char* kScaleFs = R"(#version 300 es
precision mediump float;
precision mediump int;
precision mediump sampler2D;
uniform sampler2D u_tex;
uniform vec2 u_src;      // texture size in texels
uniform vec2 u_dst;      // viewport size in pixels
uniform int u_filter;    // 0 bilinear/area, 1 nearest, 2 sharp
uniform float u_sharpen; // 0..1
uniform float u_gamma;   // 1: unchanged; above 1 brightens
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
void main() {
  vec3 c;
  if (u_filter == 1) {
    c = texelFetch(u_tex, clamp(ivec2(v_uv * u_src), ivec2(0), ivec2(u_src) - 1), 0).rgb;
  } else {
    c = texture(u_tex, v_uv).rgb;
  }
  if (u_gamma != 1.0) c = pow(max(c, vec3(0.0)), vec3(1.0 / u_gamma));
  o_color = vec4(c, 1.0);
}
)";
#else
static const char* kPostVs = R"(#version 330 core
uniform int u_flip;
out vec2 v_uv;
void main() {
  vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  v_uv = u_flip != 0 ? vec2(p.x, 1.0 - p.y) : p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";
static const char* kFxaaFs = R"(#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_rcp;  // 1 / texture size
in vec2 v_uv;
out vec4 o_color;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
  vec3 nw = texture(u_tex, v_uv + vec2(-1.0, -1.0) * u_rcp).rgb;
  vec3 ne = texture(u_tex, v_uv + vec2( 1.0, -1.0) * u_rcp).rgb;
  vec3 sw = texture(u_tex, v_uv + vec2(-1.0,  1.0) * u_rcp).rgb;
  vec3 se = texture(u_tex, v_uv + vec2( 1.0,  1.0) * u_rcp).rgb;
  vec3 m  = texture(u_tex, v_uv).rgb;
  float lNW = luma(nw), lNE = luma(ne), lSW = luma(sw), lSE = luma(se), lM = luma(m);
  float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
  float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
  vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
  float reduce = max((lNW + lNE + lSW + lSE) * (0.25 / 8.0), 1.0 / 128.0);
  float rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * rcpMin, vec2(-8.0), vec2(8.0)) * u_rcp;
  vec3 a = 0.5 * (texture(u_tex, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                  texture(u_tex, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb);
  vec3 b = a * 0.5 + 0.25 * (texture(u_tex, v_uv - dir * 0.5).rgb + texture(u_tex, v_uv + dir * 0.5).rgb);
  float lB = luma(b);
  o_color = vec4((lB < lMin || lB > lMax) ? a : b, 1.0);
}
)";
static const char* kScaleFs = R"(#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_src;      // texture size in texels
uniform vec2 u_dst;      // viewport size in pixels
uniform int u_filter;    // 0 bilinear/area, 1 nearest, 2 sharp
uniform float u_sharpen; // 0..1
uniform float u_gamma;   // 1: unchanged; above 1 brightens
in vec2 v_uv;
out vec4 o_color;
vec3 areaSample(vec2 uv) {
  vec2 ratio = u_src / u_dst;  // texels per pixel
  if (ratio.x <= 1.0 && ratio.y <= 1.0) return texture(u_tex, uv).rgb;
  ivec2 n = ivec2(clamp(ceil(ratio), vec2(1.0), vec2(8.0)));
  vec2 stepUv = ratio / vec2(n) / u_src;
  vec2 start = uv - 0.5 * ratio / u_src + 0.5 * stepUv;
  vec3 acc = vec3(0.0);
  for (int j = 0; j < n.y; j++)
    for (int i = 0; i < n.x; i++) acc += texture(u_tex, start + vec2(i, j) * stepUv).rgb;
  return acc / float(n.x * n.y);
}
vec3 fetch(vec2 uv) {
  if (u_filter == 1) return texelFetch(u_tex, clamp(ivec2(uv * u_src), ivec2(0), ivec2(u_src) - 1), 0).rgb;
  if (u_filter == 2 && u_dst.x >= u_src.x) {
    vec2 scale = max(floor(u_dst / u_src), vec2(1.0));
    vec2 texel = uv * u_src;
    vec2 base = floor(texel - 0.5) + 0.5;
    vec2 f = texel - base;
    vec2 region = 0.5 - 0.5 / scale;
    vec2 d = f - 0.5;
    f = (d - clamp(d, -region, region)) * scale + 0.5;
    return texture(u_tex, (base + f) / u_src).rgb;
  }
  return areaSample(uv);
}
void main() {
  vec3 c = fetch(v_uv);
  if (u_sharpen > 0.0) {
    // contrast-adaptive: sharpen less where the neighbourhood already has contrast
    vec2 d = max(1.0 / u_src, 1.0 / u_dst);
    vec3 n = texture(u_tex, v_uv + vec2(0.0, -d.y)).rgb, s = texture(u_tex, v_uv + vec2(0.0, d.y)).rgb;
    vec3 w = texture(u_tex, v_uv + vec2(-d.x, 0.0)).rgb, e = texture(u_tex, v_uv + vec2(d.x, 0.0)).rgb;
    vec3 mn = min(c, min(min(n, s), min(w, e))), mx = max(c, max(max(n, s), max(w, e)));
    vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 1e-4), 0.0, 1.0));
    vec3 wgt = -amp * mix(0.125, 0.2, u_sharpen);
    c = clamp((c + (n + s + w + e) * wgt) / (1.0 + 4.0 * wgt), 0.0, 1.0);
  }
  if (u_gamma != 1.0) c = pow(max(c, vec3(0.0)), vec3(1.0 / u_gamma));
  o_color = vec4(c, 1.0);
}
)";
#endif

struct PostSettings {
    bool fxaa = false;
    int filter = 0;        // 0 bilinear/area, 1 nearest, 2 sharp
    float sharpen = 0.0f;  // 0..1
    float gamma = 1.0f;
    int aspect = 0;        // 0 keep, 1 stretch, 2 integer
};
static PostSettings s_post;
static GLuint s_fxaaProg, s_scaleProg, s_postTex, s_postFbo;
static GLint s_fxaaURcp, s_fxaaUFlip, s_scaleUSrc, s_scaleUDst, s_scaleUFilter, s_scaleUSharpen, s_scaleUGamma,
    s_scaleUFlip;
static int s_postW, s_postH;

// The HUD's coverage from its pictures over black (u_b) and over white (u_w):
// what shows the background through it is transparent; premultiplied colour.
// A veil over the whole picture (the game's own tint or shade, u_v: see
// kHudVeilFs) counts as none,
// and so does coverage under 12%. A heavier veil (a fade to black, a menu's
// darkening) is kept more and more, all of it from 60%.
static const char* kHudKeyFs =
#ifdef SMS_GLES
    "#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n"
#else
    "#version 330 core\n"
#endif
    "uniform sampler2D u_b;\nuniform sampler2D u_w;\nuniform sampler2D u_v;\nin vec2 v_uv;\nlayout(location = 0) out vec4 o_color;\n"
    "void main() {\n"
    "  vec3 b = texture(u_b, v_uv).rgb, w = texture(u_w, v_uv).rgb;\n"
    "  float a = clamp(1.0 - dot(w - b, vec3(1.0 / 3.0)), 0.0, 1.0);\n"
    "  float veil = texture(u_v, vec2(0.5)).r;\n"
    "  float t = max(0.12, (veil + 0.04) * (1.0 - smoothstep(0.3, 0.6, veil)));\n"
    "  float k = clamp((a - t) / (1.0 - t), 0.0, 1.0);\n"
    "  o_color = vec4(min(b, vec3(a)) * (a > 0.0 ? k / a : 0.0), k);\n"
    "}\n";

// The veil over the HUD (hudVeil, once a frame into a 1x1 target): the game's
// tint or shade over the whole picture, as the coverage on a grid of points
// over all of it; when most of them have some, the least of those (the HUD's
// markers cover more), else none. Part of the target may be outside the
// game's picture, with nothing on it.
static const char* kHudVeilFs =
#ifdef SMS_GLES
    "#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n"
#else
    "#version 330 core\n"
#endif
    "uniform sampler2D u_b;\nuniform sampler2D u_w;\nin vec2 v_uv;\nlayout(location = 0) out vec4 o_color;\n"
    "void main() {\n"
    "  float some = 0.0, least = 1.0;\n"
    "  for (int j = 0; j < 6; j++)\n"
    "    for (int i = 0; i < 8; i++) {\n"
    "      vec2 uv = vec2((float(i) + 0.5) / 8.0, (float(j) + 0.5) / 6.0);\n"
    "      float c = clamp(1.0 - dot(texture(u_w, uv).rgb - texture(u_b, uv).rgb, vec3(1.0 / 3.0)), 0.0, 1.0);\n"
    "      if (c > 0.03) {\n"
    "        some += 1.0;\n"
    "        least = min(least, c);\n"
    "      }\n"
    "    }\n"
    "  o_color = vec4(some > 0.6 * 48.0 ? least : 0.0, 0.0, 0.0, 1.0);\n"
    "}\n";

// Diagnosis of the HUD's panel: with hud_dump beside settings.txt, the next immersive frame's HUD over black, over
// white and its panel picture are written there as hud_b.pam, hud_w.pam and hud_key.pam (RGBA), and hud_dump goes.
static void hudDumpCheck() {
    static int s_check = 0;
    if (++s_check % 15) return;
    const char* settings = getenv("SMS_SETTINGS");
    if (!settings) return;
    std::string dir = settings;
    const size_t slash = dir.find_last_of('/');
    dir = slash == std::string::npos ? std::string(".") : dir.substr(0, slash);
    const std::string trigger = dir + "/hud_dump";
    struct stat st;
    if (stat(trigger.c_str(), &st) != 0) return;
    remove(trigger.c_str());
    const GLuint fbos[3] = {s_hudFbo, s_hudFboW, s_hudPicFbo};
    const char* names[3] = {"hud_b.pam", "hud_w.pam", "hud_key.pam"};
    std::vector<unsigned char> px(size_t(s_hudW) * size_t(s_hudH) * 4);
    for (int i = 0; i < 3; i++) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbos[i]);
        glReadPixels(0, 0, s_hudW, s_hudH, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        const std::string path = dir + "/" + names[i];
        if (FILE* f = fopen(path.c_str(), "wb")) {
            fprintf(f, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", s_hudW, s_hudH);
            fwrite(px.data(), 1, px.size(), f);
            fclose(f);
        }
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    logmsg("HUD dumped into %s (%dx%d, scale %.2f of %.2f)", dir.c_str(), s_hudW, s_hudH, s_scale, s_scaleMax);
}

// The tabletop mask from the eye's depth (u_depth, the EFB: row 0 its top):
// the table's edges and its cut below fading, or the bubble's edge (u_sphere).
// Where nothing of the level was drawn (no depth), the translucent draws over
// nothing: water whose bottom is cut away or out of reach, smoke in the air.
// They do not write depth, but the EFB's alpha (cleared to 0, unused by the
// game without GX_PF_RGBA6_Z24) gathers their opacity, already faded at the
// edges by the world's fragment shader (see tableAlpha): it is the alpha
// there, and g says the colour is theirs over the EFB's clear colour.
static const char* kTabMaskFs =
#ifdef SMS_GLES
    "#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n"
#else
    "#version 330 core\n"
#endif
    "uniform sampler2D u_depth;\nuniform sampler2D u_color;\nuniform vec4 u_rect;\nuniform mat4 u_inv;\n"
    "uniform vec2 u_fade;\nuniform int u_sphere;\nuniform int u_over; // the EFB's alpha holds the translucent draws\n"
    "uniform vec3 u_half; // the eye's half of the EFB texture: x scale, x offset; y scale (the drawn part)\n"
    "in vec2 v_uv;\nlayout(location = 0) out vec4 o_color;\n"
    "void main() {\n"
    "  vec2 e = u_rect.xy + v_uv * u_rect.zw;\n"
    "  vec2 t = vec2(e.x * u_half.x + u_half.y, e.y * u_half.z);\n"
    "  float d = texture(u_depth, t).r;\n"
    "  if (d >= 0.999999) {\n"
    "    if (u_sphere == 2) { o_color = vec4(0.0); return; }\n"
    "    float o = u_over != 0 ? texture(u_color, t).a : 0.0;\n"
    "    o_color = vec4(o, o > 0.0 ? 1.0 : 0.0, 0.0, 0.0);\n"
    "    return;\n"
    "  }\n"
    // the eye's picture is upside down in the EFB
    "  vec4 p = u_inv * vec4(e.x * 2.0 - 1.0, 1.0 - e.y * 2.0, d * 2.0 - 1.0, 1.0);\n"
    "  p.xyz /= p.w;\n"
    "  float a;\n"
    // the window: 1 in front of its plane (what comes out of it; the world's shaders keep only the pop-out's)
    "  if (u_sphere == 2) {\n"
    "    a = p.z > 0.0 ? 1.0 : 0.0;\n"
    "  } else if (u_sphere != 0) {\n"
    "    a = 1.0 - smoothstep(1.0 - u_fade.x, 1.0, length(p.xyz));\n"
    "  } else {\n"
    "    a = (1.0 - smoothstep(1.0 - u_fade.x, 1.0, abs(p.x))) * (1.0 - smoothstep(1.0 - u_fade.y, 1.0, abs(p.z)));\n"
    "    a *= smoothstep(-1.0, -0.6, p.y);\n"
    "  }\n"
    "  o_color = vec4(a, 0.0, 0.0, 0.0);\n"
    "}\n";

// The tabletop: the EFB's clear colour at the last display copy's clear (the
// background under the next frame's translucent draws), and the one under
// the mask's frame.
static float s_tabBg[3], s_tabMaskBg[3];

// The tabletop's world draws in translucency (blended by their alpha) add
// their alpha into the EFB's alpha (GL_MAX) when the game leaves it unused
// (no GX_PF_RGBA6_Z24); the next draw's state puts the mask and the
// equation back (applyGlState compares with the state cache).
static void tableAlpha() {
    GlCache& c = g_glc;
    const uint32_t cm = g.bp[BP_CMODE0];
    if ((g.bp[BP_PE_CONTROL] & 7) == 1 || (g.bp[BP_CMODE1] >> 8) & 1) return;  // the game's own alpha
    if (!(cm & 1) || (cm >> 11) & 1 || !((cm >> 3) & 1)) return;  // not blended (or subtracted), or no colour
    if (((cm >> 8) & 7) != 4 && ((cm >> 5) & 7) != 5) return;    // not by its alpha (SRCALPHA / INVSRCALPHA)
    if (!c.cmask[3]) {
        c.cmask[3] = GL_TRUE;
        glColorMask(c.cmask[0], c.cmask[1], c.cmask[2], GL_TRUE);
    }
    if (c.beq[1] != GL_MAX) {
        c.beq[1] = GL_MAX;
        glBlendEquationSeparate(c.beq[0], GL_MAX);
    }
}

// The tabletop: Mario's water this frame left its alpha in the EFB for the mask (see tableWater); the draw being
// made is that water's last pass (not cut where the table ends: the spray goes out over the room).
static bool s_tabWaterAlpha, s_tabWaterPass;

// Mario's water: its drops add up their thickness in the EFB's alpha (no depth), then a last pass colours by that
// alpha and sets it to 0. On the tabletop the mask shows the room wherever the world left no depth, so the spray
// over the room was cut off. That last pass keeps the alpha instead (its colour stays), and the mask goes by it.
// Mario's silhouette behind walls is drawn the same way (over the world's depth: the mask is the same there).
static void tableWater() {
    s_tabWaterPass = false;
    const uint32_t cm = g.bp[BP_CMODE0], cm1 = g.bp[BP_CMODE1], z = g.bp[BP_ZMODE];
    if ((g.bp[BP_PE_CONTROL] & 7) != 1) return;                     // no alpha in the EFB
    if (!(cm & 1) || (cm >> 11) & 1 || !((cm >> 3) & 1)) return;    // not blended, or no colour
    if (((cm >> 8) & 7) != 6 || ((cm >> 5) & 7) != 7) return;      // not DSTALPHA / INVDSTALPHA
    if (!((cm1 >> 8) & 1) || (cm1 & 0xFF)) return;                  // the alpha not set to 0
    if ((z & 1) && ((z >> 1) & 7) == 6) return;                      // GEQUAL: the shadow volumes' back faces
    if (g_glc.cmask[3]) {
        g_glc.cmask[3] = GL_FALSE;
        glColorMask(g_glc.cmask[0], g_glc.cmask[1], g_glc.cmask[2], GL_FALSE);
    }
    s_tabWaterAlpha = s_tabWaterPass = true;
}

static GLuint efbReadFbo(bool depth);

// Each eye's tabletop mask for the display copy's rect (EFB pixels, scaled).
static void tableMask(int x, int y, int w, int h) {
    if (!s_tabMaskProg) {
        s_tabMaskProg = compileProgram(kPostVs, kTabMaskFs);
        glUseProgram(s_tabMaskProg);
        glUniform1i(glGetUniformLocation(s_tabMaskProg, "u_depth"), 0);
        s_tabMaskURect = glGetUniformLocation(s_tabMaskProg, "u_rect");
        s_tabMaskUInv = glGetUniformLocation(s_tabMaskProg, "u_inv");
        s_tabMaskUFade = glGetUniformLocation(s_tabMaskProg, "u_fade");
        s_tabMaskUHalf = glGetUniformLocation(s_tabMaskProg, "u_half");
        s_tabMaskUSphere = glGetUniformLocation(s_tabMaskProg, "u_sphere");
        s_tabMaskUOver = glGetUniformLocation(s_tabMaskProg, "u_over");
        glUniform1i(glGetUniformLocation(s_tabMaskProg, "u_color"), 1);
        glGenTextures(2, s_tabMask);
    }
    if (s_tabMaskW != w || s_tabMaskH != h) {
        for (GLuint t : s_tabMask) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8, w, h, 0, GL_RG, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
        s_tabMaskW = w;
        s_tabMaskH = h;
    }
    const float pw = float(int(float(s_efbW) * s_scale + 0.5f)), ph = float(int(float(EFB_H) * s_scale + 0.5f));
    efbReadFbo(true);  // with MSAA: s_efbColor/s_efbDepth hold the current EFB (its depth too)
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(s_tabMaskProg);
    glUniform4f(s_tabMaskURect, float(x) / pw, float(y) / ph, float(w) / pw, float(h) / ph);
    // the translucent draws' alpha only when the game left the EFB's alpha to them
    glUniform1i(s_tabMaskUOver, (g.bp[BP_PE_CONTROL] & 7) != 1 || s_tabWaterAlpha);
    s_tabWaterAlpha = false;
    memcpy(s_tabMaskBg, s_tabBg, sizeof s_tabBg);
    glActiveTexture(GL_TEXTURE1);
    glBindSampler(1, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindSampler(0, 0);
    glBindVertexArray(s_copyVao);
    glViewport(0, 0, w, h);
    for (int eye = 0; eye < 2; eye++) {
        float inv[16], fade[2];
        bool sphere = false;
        vrTableMask(eye, inv, fade, &sphere);
        glUniformMatrix4fv(s_tabMaskUInv, 1, GL_FALSE, inv);
        glUniform2f(s_tabMaskUFade, fade[0], fade[1]);
        glUniform1i(s_tabMaskUSphere, vrMaskShape());
        glUniform3f(s_tabMaskUHalf, pw / float(s_efbTexW), eye ? float(s_eyeX) / float(s_efbTexW) : 0.0f,
                    ph / float(s_efbTexH));
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, eye && !s_eyeX ? s_efbColorR : s_efbColor);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, eye && !s_eyeX ? s_efbDepthR : s_efbDepth);
        glBindFramebuffer(GL_FRAMEBUFFER, s_tmpFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_tabMask[eye], 0);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    glBindVertexArray(s_vao);
    glcInvalidate();  // blending, depth and scissor were set here behind the state cache
}

unsigned vrTableMaskTexture(int eye, float bg[3]) {
    memcpy(bg, s_tabMaskBg, sizeof s_tabMaskBg);
    return s_tabMaskW ? s_tabMask[eye ? 1 : 0] : 0;
}

// ------------------------------------------------------------------ the eyes' depth (reprojection)
// At a diorama frame's display copy, the EFB's depth over the copy's rect (the
// eye's whole picture: the XFB is that rect, and the picture the XFB
// stretched) into gx_reproj's encoding (gx_internal.h eyeDepthRequest). The
// world's draws have each eye's own GL projection (gx_vr), so the depth is
// that projection's: distance = 2nf / ((f + n) - z_ndc (f - n)).
static const char* kEyeDepthFs =
#ifdef SMS_GLES
    "#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n"
#else
    "#version 330 core\n"
#endif
    "uniform sampler2D u_depth;\nuniform sampler2D u_mask;\nuniform int u_masked;\n"
    "uniform vec4 u_rect;  // the eye's rect in the EFB texture (0..1)\n"
    "uniform vec3 u_out;   // the eye's first column, its width and height (pixels of the target)\n"
    "uniform vec3 u_nf;    // near, far, the encoding's reference distance\n"
    "layout(location = 0) out vec4 o_color;\n"
    "void main() {\n"
    "  vec2 p = (gl_FragCoord.xy - vec2(u_out.x, 0.0)) / u_out.yz;\n"
    "  float d = texture(u_depth, u_rect.xy + p * u_rect.zw).r;\n"
    "  float v = 0.0;\n"
    "  if (d < 0.999999) {\n"
    "    float z = d * 2.0 - 1.0;\n"
    "    float dist = 2.0 * u_nf.x * u_nf.y / ((u_nf.y + u_nf.x) - z * (u_nf.y - u_nf.x));\n"
    "    v = clamp(u_nf.z / max(dist, 1e-6), 0.0, 1.0);\n"
    "  }\n"
    // outside the tabletop's mask (transparent: the room) nothing is drawn: infinitely far
    "  if (u_masked != 0 && texture(u_mask, p).r < 0.5 / 255.0) v = 0.0;\n"
    "  float q = floor(v * 65535.0 + 0.5);\n"
    "  o_color = vec4(floor(q / 256.0) / 255.0, mod(q, 256.0) / 255.0, 0.0, v > 0.0 ? 1.0 : 0.0);\n"
    "}\n";

static struct {
    bool on = false;
    int w = 0, h = 0;              // an eye's size (both side by side)
    float nearZ = 0.05f, farZ = 2000.0f, ref = 0.05f;
    GLuint prog = 0, tex = 0, fbo = 0;
    int texW = 0, texH = 0;
    GLint uRect = -1, uOut = -1, uNf = -1, uMasked = -1;
    bool fresh = false;            // written since eyeDepthTake
} s_eyeDepth;

void eyeDepthRequest(bool on, int w, int h, float nearZ, float farZ, float ref) {
    s_eyeDepth.on = on && w > 0 && h > 0;
    s_eyeDepth.w = w;
    s_eyeDepth.h = h;
    s_eyeDepth.nearZ = nearZ;
    s_eyeDepth.farZ = farZ;
    s_eyeDepth.ref = ref;
}

unsigned eyeDepthTake(bool* fresh) {
    *fresh = s_eyeDepth.fresh;
    s_eyeDepth.fresh = false;
    return s_eyeDepth.tex;
}

// x, y, w, h: the display copy's rect (EFB pixels, scaled)
static void eyeDepth(int x, int y, int w, int h) {
    auto& e = s_eyeDepth;
    if (!e.on || w <= 0 || h <= 0) return;
    if (!e.prog) {
        e.prog = compileProgram(kPostVs, kEyeDepthFs);
        glUseProgram(e.prog);
        glUniform1i(glGetUniformLocation(e.prog, "u_depth"), 0);
        glUniform1i(glGetUniformLocation(e.prog, "u_mask"), 1);
        e.uRect = glGetUniformLocation(e.prog, "u_rect");
        e.uOut = glGetUniformLocation(e.prog, "u_out");
        e.uNf = glGetUniformLocation(e.prog, "u_nf");
        e.uMasked = glGetUniformLocation(e.prog, "u_masked");
        glGenFramebuffers(1, &e.fbo);
    }
    if (e.texW != 2 * e.w || e.texH != e.h) {
        if (e.tex) {
            glcForgetTexture(e.tex);
            glDeleteTextures(1, &e.tex);
        }
        glGenTextures(1, &e.tex);
        glBindTexture(GL_TEXTURE_2D, e.tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2 * e.w, e.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindFramebuffer(GL_FRAMEBUFFER, e.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, e.tex, 0);
        e.texW = 2 * e.w;
        e.texH = e.h;
        logmsg("reprojection: the eyes' depth %dx%d", e.texW, e.texH);
    }
    efbReadFbo(true);  // with MSAA: s_efbDepth holds the current EFB's depth
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBindFramebuffer(GL_FRAMEBUFFER, e.fbo);
    glUseProgram(e.prog);
    glUniform3f(e.uNf, e.nearZ, e.farZ, e.ref);
    glBindVertexArray(s_copyVao);
    const bool masked = vrTable() && s_tabMaskW > 0;
    glUniform1i(e.uMasked, masked ? 1 : 0);
    for (int eye = 0; eye < 2; eye++) {
        const float x0 = float(x + (eye ? s_eyeX : 0));
        glUniform4f(e.uRect, x0 / float(s_efbTexW), float(y) / float(s_efbTexH), float(w) / float(s_efbTexW),
                    float(h) / float(s_efbTexH));
        glUniform3f(e.uOut, float(eye * e.w), float(e.w), float(e.h));
        glActiveTexture(GL_TEXTURE1);
        glBindSampler(1, 0);
        glBindTexture(GL_TEXTURE_2D, masked ? s_tabMask[eye] : 0);
        glActiveTexture(GL_TEXTURE0);
        glBindSampler(0, 0);
        glBindTexture(GL_TEXTURE_2D, eye && !s_eyeX ? s_efbDepthR : s_efbDepth);
        glViewport(eye * e.w, 0, e.w, e.h);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    glBindVertexArray(s_vao);
    glcInvalidate();
    e.fresh = true;
}

float renderScaleMax() { return s_scaleMax; }

void setRenderScale(float scale) {
    if (!s_ready) return;
    scale = std::max(0.25f * s_scaleMax, std::min(scale, s_scaleMax));
    if (scale == s_scale) return;
    flushBatch();
    s_scale = scale;
    glcInvalidate();  // the viewport and scissor follow it at the next draw
    const int W = int(float(s_efbW) * s_scale + 0.5f), H = int(float(EFB_H) * s_scale + 0.5f);
    logmsg("GX: internal resolution %dx%d (scale %.2f of %.2f)", W, H, s_scale, s_scaleMax);
}

static void postInit() {
    if (const char* e = getenv("SMS_FXAA")) s_post.fxaa = atoi(e) != 0;
    if (const char* e = getenv("SMS_PRESENT_FILTER"))
        s_post.filter = !strcmp(e, "nearest") ? 1 : !strcmp(e, "sharp") ? 2 : 0;
    if (const char* e = getenv("SMS_SHARPEN")) s_post.sharpen = std::max(0.0f, std::min(1.0f, float(atof(e)) / 100.0f));
    if (const char* e = getenv("SMS_GAMMA")) {
        float v = float(atof(e));
        if (v >= 0.3f && v <= 3.0f) s_post.gamma = v;
    }
    if (const char* e = getenv("SMS_ASPECT")) s_post.aspect = !strcmp(e, "stretch") ? 1 : !strcmp(e, "integer") ? 2 : 0;
    s_fxaaProg = compileProgram(kPostVs, kFxaaFs);
    glUseProgram(s_fxaaProg);
    glUniform1i(glGetUniformLocation(s_fxaaProg, "u_tex"), 0);
    s_fxaaURcp = glGetUniformLocation(s_fxaaProg, "u_rcp");
    s_fxaaUFlip = glGetUniformLocation(s_fxaaProg, "u_flip");
    s_scaleProg = compileProgram(kPostVs, kScaleFs);
    glUseProgram(s_scaleProg);
    glUniform1i(glGetUniformLocation(s_scaleProg, "u_tex"), 0);
    s_scaleUSrc = glGetUniformLocation(s_scaleProg, "u_src");
    s_scaleUDst = glGetUniformLocation(s_scaleProg, "u_dst");
    s_scaleUFilter = glGetUniformLocation(s_scaleProg, "u_filter");
    s_scaleUSharpen = glGetUniformLocation(s_scaleProg, "u_sharpen");
    s_scaleUGamma = glGetUniformLocation(s_scaleProg, "u_gamma");
    s_scaleUFlip = glGetUniformLocation(s_scaleProg, "u_flip");
    static const char* const kFilters[] = {"bilinear", "nearest", "sharp"};
    static const char* const kAspects[] = {"keep", "stretch", "integer"};
    logmsg("post-processing: FXAA %s, scaler %s, sharpen %d%%, brightness %.2f, aspect %s", s_post.fxaa ? "on" : "off",
           kFilters[s_post.filter], int(s_post.sharpen * 100.0f + 0.5f), double(s_post.gamma), kAspects[s_post.aspect]);
}

// Draws `tex` (w x h, row 0 at the top) into the viewport (ox, oy, vw, vh) of
// the present framebuffer (g_presentFbo), through FXAA when it is on.
static void postPresent(GLuint tex, int w, int h, int ox, int oy, int vw, int vh) {
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
#ifndef SMS_GLES
    glDisable(GL_COLOR_LOGIC_OP);
    glDisable(GL_CLIP_DISTANCE0);
    glDisable(GL_CLIP_DISTANCE0 + 1);
#endif
    glDisable(GL_SCISSOR_TEST);
    glBindSampler(0, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindVertexArray(s_copyVao);
    if (s_post.fxaa) {
        if (!s_postTex || s_postW != w || s_postH != h) {
            if (!s_postTex) glGenTextures(1, &s_postTex);
            glBindTexture(GL_TEXTURE_2D, s_postTex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            if (!s_postFbo) glGenFramebuffers(1, &s_postFbo);
            glBindFramebuffer(GL_FRAMEBUFFER, s_postFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_postTex, 0);
            s_postW = w;
            s_postH = h;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, s_postFbo);
        glViewport(0, 0, w, h);
        glUseProgram(s_fxaaProg);
        glUniform2f(s_fxaaURcp, 1.0f / float(w), 1.0f / float(h));
        glUniform1i(s_fxaaUFlip, 0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        tex = s_postTex;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, g_presentFbo);
    glViewport(ox, oy, vw, vh);
    glUseProgram(s_scaleProg);
    glUniform2f(s_scaleUSrc, float(w), float(h));
    glUniform2f(s_scaleUDst, float(vw), float(vh));
    glUniform1i(s_scaleUFilter, s_post.filter);
    glUniform1f(s_scaleUSharpen, s_post.sharpen);
    glUniform1f(s_scaleUGamma, s_post.gamma);
    glUniform1i(s_scaleUFlip, 1);  // XFB row 0 is the top; the window's row 0 is its bottom
    glBindTexture(GL_TEXTURE_2D, tex);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(s_vao);
}

void rendererInit(int efbScale) {
#if defined(__aarch64__) || defined(__arm__)
    s_scale = 0.75f;
#else
    s_scale = efbScale < 1 ? 1.0f : float(efbScale);
#endif
    if (const char* e = getenv("SMS_RENDER_SCALE")) {
        float f = (float)atof(e);
        if (f >= 0.2f && f <= 8.0f) s_scale = f;
    } else if (const char* e = getenv("SMS_GX_SCALE")) {
        float f = (float)atof(e);
        if (f >= 0.2f && f <= 8.0f) s_scale = f;
    }
#ifdef SMS_GX_HAVE_XR
    {  // stereoscopic 3D (on unless SMS_VR_STEREO=0) draws each frame twice, at SMS_VR_STEREO_RES of the resolution
        const char* xr = getenv("SMS_XR");
        const char* st = getenv("SMS_VR_STEREO");
        s_stereoReady = !(xr && !strcmp(xr, "0")) && !(st && !strcmp(st, "0"));
        if (s_stereoReady) {
            float r = 0.8f;
            if (const char* e = getenv("SMS_VR_STEREO_RES")) r = (float)atof(e);
            if (r >= 0.3f && r <= 1.0f) s_scale *= r;
        }
    }
#endif
    g_gxStats = g_gxStats || statsEnv();  // settings.txt is read after static initialisation
    const char* renderer = (const char*)glGetString(GL_RENDERER);
    logmsg("OpenGL %s, renderer %s (%s)", (const char*)glGetString(GL_VERSION), renderer,
           (const char*)glGetString(GL_VENDOR));
    if (renderer && (strstr(renderer, "llvmpipe") || strstr(renderer, "softpipe") || strstr(renderer, "Software")))
        logmsg("WARNING: %s renders on the CPU and cannot keep the game at full speed. On Linux the 32-bit build "
               "gets a GPU driver only if its 32-bit GL libraries are installed; the 64-bit build "
               "(SMS_ARCH=64 ./build.sh) uses the system's driver.", renderer);
    s_efbW = s_wide > 1.0f ? (int(float(EFB_W) * s_wide + 1.0f) & ~1) : EFB_W;
    if (const char* e = getenv("SMS_WIDESCREEN_HUD")) s_hudEdges = s_efbW != EFB_W && !strcmp(e, "edges");
    s_ox = (s_efbW - EFB_W) / 2;
    if (s_efbW != EFB_W) logmsg("widescreen: EFB %dx%d", s_efbW, EFB_H);
    // Storage, viewport and normalized EFB-copy coordinates must agree.
    // Rounding storage down to even pixels makes repeated copies drift.
    int W = int(float(s_efbW) * s_scale + 0.5f), H = int(float(EFB_H) * s_scale + 0.5f);
    logmsg("GX: internal EFB resolution %dx%d (scale %.2f)", W, H, s_scale);
    s_scaleMax = s_scale;
    s_efbTexH = H;
    if (s_stereoReady) {
        const char* split = getenv("SMS_VR_STEREO_SPLIT");
        GLint maxSize = 0;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxSize);
        if (!(split && atoi(split) > 0) && 2 * W <= maxSize) s_eyeX = W;
    }
    s_efbTexW = W + s_eyeX;
    glGenTextures(1, &s_efbColor);
    glBindTexture(GL_TEXTURE_2D, s_efbColor);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, s_efbTexW, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenTextures(1, &s_efbDepth);
    glBindTexture(GL_TEXTURE_2D, s_efbDepth);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, s_efbTexW, H, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    if (const char* e = getenv("SMS_MSAA")) s_msaa = atoi(e);
    if (s_stereoReady && s_msaa > 1) {
        logmsg("stereoscopic 3D: MSAA off");
        s_msaa = 0;
    }
    if (s_msaa > 1) {
        GLint maxSamples = 0;
        glGetIntegerv(GL_MAX_SAMPLES, &maxSamples);
        s_msaa = std::min(s_msaa, int(maxSamples));
    }
    if (s_msaa < 2) s_msaa = 0;
    glGenFramebuffers(1, &s_efbFbo);
    if (s_msaa) {
        glGenRenderbuffers(1, &s_efbMsColor);
        glBindRenderbuffer(GL_RENDERBUFFER, s_efbMsColor);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, s_msaa, GL_RGBA8, W, H);
        glGenRenderbuffers(1, &s_efbMsDepth);
        glBindRenderbuffer(GL_RENDERBUFFER, s_efbMsDepth);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, s_msaa, GL_DEPTH_COMPONENT24, W, H);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        glGenFramebuffers(1, &s_efbResolveFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbResolveFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_efbColor, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, s_efbDepth, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) logmsg("EFB resolve framebuffer incomplete");
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s_efbMsColor);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, s_efbMsDepth);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
            logmsg("anti-aliasing: %dx MSAA", s_msaa);
        } else {  // fall back to the plain EFB
            logmsg("anti-aliasing: %dx MSAA framebuffer incomplete, MSAA off", s_msaa);
            s_msaa = 0;
        }
    }
    if (!s_msaa) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_efbColor, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, s_efbDepth, 0);
    }
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) logmsg("EFB framebuffer incomplete");
    if (s_stereoReady && s_eyeX) {  // the right eye's EFB: the right half of s_efbFbo
        logmsg("stereoscopic 3D: ready (both eyes in one EFB, %dx%d)", s_efbTexW, H);
    } else if (s_stereoReady) {  // the right eye's EFB
        glGenTextures(1, &s_efbColorR);
        glBindTexture(GL_TEXTURE_2D, s_efbColorR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glGenTextures(1, &s_efbDepthR);
        glBindTexture(GL_TEXTURE_2D, s_efbDepthR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, W, H, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glGenFramebuffers(1, &s_efbFboR);
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFboR);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_efbColorR, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, s_efbDepthR, 0);
        s_stereoReady = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        logmsg("stereoscopic 3D: %s", s_stereoReady ? "ready" : "right eye framebuffer incomplete, off");
    }
    if (s_stereoReady) {
        // immersive VR's HUD target, cleared to transparent, and its last frame
        s_hudW = W;
        s_hudH = H;
        GLuint* texs[3] = {&s_hudTex, &s_hudTexW, &s_hudPic};
        for (GLuint* t : texs) {
            glGenTextures(1, t);
            glBindTexture(GL_TEXTURE_2D, *t);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
        GLuint* depths[2] = {&s_hudDepth, &s_hudDepthW};
        GLuint* fbos[2] = {&s_hudFbo, &s_hudFboW};
        GLuint colors[2] = {s_hudTex, s_hudTexW};
        for (int i = 0; i < 2; i++) {  // over black, over white
            glGenRenderbuffers(1, depths[i]);
            glBindRenderbuffer(GL_RENDERBUFFER, *depths[i]);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, W, H);
            glGenFramebuffers(1, fbos[i]);
            glBindFramebuffer(GL_FRAMEBUFFER, *fbos[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colors[i], 0);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, *depths[i]);
            glClearColor(float(i), float(i), float(i), float(i));
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        }
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        glGenFramebuffers(1, &s_hudPicFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, s_hudPicFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_hudPic, 0);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        s_hudKeyProg = compileProgram(kPostVs, kHudKeyFs);
        glUseProgram(s_hudKeyProg);
        glUniform1i(glGetUniformLocation(s_hudKeyProg, "u_b"), 0);
        glUniform1i(glGetUniformLocation(s_hudKeyProg, "u_w"), 1);
        glUniform1i(glGetUniformLocation(s_hudKeyProg, "u_v"), 2);
        s_hudVeilProg = compileProgram(kPostVs, kHudVeilFs);
        glUseProgram(s_hudVeilProg);
        glUniform1i(glGetUniformLocation(s_hudVeilProg, "u_b"), 0);
        glUniform1i(glGetUniformLocation(s_hudVeilProg, "u_w"), 1);
        glGenTextures(1, &s_hudVeilTex);
        glBindTexture(GL_TEXTURE_2D, s_hudVeilTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glGenFramebuffers(1, &s_hudVeilFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, s_hudVeilFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_hudVeilTex, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, s_hudPicFbo);
        glClearColor(0, 0, 0, 1);
        glClearDepth(1.0);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    }
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glGenFramebuffers(1, &s_tmpFbo);

    glcInvalidate();
    glGenVertexArrays(1, &s_vao);
    glcBindVertexArray(s_vao);
#if defined(__aarch64__) || defined(__arm__)
    s_stream.init(32u << 20);
#else
    s_stream.init(128u << 20);
#endif
    // Values of the attributes a packed format leaves out (see vaoForFormat):
    // the same defaults the loader used to write into every vertex.
    glVertexAttrib4f(1, 0.0f, 0.0f, 1.0f, 1.0f);  // normal
    glVertexAttrib4f(2, 0.0f, 0.0f, 0.0f, 1.0f);  // binormal
    glVertexAttrib4f(3, 0.0f, 0.0f, 0.0f, 1.0f);  // tangent
    glVertexAttrib4f(4, 1.0f, 1.0f, 1.0f, 1.0f);  // colour 0
    glVertexAttrib4f(5, 1.0f, 1.0f, 1.0f, 1.0f);  // colour 1
    for (GLuint i = 6; i < 14; i++) glVertexAttrib4f(i, 0.0f, 0.0f, 0.0f, 1.0f);  // texcoords

    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &s_uboAlign);
    if (s_uboAlign < 16) s_uboAlign = 16;

    s_copyProg = compileProgram(kCopyVs, kCopyFs);
    glUseProgram(s_copyProg);
    glUniform1i(glGetUniformLocation(s_copyProg, "u_color"), 0);
    glUniform1i(glGetUniformLocation(s_copyProg, "u_depth"), 1);
    s_copyUMode = glGetUniformLocation(s_copyProg, "u_mode");
    s_copyURect = glGetUniformLocation(s_copyProg, "u_rect");
    s_copyUAlphaOne = glGetUniformLocation(s_copyProg, "u_alphaOne");
    glGenVertexArrays(1, &s_copyVao);
    postInit();
    shaderInit();
    glcInvalidate();
    s_ready = true;
}

// ------------------------------------------------------------------ batching
void onStateChange() {
    if (s_bidx.size) flushBatch();
}

uint8_t* primitiveBegin(uint8_t op, uint32_t n, uint32_t fmt, uint32_t stride) {
    PrimClass cls = op >= 0xB8 ? PRIM_POINTS : op >= 0xA8 ? PRIM_LINES : PRIM_TRIS;
    if (s_bcount && (cls != s_bclass || fmt != s_bfmt)) flushBatch();
    s_bclass = cls;
    s_bfmt = fmt;
    s_bstride = stride;
    s_bdata.size = size_t(s_bcount) * stride;
    return s_bdata.reserve(size_t(n) * stride);
}

void primitiveEnd(uint8_t op, uint32_t n) {
    if (!s_ready || n == 0) return;
    uint32_t base = s_bcount;
    s_bcount += n;
    s_bdata.size = size_t(s_bcount) * s_bstride;
    uint32_t* w = s_bidx.reserve(size_t(n) * 3);  // no primitive makes more than 3 per vertex
    uint32_t* const w0 = w;
    auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
        w[0] = base + a;
        w[1] = base + b;
        w[2] = base + c;
        w += 3;
    };
    switch (op & 0xF8) {
    case 0x80:
    case 0x88:  // quads
        for (uint32_t i = 0; i + 3 < n; i += 4) {
            tri(i, i + 1, i + 2);
            tri(i, i + 2, i + 3);
        }
        break;
    case 0x90:
        for (uint32_t i = 0; i + 2 < n; i += 3) tri(i, i + 1, i + 2);
        break;
    case 0x98:
        for (uint32_t i = 2; i < n; i++) {
            if (i & 1) tri(i - 1, i - 2, i);
            else tri(i - 2, i - 1, i);
        }
        break;
    case 0xA0:
        for (uint32_t i = 2; i < n; i++) tri(0, i - 1, i);
        break;
    case 0xA8:
        for (uint32_t i = 0; i + 1 < n; i += 2) {
            *w++ = base + i;
            *w++ = base + i + 1;
        }
        break;
    case 0xB0:
        for (uint32_t i = 1; i < n; i++) {
            *w++ = base + i - 1;
            *w++ = base + i;
        }
        break;
    default:
        for (uint32_t i = 0; i < n; i++) *w++ = base + i;
        break;
    }
    s_bidx.size += size_t(w - w0);
    s_stats.vertices += n;
}

static inline int sext11(uint32_t v) { return int32_t(v << 21) >> 21; }
static inline float xff(uint32_t r) {
    float f;
    memcpy(&f, &g.xfReg[r], 4);
    return f;
}

GlCache g_glc;

void glcInvalidate() {
    // raw paths sample with the textures' own parameters: drop the samplers
    for (int u = 0; u < 8; u++)
        if (g_glc.sampler[u] != 0 && g_glc.sampler[u] != ~0u) glBindSampler(GLuint(u), 0);
    memset(&g_glc, 0xFF, sizeof(g_glc));  // ~0 names/enums, -1 flags, NaN floats
}

void glcForgetTexture(GLuint tex) {
    for (int u = 0; u < 8; u++)
        if (g_glc.tex[u] == tex) g_glc.tex[u] = ~0u;
}

static void applyGlState() {
    GlCache& c = g_glc;
    int W = int(float(s_efbW) * s_scale + 0.5f), H = int(float(EFB_H) * s_scale + 0.5f);
    if (c.fbo != s_efbFbo) {
        c.fbo = s_efbFbo;
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    }
    if (c.vp[0] != 0 || c.vp[1] != 0 || c.vp[2] != W || c.vp[3] != H) {
        c.vp[0] = c.vp[1] = 0;
        c.vp[2] = W;
        c.vp[3] = H;
        glViewport(0, 0, W, H);
    }

    // scissor (registers hold coordinates + 342)
    uint32_t tl = g.bp[BP_SCISSOR_TL], br = g.bp[BP_SCISSOR_BR];
    int top = int(tl & 0x7FF) - 342, left = int((tl >> 12) & 0x7FF) - 342;
    int bottom = int(br & 0x7FF) - 342, right = int((br >> 12) & 0x7FF) - 342;
    int sw = right - left + 1, sh = bottom - top + 1;
    if (sw < 0) sw = 0;
    if (sh < 0) sh = 0;
    glcCap(GL_SCISSOR_TEST, c.scissor, true);
    if (s_efbW != EFB_W) {  // into the draw's widescreen mapping; the whole width stays whole
        if (left <= 0 && left + sw >= EFB_W) {
            left = 0;
            sw = s_efbW;
        } else {
            int l = int(floorf(float(left) * s_xmap.a + s_xmap.b)), r = int(ceilf(float(left + sw) * s_xmap.a + s_xmap.b));
            left = l;
            sw = r - l;
        }
    }
    GLint sc[4] = {
        int(float(left) * s_scale + 0.5f),
        int(float(top) * s_scale + 0.5f),
        int(float(sw) * s_scale + 0.5f),
        int(float(sh) * s_scale + 0.5f)
    };
    if (s_eyeX) {  // the left eye's half only (the right eye's draw moves it over by s_eyeX)
        if (sc[0] < 0) {
            sc[2] += sc[0];
            sc[0] = 0;
        }
        sc[2] = std::max(0, std::min(sc[2], s_eyeX - sc[0]));
    }
    if (memcmp(sc, c.sc, sizeof sc) != 0) {
        memcpy(c.sc, sc, sizeof sc);
        glScissor(sc[0], sc[1], sc[2], sc[3]);
    }

    // culling: GX front faces are clockwise on screen, which is counter-clockwise
    // in this framebuffer's (y-down) window coordinates
    uint32_t cull = (g.bp[BP_GENMODE] >> 14) & 3;
    if (c.frontFace != GL_CCW) {
        c.frontFace = GL_CCW;
        glFrontFace(GL_CCW);
    }
    if (cull == 0 || s_bclass != PRIM_TRIS) glcCap(GL_CULL_FACE, c.cull, false);
    else {
        glcCap(GL_CULL_FACE, c.cull, true);
        GLenum cf = cull == 1 ? GL_BACK : cull == 2 ? GL_FRONT : GL_FRONT_AND_BACK;
        if (c.cullFace != cf) {
            c.cullFace = cf;
            glCullFace(cf);
        }
    }

    static const GLenum cmp[8] = {GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL, GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS};
    uint32_t z = g.bp[BP_ZMODE];
    GLboolean dmask = GL_FALSE;
    if (z & 1) {
        glcCap(GL_DEPTH_TEST, c.depth, true);
        GLenum df = cmp[(z >> 1) & 7];
        if (c.depthFunc != df) {
            c.depthFunc = df;
            glDepthFunc(df);
        }
        dmask = (z >> 4) & 1 ? GL_TRUE : GL_FALSE;
    } else {
        glcCap(GL_DEPTH_TEST, c.depth, false);
    }
    if (c.depthMask != dmask) {
        c.depthMask = dmask;
        glDepthMask(dmask);
    }

    uint32_t pix = g.bp[BP_PE_CONTROL] & 7;
    bool hasAlpha = pix == 1;  // GX_PF_RGBA6_Z24
    uint32_t cm = g.bp[BP_CMODE0], cm1 = g.bp[BP_CMODE1];
    bool colorUpd = (cm >> 3) & 1, alphaUpd = ((cm >> 4) & 1) && hasAlpha;
    GLboolean mask[4] = {GLboolean(colorUpd), GLboolean(colorUpd), GLboolean(colorUpd),
                         GLboolean(alphaUpd || ((cm1 >> 8) & 1 && hasAlpha))};
    if (memcmp(mask, c.cmask, sizeof mask) != 0) {
        memcpy(c.cmask, mask, sizeof mask);
        glColorMask(mask[0], mask[1], mask[2], mask[3]);
    }

    static const GLenum srcF[8] = {GL_ZERO, GL_ONE, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR,
                                   GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA};
    static const GLenum dstF[8] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR,
                                   GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA};
    auto noDstAlpha = [&](GLenum f) {
        if (hasAlpha) return f;
        return f == GL_DST_ALPHA ? GLenum(GL_ONE) : f == GL_ONE_MINUS_DST_ALPHA ? GLenum(GL_ZERO) : f;
    };
    auto blendEq = [&](GLenum rgb, GLenum a) {
        if (c.beq[0] != rgb || c.beq[1] != a) {
            c.beq[0] = rgb;
            c.beq[1] = a;
            glBlendEquationSeparate(rgb, a);
        }
    };
    auto blendFunc = [&](GLenum s0, GLenum d0, GLenum s1, GLenum d1) {
        if (c.bf[0] != s0 || c.bf[1] != d0 || c.bf[2] != s1 || c.bf[3] != d1) {
            c.bf[0] = s0;
            c.bf[1] = d0;
            c.bf[2] = s1;
            c.bf[3] = d1;
            glBlendFuncSeparate(s0, d0, s1, d1);
        }
    };
    bool dstAlpha = ((cm1 >> 8) & 1) != 0;
    GLenum aSrc = GL_ONE, aDst = GL_ZERO;
    if (dstAlpha) {
        float bc = float(cm1 & 0xFF) / 255.0f;
        if (!(c.blendColor[3] == bc) || !(c.blendColor[0] == 0.0f)) {
            c.blendColor[0] = c.blendColor[1] = c.blendColor[2] = 0.0f;
            c.blendColor[3] = bc;
            glBlendColor(0, 0, 0, bc);
        }
        aSrc = GL_CONSTANT_ALPHA;
        aDst = GL_ZERO;
    }
    if (cm & 1) {
        glcCap(GL_COLOR_LOGIC_OP, c.logic, false);
        glcCap(GL_BLEND, c.blend, true);
        if ((cm >> 11) & 1) {
            blendEq(GL_FUNC_REVERSE_SUBTRACT, dstAlpha ? GL_FUNC_ADD : GL_FUNC_REVERSE_SUBTRACT);
            blendFunc(GL_ONE, GL_ONE, dstAlpha ? aSrc : GL_ONE, dstAlpha ? aDst : GL_ONE);
        } else {
            GLenum s = noDstAlpha(srcF[(cm >> 8) & 7]), d = noDstAlpha(dstF[(cm >> 5) & 7]);
            blendEq(GL_FUNC_ADD, GL_FUNC_ADD);
            blendFunc(s, d, dstAlpha ? aSrc : s, dstAlpha ? aDst : d);
        }
    } else if ((cm >> 1) & 1) {
#ifdef SMS_GLES
        glcCap(GL_BLEND, c.blend, false);
#else
        static const GLenum lop[16] = {GL_CLEAR, GL_AND, GL_AND_REVERSE, GL_COPY, GL_AND_INVERTED, GL_NOOP,
                                       GL_XOR, GL_OR, GL_NOR, GL_EQUIV, GL_INVERT, GL_OR_REVERSE,
                                       GL_COPY_INVERTED, GL_OR_INVERTED, GL_NAND, GL_SET};
        glcCap(GL_BLEND, c.blend, false);
        glcCap(GL_COLOR_LOGIC_OP, c.logic, true);
        GLenum op = lop[(cm >> 12) & 15];
        if (c.logicOp != op) {
            c.logicOp = op;
            glLogicOp(op);
        }
#endif
    } else if (dstAlpha) {
        glcCap(GL_COLOR_LOGIC_OP, c.logic, false);
        glcCap(GL_BLEND, c.blend, true);
        blendEq(GL_FUNC_ADD, GL_FUNC_ADD);
        blendFunc(GL_ONE, GL_ZERO, aSrc, aDst);
    } else {
        glcCap(GL_COLOR_LOGIC_OP, c.logic, false);
        glcCap(GL_BLEND, c.blend, false);
    }

    bool clipOn = g.xfReg[0x05] == 0;
    glcCap(GL_CLIP_DISTANCE0, c.clip0, clipOn);
    glcCap(GL_CLIP_DISTANCE0 + 1, c.clip1, clipOn);
    uint32_t lp = g.bp[BP_LPSIZE];
    float pt = float((lp >> 8) & 0xFF) / 6.0f * float(s_scale);
    if (pt < 1.0f) pt = 1.0f;
    if (!(c.pointSize == pt)) {
        c.pointSize = pt;
        glPointSize(pt);
    }
    if (!(c.lineWidth == 1.0f)) {
        c.lineWidth = 1.0f;
        glLineWidth(1.0f);
    }
}

static void uploadUniforms(const ShaderProgram* sp, float texW[8], float texH[8]) {
    UniformCache& uc = sp->uc;
    // uploads `value` (same size as the cached copy) only when it changed
#define UNI(loc, field, value, call)                                               \
    if (!uc.init || memcmp(uc.field, value, sizeof uc.field) != 0) {                \
        memcpy(uc.field, value, sizeof uc.field);                                   \
        if (sp->loc >= 0) call;                                                     \
    }
    GLint iv[16];
    for (int i = 0; i < 4; i++) {
        uint32_t ra = g.bp[BP_TEV_REG + 2 * i], bg = g.bp[BP_TEV_REG + 2 * i + 1];
        iv[4 * i + 0] = sext11(ra & 0x7FF);
        iv[4 * i + 1] = sext11((bg >> 12) & 0x7FF);
        iv[4 * i + 2] = sext11(bg & 0x7FF);
        iv[4 * i + 3] = sext11((ra >> 12) & 0x7FF);
    }
    UNI(uTevReg, tevreg, iv, glUniform4iv(sp->uTevReg, 4, iv));
    for (int i = 0; i < 4; i++) {
        uint32_t ra = g.kreg[2 * i], bg = g.kreg[2 * i + 1];
        iv[4 * i + 0] = int(ra & 0xFF);
        iv[4 * i + 1] = int((bg >> 12) & 0xFF);
        iv[4 * i + 2] = int(bg & 0xFF);
        iv[4 * i + 3] = int((ra >> 12) & 0xFF);
    }
    UNI(uKonst, konst, iv, glUniform4iv(sp->uKonst, 4, iv));

    // manual texcoord scaling: coordinates are in units of the given size
    float ts[16];
    for (int c = 0; c < 8; c++) ts[2 * c] = ts[2 * c + 1] = 1.0f;
    uint32_t nst = ((g.bp[BP_GENMODE] >> 10) & 15) + 1;
    for (uint32_t s = 0; s < nst; s++) {
        uint32_t ord = (g.bp[BP_TREF + (s >> 1)] >> ((s & 1) * 12)) & 0x3FF;
        uint32_t map = ord & 7, coord = (ord >> 3) & 7;
        if (g.tcManual[coord] && texW[map] > 0) {
            ts[2 * coord] = float((g.bp[BP_SU_SSIZE + 2 * coord] & 0xFFFF) + 1) / texW[map];
            ts[2 * coord + 1] = float((g.bp[BP_SU_SSIZE + 2 * coord + 1] & 0xFFFF) + 1) / texH[map];
        }
    }
    UNI(uTexScale, texscale, ts, glUniform2fv(sp->uTexScale, 8, ts));
    float tsz[16];
    for (int m = 0; m < 8; m++) {
        tsz[2 * m] = texW[m] > 0 ? texW[m] : 1.0f;
        tsz[2 * m + 1] = texH[m] > 0 ? texH[m] : 1.0f;
    }
    UNI(uTexSize, texsize, tsz, glUniform2fv(sp->uTexSize, 8, tsz));
    float lb[8];
    for (int m = 0; m < 8; m++) lb[m] = textureLodBias(m);
    UNI(uLodBias, lodbias, lb, glUniform1fv(sp->uLodBias, 8, lb));
    float lw[1] = {float(g.bp[BP_LPSIZE] & 0xFF) / 6.0f};  // line programs: GXSetLineWidth's sixths of a pixel
    UNI(uLineWidth, linewidth, lw, glUniform1fv(sp->uLineWidth, 1, lw));
    uint32_t ac = g.bp[BP_ALPHACOMPARE];
    GLint ar[2] = {GLint(ac & 0xFF), GLint((ac >> 8) & 0xFF)};
    UNI(uAlphaRef, alpharef, ar, glUniform2iv(sp->uAlphaRef, 1, ar));

    // fog
    uint32_t f0 = g.bp[BP_FOG0], f1 = g.bp[BP_FOG1], f2 = g.bp[BP_FOG2], f3 = g.bp[BP_FOG3];
    auto fogFloat = [](uint32_t r) {
        uint32_t bits = ((r >> 19) & 1) << 31 | ((r >> 11) & 0xFF) << 23 | (r & 0x7FF) << 12;
        float f;
        memcpy(&f, &bits, 4);
        return f;
    };
    float a = fogFloat(f0), c = fogFloat(f3);
    int bs = int(f2 & 31);
    float A = ldexpf(a, bs);
    float B = ldexpf(float(f1 & 0xFFFFFF) / 8388638.0f, bs - 1);
    float fog[4] = {A, B, c, float((f3 >> 20) & 1)};
    UNI(uFog, fog, fog, glUniform4fv(sp->uFog, 1, fog));
    uint32_t fc = g.bp[BP_FOG_COLOR];
    float fcol[4] = {float((fc >> 16) & 255) / 255.0f, float((fc >> 8) & 255) / 255.0f, float(fc & 255) / 255.0f, 1.0f};
    UNI(uFogColor, fogcolor, fcol, glUniform4fv(sp->uFogColor, 1, fcol));

    float im[24];
    for (int m = 0; m < 3; m++) {
        uint32_t r0 = g.bp[BP_IND_MTX + 3 * m], r1 = g.bp[BP_IND_MTX + 3 * m + 1], r2 = g.bp[BP_IND_MTX + 3 * m + 2];
        int sc = int(((r0 >> 22) & 3) | ((r1 >> 22) & 3) << 2 | ((r2 >> 22) & 3) << 4) - 17;
        float* row0 = &im[8 * m];
        float* row1 = &im[8 * m + 4];
        row0[0] = sext11(r0 & 0x7FF) / 1024.0f;
        row1[0] = sext11((r0 >> 11) & 0x7FF) / 1024.0f;
        row0[1] = sext11(r1 & 0x7FF) / 1024.0f;
        row1[1] = sext11((r1 >> 11) & 0x7FF) / 1024.0f;
        row0[2] = sext11(r2 & 0x7FF) / 1024.0f;
        row1[2] = sext11((r2 >> 11) & 0x7FF) / 1024.0f;
        row0[3] = float(sc);  // exponent for the shader's integer shift
        row1[3] = 0.0f;
    }
    UNI(uIndMtx, indmtx, im, glUniform4fv(sp->uIndMtx, 6, im));

    float efb[2] = {float(int(float(s_efbW) * s_scale + 0.5f)) / s_scale,
                    float(int(float(EFB_H) * s_scale + 0.5f)) / s_scale};
    UNI(uEfb, efb, efb, glUniform2fv(sp->uEfb, 1, efb));
    float proj[8] = {xff(XFR_PROJ), xff(XFR_PROJ + 1), xff(XFR_PROJ + 2), xff(XFR_PROJ + 3),
                     xff(XFR_PROJ + 4), xff(XFR_PROJ + 5), float(g.xfReg[XFR_PROJ + 6] & 1), 0.0f};
    UNI(uProj, proj, proj, glUniform4fv(sp->uProj, 2, proj));
    float vp[8] = {xff(XFR_VIEWPORT), xff(XFR_VIEWPORT + 1), xff(XFR_VIEWPORT + 2), 0.0f,
                   xff(XFR_VIEWPORT + 3), xff(XFR_VIEWPORT + 4), xff(XFR_VIEWPORT + 5), 0.0f};
    if (s_efbW != EFB_W) {  // the draw's widescreen mapping (centre and half-width, clip x scale)
        vp[4] = (vp[4] - 342.0f) * s_xmap.a + s_xmap.b + 342.0f;
        vp[0] *= s_xmap.a * s_xmap.clip;
    }
    // EFB-backed textures are copied on physical pixel edges. Match that
    // raster footprint for sub-viewports such as pollution and shadow maps.
    if (fabsf(fabsf(xff(XFR_VIEWPORT)) * 2.0f - float(EFB_W)) >= 2.0f) {
        for (int axis = 0; axis < 2; ++axis) {
            const float center = vp[4 + axis] - 342.0f, extent = fabsf(vp[axis]);
            const float lo = floorf((center - extent) * s_scale + 0.5f);
            const float hi = floorf((center + extent) * s_scale + 0.5f);
            vp[4 + axis] = (lo + hi) / (2.0f * s_scale) + 342.0f;
            vp[axis] = copysignf((hi - lo) / (2.0f * s_scale), vp[axis]);
        }
    }
    UNI(uViewport, vp, vp, glUniform4fv(sp->uViewport, 2, vp));
    float ch[16];
    const int regs[4] = {XFR_AMB0, XFR_AMB0 + 1, XFR_MAT0, XFR_MAT0 + 1};
    for (int i = 0; i < 4; i++) {
        uint32_t v = g.xfReg[regs[i]];
        ch[4 * i + 0] = float((v >> 24) & 255) / 255.0f;
        ch[4 * i + 1] = float((v >> 16) & 255) / 255.0f;
        ch[4 * i + 2] = float((v >> 8) & 255) / 255.0f;
        ch[4 * i + 3] = float(v & 255) / 255.0f;
    }
    UNI(uAmbMat, ambmat, ch, glUniform4fv(sp->uAmbMat, 4, ch));
#undef UNI
    uc.init = true;
}

static uint32_t s_syncReads = 0;  // reads that made the CPU wait for the GPU
static uint64_t s_flushes = 0;    // flushBatch calls that drew
static void statsFrame() {
    static int every = -1;
    static uint32_t frames = 0, draws = 0, verts = 0, compiles0 = 0, uploads0 = 0, sync0 = 0;
    static double t0 = 0, gx0 = 0, tex0 = 0, draw0 = 0, copy0 = 0, peek0 = 0, wait0 = 0;
    if (every < 0) {
        const char* e = getenv("SMS_GX_STATS");
        every = e ? atoi(e) : 0;
        t0 = nowSeconds();
    }
    if (every <= 0) return;
    frames++;
    draws += s_stats.draws;
    verts += s_stats.vertices;
    if (frames < uint32_t(every)) return;
    double t = nowSeconds();
    logmsg("stats: %u frames, %.1f draws/frame, %.0f vertices/frame, %u shader compiles, %u texture uploads, "
           "%.1f ms/frame total, %.1f ms/frame in sms_gx (textures %.1f, batches %.1f, copies %.1f, peeks %.1f, "
           "GPU waits %.1f), %.1f synchronous GPU reads/frame",
           frames, double(draws) / frames, double(verts) / frames, g_statShaderCompiles - compiles0,
           g_statTexUploads - uploads0, (t - t0) * 1000.0 / frames, (s_gxSeconds + g_decodeSeconds - gx0) * 1000.0 / frames,
           (s_texSeconds - tex0) * 1000.0 / frames, (g_flushSeconds - s_texSeconds - draw0) * 1000.0 / frames,
           (s_copySeconds - copy0) * 1000.0 / frames, (s_peekSeconds - peek0) * 1000.0 / frames,
           (s_waitSeconds - wait0) * 1000.0 / frames, double(s_syncReads - sync0) / frames);
    static uint64_t gl0 = 0, hash0 = 0, inv0 = 0, flush0 = 0;
    static double dec0 = 0, idle0 = 0;
    logmsg("stats: %.0f GL calls/frame, %.0f batch flushes/frame, %.0f KiB texture data hashed/frame, "
           "%.1f texture invalidations/frame, %.2f ms/frame decoding vertices, %.1f ms/frame idle",
           double(gl::g_statGlCalls - gl0) / frames, double(s_flushes - flush0) / frames,
           double(g_statTexHashBytes - hash0) / 1024.0 / frames, double(g_statTexInvalidates - inv0) / frames,
           (g_decodeSeconds - dec0) * 1000.0 / frames, ((s_idleClock ? s_idleClock() : 0) - idle0) * 1000.0 / frames);
    gl::logTopCalls(frames);
    dec0 = g_decodeSeconds;
    idle0 = s_idleClock ? s_idleClock() : 0;
    gl0 = gl::g_statGlCalls;
    hash0 = g_statTexHashBytes;
    inv0 = g_statTexInvalidates;
    flush0 = s_flushes;
    sync0 = s_syncReads;
    tex0 = s_texSeconds;
    draw0 = g_flushSeconds - s_texSeconds;
    wait0 = s_waitSeconds;
    copy0 = s_copySeconds;
    peek0 = s_peekSeconds;
    frames = draws = verts = 0;
    compiles0 = g_statShaderCompiles;
    uploads0 = g_statTexUploads;
    t0 = t;
    gx0 = s_gxSeconds + g_decodeSeconds;
}

// Asynchronous GPU reads. Every synchronous read (glReadPixels into client
// memory, a query result) makes the CPU wait for all queued GPU work, which on
// a real GPU serialises the two. Reads the game makes every frame are answered
// from the same read one frame earlier instead (as Dolphin does), which the
// game cannot tell apart; SMS_GX_SYNC_READS=1 goes back to synchronous reads.
static uint32_t s_frameNo = 0;   // display copies so far
static uint32_t s_drawGen = 0;   // bumped by anything that changes the EFB
static bool asyncReads() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("SMS_GX_SYNC_READS");
        on = !(e && e[0] == '1');
    }
    return on != 0;
}

static bool fastPeekEnabled();
#ifdef SMS_GLES
static void pointsFrameShown();
#endif

// Pixel metrics (GXClearPixMetric/GXReadPixMetric). Delfino's pollution
// counters draw each goop layer with an alpha test and read how many pixels
// reached the colour unit; the game subtracts 4 per polygon of what it drew,
// so the count is the samples that passed plus 4 per triangle. Copy passes
// in between are left out: they end the running query, which is summed at
// the read. Each clear/read pair of a frame is a slot; a slot that drew the
// same number of triangles one frame earlier, in one query, is answered from
// that frame's query, otherwise the queries are waited for.
enum { kMetricSlots = 32 };
static GLuint s_mq[2][kMetricSlots];
static uint32_t s_mqTris[2][kMetricSlots], s_mqFrame[2][kMetricSlots];
static bool s_mqUsed[2][kMetricSlots];
static int s_mqSlot = -1;
static uint32_t s_mqSlotFrame = ~0u;
static bool s_pixActive = false, s_pixTaint = false;
static uint32_t s_pixTris = 0;
static uint64_t s_pixSamples = 0;  // counted before the pending queries
static GLuint s_pixCur = 0;
static bool s_pixCurPooled = false;
static std::vector<GLuint> s_queryPool;
static std::vector<std::pair<GLuint, bool>> s_pixPending;  // ended queries of this count, pooled?

// ES boolean queries cannot supply GX's numeric pollution counters. The
// game's metric draws disable depth testing; count their surviving fragments.
static bool s_metricStorage = false;
static bool s_metricSampleVariables = false;
static void (*s_metricBarrier)(GLbitfield) = nullptr;
static const GLenum kMetricStorage = 0x90D2; // GL_SHADER_STORAGE_BUFFER
static void initPixelMetrics(GXPCGetProcFn getProc) {
    s_metricStorage = false;
    s_metricSampleVariables = false;
    s_metricBarrier = nullptr;
#ifdef SMS_GLES
    GLint major = 0, minor = 0, blocks = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    if (major > 3 || (major == 3 && minor >= 1)) {
        glGetIntegerv(0x90DA, &blocks); // GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS
        s_metricBarrier = reinterpret_cast<void (*)(GLbitfield)>(getProc("glMemoryBarrier"));
        s_metricStorage = blocks > 0 && s_metricBarrier;
    }
    GLint extensions = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &extensions);
    for (GLint i = 0; i < extensions; ++i) {
        const char* name = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, GLuint(i)));
        if (name && !strcmp(name, "GL_OES_sample_variables")) s_metricSampleVariables = true;
    }
    if (const char* e = getenv("SMS_GX_PIXEL_STORAGE"))
        if (!strcmp(e, "0")) s_metricStorage = false;
    logmsg("pixel metrics: %s, sample-mask coverage %s",
           s_metricStorage ? "fragment counter" : "boolean query (approximate)",
           s_metricSampleVariables ? "available" : "unavailable");
#endif
}
bool pixelMetricCoverage() { return s_metricSampleVariables; }
bool pixelMetricShader() {
    return s_metricStorage && s_pixActive && !(g.bp[BP_ZMODE] & 1);
}
static void newMetric(GLuint* q) {
    if (s_metricStorage) glGenBuffers(1, q);
    else glGenQueries(1, q);
}
static void beginMetric(GLuint q) {
    if (s_metricStorage) {
        static const uint32_t zero[256] = {};
        glBindBuffer(kMetricStorage, q);
        glBufferData(kMetricStorage, sizeof zero, zero, GL_DYNAMIC_READ);
        glBindBufferBase(kMetricStorage, 0, q);
    } else glBeginQuery(GL_SAMPLES_PASSED, q);
}
static void endMetric() {
    if (s_metricStorage) s_metricBarrier(0x200); // GL_BUFFER_UPDATE_BARRIER_BIT
    else glEndQuery(GL_SAMPLES_PASSED);
}

static void shutdownPixelMetrics() {
    if (s_pixActive) endMetric();
    std::vector<GLuint> names;
    for (int bank = 0; bank < 2; ++bank)
        for (int slot = 0; slot < kMetricSlots; ++slot)
            if (s_mq[bank][slot]) names.push_back(s_mq[bank][slot]);
    for (GLuint q : s_queryPool) names.push_back(q);
    for (const auto& q : s_pixPending) names.push_back(q.first);
    if (s_pixCur) names.push_back(s_pixCur);
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    if (!names.empty()) {
        if (s_metricStorage) glDeleteBuffers(GLsizei(names.size()), names.data());
        else glDeleteQueries(GLsizei(names.size()), names.data());
    }
    memset(s_mq, 0, sizeof s_mq);
    memset(s_mqUsed, 0, sizeof s_mqUsed);
    s_queryPool.clear(); s_pixPending.clear();
    s_pixActive = false; s_pixCur = 0; s_mqSlotFrame = ~0u;
}

static GLuint poolQuery() {
    if (s_queryPool.empty()) {
        GLuint q;
        newMetric(&q);
        return q;
    }
    GLuint q = s_queryPool.back();
    s_queryPool.pop_back();
    return q;
}
static void pixReleasePending() {
    for (auto& q : s_pixPending)
        if (q.second) s_queryPool.push_back(q.first);
    s_pixPending.clear();
}
static uint64_t queryResult(GLuint q) {
    if (s_metricStorage) {
        GxTimer tw(&s_waitSeconds);
        glBindBuffer(kMetricStorage, q);
        const uint32_t* counts = static_cast<const uint32_t*>(glMapBufferRange(kMetricStorage, 0, 1024, GL_MAP_READ_BIT));
        if (!counts) { logmsg("pixel counter read failed"); return 1048576; }
        uint64_t total = 0;
        for (int i = 0; i < 256; ++i) total += counts[i];
        glUnmapBuffer(kMetricStorage);
        return s_metricSampleVariables ? total / 256u : total;
    }
    if (fastPeekEnabled()) {
        GLuint avail = 0;
        glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, &avail);
        if (!avail) {
            return uint64_t(s_pixTris) * 50;
        }
    }
    GxTimer tw(&s_waitSeconds);
    GLuint n = 0;
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &n);
#ifdef SMS_GLES
    if (n) return uint64_t(s_pixTris) * 50u * std::max(1.0f, s_scale * s_scale);
#endif
    return n;
}

void pixMetricClear() {
    flushBatch();
    if (!s_ready) return;
    if (s_pixActive) {
        endMetric();
        if (s_pixCurPooled) s_queryPool.push_back(s_pixCur);
    }
    pixReleasePending();
    if (s_mqSlotFrame != s_frameNo) {
        s_mqSlotFrame = s_frameNo;
        s_mqSlot = -1;
    }
    s_mqSlot++;
    int cur = s_frameNo & 1;
    if (s_mqSlot < kMetricSlots) {
        if (!s_mq[cur][s_mqSlot]) newMetric(&s_mq[cur][s_mqSlot]);
        s_pixCur = s_mq[cur][s_mqSlot];
        s_pixCurPooled = false;
    } else {
        s_pixCur = poolQuery();
        s_pixCurPooled = true;
    }
    s_pixSamples = 0;
    s_pixTris = 0;
    s_pixTaint = !asyncReads() || s_mqSlot >= kMetricSlots;
    beginMetric(s_pixCur);
    s_pixActive = true;
}

uint32_t pixMetricRead() {
    flushBatch();
    if (!s_ready || !s_pixActive) return 0;
    endMetric();
    uint64_t samples = 0;
    int cur = s_frameNo & 1, slot = s_mqSlot;
    bool fromPrev = false;
    if (!s_pixTaint) {
        s_mqUsed[cur][slot] = true;
        s_mqTris[cur][slot] = s_pixTris;
        s_mqFrame[cur][slot] = s_frameNo;
        int prev = cur ^ 1;
        if (s_mqUsed[prev][slot] && s_mqFrame[prev][slot] + 1 == s_frameNo && s_mqTris[prev][slot] == s_pixTris) {
            samples = queryResult(s_mq[prev][slot]);
            fromPrev = true;
        }
    }
    if (!fromPrev) {
        s_syncReads++;
        samples = s_pixSamples + queryResult(s_pixCur);
        for (auto& q : s_pixPending) samples += queryResult(q.first);
    }
    pixReleasePending();
    if (s_pixCurPooled) s_queryPool.push_back(s_pixCur);
    // reading does not reset the hardware counter: keep counting (a second
    // read before the next clear waits for its queries)
    s_pixSamples = samples;
    s_pixTaint = true;
    s_pixCur = poolQuery();
    s_pixCurPooled = true;
    beginMetric(s_pixCur);
    float S2 = s_scale > 0.0f ? (s_scale * s_scale) : 1.0f;
    uint64_t v = uint64_t(float(samples) / S2) + uint64_t(s_pixTris) * 4;
    return v > 0xFFFFFFFFu ? 0xFFFFFFFFu : uint32_t(v);
}

void pixMetricFinish() {
    flushBatch();
    if (!s_ready || !s_pixActive) return;
    endMetric();
    if (s_pixCurPooled) s_queryPool.push_back(s_pixCur);
    pixReleasePending();
    s_pixActive = false;
    s_pixCur = 0;
}

static void pixMetricPause() {
    if (s_pixActive) {
        endMetric();
        s_pixPending.emplace_back(s_pixCur, s_pixCurPooled);
        s_pixTaint = true;  // this count now spans several queries
    }
}
static void pixMetricResume() {
    if (s_pixActive) {
        s_pixCur = poolQuery();
        s_pixCurPooled = true;
        beginMetric(s_pixCur);
    }
}

// A batch's horizontal extent on screen (game coordinates), from its
// positions, position matrices and the projection and viewport.
static void screenExtent(float sx, float cx, float* outLo, float* outHi) {
    const VtxFmtLayout& l = vtxFmtLayout(s_bfmt);
    float p0 = xff(XFR_PROJ), p1 = xff(XFR_PROJ + 1);
    bool ortho = g.xfReg[XFR_PROJ + 6] & 1;
    uint32_t defIdx = g.xfReg[XFR_MATIDX_A] & 63;
    float lo = 1e30f, hi = -1e30f;
    for (uint32_t v = 0; v < s_bcount; v++) {
        const uint8_t* vx = s_bdata.data + size_t(v) * s_bstride;
        float pos[3];
        memcpy(pos, vx, 12);
        uint32_t idx = (s_bfmt & VF_MTX) ? (vx[l.mtx] & 63) : defIdx;
        float m[12];
        memcpy(m, &g.xfMem[idx * 4], 48);
        float x = m[0] * pos[0] + m[1] * pos[1] + m[2] * pos[2] + m[3];
        float X;
        if (ortho) {
            X = cx + sx * (p0 * x + p1);
        } else {
            float z = m[8] * pos[0] + m[9] * pos[1] + m[10] * pos[2] + m[11];
            if (z > -1e-6f) continue;  // behind the eye
            X = cx + sx * (p0 * x + p1 * z) / -z;
        }
        lo = std::min(lo, X);
        hi = std::max(hi, X);
    }
    *outLo = lo;
    *outHi = hi;
}

// How the current batch's game coordinates map into the widened EFB.
static XMap drawXMap() {
    XMap m;
    if (s_efbW == EFB_W) return m;
    if (s_stretch2D && (g.xfReg[XFR_PROJ + 6] & 1)) {  // a fade or wipe: all of it across the frame
        m.a = s_wide;
        return m;
    }
    if (s_wide2D && (g.xfReg[XFR_PROJ + 6] & 1)) {  // laid out wide: the 4:3 scale, centred
        m.b = float(s_ox);
        return m;
    }
    float sx = xff(XFR_VIEWPORT), cx = xff(XFR_VIEWPORT + 3) - 342.0f;
    bool fullWidth = fabsf(fabsf(sx) * 2.0f - float(EFB_W)) < 2.0f && fabsf(cx - float(EFB_W) / 2) < 2.0f;
    if (!fullWidth) {
        m.b = centredOffset(cx);
        return m;
    }
    if ((g.xfReg[XFR_PROJ + 6] & 1) == 0) {  // perspective
        if (s_hud) {  // a 3D part of the HUD (the water tank): moved like the rest
            float lo, hi;
            screenExtent(sx, cx, &lo, &hi);
            if (lo <= hi) m.b = centredOffset((lo + hi) / 2);
            return m;
        }
        m.a = s_wide;
        float p00 = xff(XFR_PROJ), p11 = xff(XFR_PROJ + 2);
        float aspect = p00 != 0.0f ? fabsf(p11 / p00) : 0.0f;
        if (aspect < kCamAspect * sqrtf(s_wide)) m.clip = 1.0f / s_wide;  // not widened by the game
        return m;
    }
    // 2D across the whole width: artwork (menus, the map, movies: colour
    // from an image) stays centred; fades, masks and passes over the frame
    // (untextured, a tiny utility texture, alpha only, or drawing screen
    // copies back) are stretched
    bool artwork = false;
    bool colour = (g.bp[BP_CMODE0] >> 3) & 1;  // colour update
    uint32_t gen = g.bp[BP_GENMODE];
    uint32_t nst = ((gen >> 10) & 15) + 1;
    for (uint32_t st = 0; colour && st < nst && !artwork; st++) {
        uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
        if (!((ord >> 6) & 1)) continue;
        int map = int(ord & 7);
        const uint8_t* ptr = g.texImage[map];
        uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, map)];
        uint32_t tw = (img0 & 0x3FF) + 1, th = ((img0 >> 10) & 0x3FF) + 1;
        int cw, ch;
        if (ptr && tw >= 32 && th >= 32 && !efbCopyLookup(ptr, &cw, &ch)) artwork = true;
    }
    float lo, hi;
    screenExtent(sx, cx, &lo, &hi);
    bool spans = lo <= 2.0f && hi >= float(EFB_W) - 2.0f;
    if (spans && !artwork) m.a = s_wide;
    else m.b = spans ? float(s_ox) : centredOffset((lo + hi) / 2);
    return m;
}

// [gx-probe]: where flushBatch's time goes, averaged over 512 batches, while
// the detailed timers run (performance overlay); CPU wall time, no GPU sync.
static double s_probeMs[5] = {};
static unsigned s_probeCount = 0;
static void probeStep(int step, double& clock) {
    if (!g_gxStats) return;
    double t = nowSeconds();
    s_probeMs[step] += (t - clock) * 1000.0;
    clock = t;
}

// The left eye's u_stereo for the current batch (the right eye's has x and w
// negated): the world's perspective drawing over the whole picture is moved
// by its depth, the HUD by a fixed amount, everything else (2D, and drawings
// into part of the EFB that become textures: shadows) stays as it is.
static void stereoShift(float out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (s_hudStereo) {
        float hud = std::min(kStereoNear, std::max(0.0f, 2.0f * s_stDepth - s_stFar));
        out[3] = s_stK * hud;  // in front of the screen: the left eye's picture moves right
        return;
    }
    if (g.xfReg[XFR_PROJ + 6] & 1) return;  // orthographic
    float sx = xff(XFR_VIEWPORT), cx = xff(XFR_VIEWPORT + 3) - 342.0f;
    if (fabsf(fabsf(sx) * 2.0f - float(EFB_W)) >= 2.0f || fabsf(cx - float(EFB_W) / 2) >= 2.0f) return;
    out[0] = -s_stK * s_stFar;
    out[1] = s_stDepth * s_stFocus / s_stFar;
    out[2] = kStereoNear / s_stFar;
}

static void setStereoUniform(const ShaderProgram* sp, const float v[4]) {
    if (sp->uStereo < 0 || !memcmp(sp->stereo, v, sizeof(sp->stereo))) return;
    memcpy(sp->stereo, v, sizeof(sp->stereo));
    glUniform4fv(sp->uStereo, 1, v);
}

// Once a frame, at the display copy: the focus follows Mario's depth with a
// 0.4 s half-life (GalaxyQuest's), kept within 150-6000 units.
static void stereoFrame() {
    double now = nowSeconds();
    double dt = s_stFocusClock > 0.0 ? now - s_stFocusClock : 0.0;
    s_stFocusClock = now;
    if (s_stereoReady) vrFrame(dt);
    float target = s_stFocusRaw;
    if (!(target > 0.0f)) return;  // no Mario: the focus stays
    target = std::min(6000.0f, std::max(150.0f, target));
    if (dt > 0.25) dt = 0.25;
    s_stFocus += (target - s_stFocus) * float(1.0 - exp2(-dt / 0.4));
}

void stereoConfigure(bool on, float ipdOverWidth, float depth, float far) {
    on = on && s_stereoReady;
    // the picture's share of the virtual screen's width (16:9): a 4:3 game is narrower
    float aspect = 4.0f / 3.0f * float(s_efbW) / float(EFB_W);
    float share = std::min(1.0f, aspect / (16.0f / 9.0f));
    s_stK = ipdOverWidth / share;
    s_stDepth = depth;
    s_stFar = far;
    if (on != s_stereoOn) logmsg("stereoscopic 3D %s", on ? "on" : "off");
    s_stereoOn = on;
}

bool stereoAvailable() { return s_stereoReady; }

// Where a draw goes in immersive VR: the world's 3D (perspective, over the
// whole picture, not the HUD) is seen from the eyes; the HUD and the 2D go
// to the HUD target, except 2D that draws EFB copies back (screen effects
// over the world), which stays in the eyes' EFBs as it is.
enum VrDraw { VR_NONE, VR_WORLD, VR_HUD, VR_EYES, VR_SKIP };
// The blending reads the picture under it (beyond plain alpha blending):
// shadows and filters that darken or tint the scene.
static bool vrBlendReadsScene() {
    const GlCache& c = g_glc;
    if (c.blend != 1) return false;
    if (c.beq[0] != GL_FUNC_ADD) return true;
    for (int i = 0; i < 2; i++) {
        GLenum f = c.bf[i];
        if (f == GL_DST_COLOR || f == GL_ONE_MINUS_DST_COLOR || f == GL_DST_ALPHA || f == GL_ONE_MINUS_DST_ALPHA ||
            f == GL_SRC_COLOR || f == GL_ONE_MINUS_SRC_COLOR)
            return true;
    }
    return false;
}
static bool s_vrWorldSeen;  // this frame has drawn some of the world (reset at the display copy)

// A perspective batch fixed to the game camera rather than placed in the world
// (a tint or glare on a quad in front of the lens): its position matrix has no
// rotation, which the world's never has, the camera always looking down a
// little, and it spans the picture (unlike particles, also drawn unrotated).
static bool vrCameraAttached(float vpScale, float vpCentre) {
    const VtxFmtLayout& l = vtxFmtLayout(s_bfmt);
    uint32_t idx = g.xfReg[XFR_MATIDX_A] & 63;
    if ((s_bfmt & VF_MTX) && s_bcount) idx = s_bdata.data[l.mtx] & 63;
    float m[12];
    memcpy(m, &g.xfMem[idx * 4], 48);
    float kx = sqrtf(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]), ky = sqrtf(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
    if (kx < 1e-6f || ky < 1e-6f) return false;
    if (fabsf(m[0] / kx - 1.0f) >= 1e-3f || fabsf(m[5] / ky - 1.0f) >= 1e-3f) return false;
    // and it sits just in front of the lens: a billboard far away (Gelato Beach's sunbeams, drawn unrotated
    // too) is part of the world, and drawn from the game camera it hung in the sky, following the head
    const VtxFmtLayout& lf = vtxFmtLayout(s_bfmt);
    for (uint32_t v = 0; v < s_bcount; v++) {
        const uint8_t* vx = s_bdata.data + size_t(v) * s_bstride;
        float pos[3], mv[12];
        memcpy(pos, vx, 12);
        uint32_t vi = (s_bfmt & VF_MTX) ? (vx[lf.mtx] & 63) : (g.xfReg[XFR_MATIDX_A] & 63);
        memcpy(mv, &g.xfMem[vi * 4], 48);
        if (mv[8] * pos[0] + mv[9] * pos[1] + mv[10] * pos[2] + mv[11] < -3000.0f) return false;
    }
    float lo, hi;
    screenExtent(vpScale, vpCentre, &lo, &hi);
    return hi - lo >= 0.9f * float(EFB_W);
}
static bool s_vrPartial;  // the last draw classified went to a part of the picture (work for a texture)
// Where this frame's work for a texture drew in the eye's EFB (GL scissor, left eye), before the world. On the
// screen the world then covers it; in the eyes the world is drawn from elsewhere, and what the pass left there
// (Gelato Beach's mirrors and sea reflections draw a corner first) showed through: its depth kept the sky out,
// and the sky, blended over it, showed its colours (a white corner fixed to the head).
static int s_vrPartRect[4];  // x0 y0 x1 y1, empty when x1 <= x0
static void vrClearPartRect() {
    const int* r = s_vrPartRect;
    if (r[2] <= r[0] || r[3] <= r[1]) return;
    uint32_t ar = g.bp[BP_CLEAR_AR], gb = g.bp[BP_CLEAR_GB], z = g.bp[BP_CLEAR_Z];
    glcCap(GL_SCISSOR_TEST, g_glc.scissor, true);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearColor(float(ar & 255) / 255.0f, float((gb >> 8) & 255) / 255.0f, float(gb & 255) / 255.0f, 1.0f);
    glClearDepth(double(z & 0xFFFFFF) / 16777215.0);
    glScissor(r[0], r[1], r[2] - r[0], r[3] - r[1]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (s_eyeX) {
        glScissor(r[0] + s_eyeX, r[1], r[2] - r[0], r[3] - r[1]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFboR);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    }
    glClearColor(0, 0, 0, 1);
    glScissor(g_glc.sc[0], g_glc.sc[1], g_glc.sc[2], g_glc.sc[3]);
    glColorMask(g_glc.cmask[0], g_glc.cmask[1], g_glc.cmask[2], g_glc.cmask[3]);
    glDepthMask(g_glc.depthMask);
    s_vrPartRect[0] = s_vrPartRect[2] = 0;
}
static void vrNotePartial() {
    const GLint* c = g_glc.sc;
    int* r = s_vrPartRect;
    if (r[2] <= r[0]) {
        r[0] = c[0], r[1] = c[1], r[2] = c[0] + c[2], r[3] = c[1] + c[3];
        return;
    }
    r[0] = std::min(r[0], int(c[0])), r[1] = std::min(r[1], int(c[1]));
    r[2] = std::max(r[2], int(c[0] + c[2])), r[3] = std::max(r[3], int(c[1] + c[3]));
}
static VrDraw vrClassify(bool samplesCopy) {
    s_vrPartial = false;
    if (!vrImmersive()) return VR_NONE;
    if (s_hudStereo) return VR_HUD;
    float sx = xff(XFR_VIEWPORT), cx = xff(XFR_VIEWPORT + 3) - 342.0f;
    // not over the whole picture: work for a texture (the goop's map, reflections) or a picture in the picture
    bool partial = fabsf(fabsf(sx) * 2.0f - float(EFB_W)) >= 2.0f || fabsf(cx - float(EFB_W) / 2) >= 2.0f;
    s_vrPartial = partial;
    if (g.xfReg[XFR_PROJ + 6] & 1) {  // orthographic
        if (samplesCopy || partial || vrBlendReadsScene()) return VR_EYES;
        // 2D tested against the world's depth (the sun's glow and its occlusion checks): the world
        // hides it on the screen, but the panel has no world, and the eyes' depth is not the game's
        const uint32_t z = g.bp[BP_ZMODE];
        if ((z & 1) && ((z >> 1) & 7) != 7) return VR_SKIP;
        // opaque 2D before the world: a backdrop or a scratch pass the world then covers
        if (!s_vrWorldSeen && g_glc.blend != 1) return VR_EYES;
        return VR_HUD;
    }
    if (partial) {
        if (!s_vrWorldSeen && g_glc.scissor) vrNotePartial();
        return VR_EYES;
    }
    if (vrCameraAttached(sx, cx)) return VR_EYES;
    if (!s_vrWorldSeen) vrClearPartRect();
    s_vrWorldSeen = true;
    return VR_WORLD;
}

// The window mode: the decorative birds (seagulls, parrots) are not cut at its pop-out, so they fly in front
// of it. The game marks their models' shapes (J3DShape, decomp-patches/zzzzzz-vr-03) around their draws.
static bool s_vrNoClip;

extern "C" void GXPC_VrNoClip(int on) {
    if (bool(on) == s_vrNoClip) return;
    flushBatch();  // what was batched before keeps its own clipping
    s_vrNoClip = on != 0;
}

// u_imm: eye 0 or 1's view of the world, or zero (-1).
static void setImmUniform(const ShaderProgram* sp, int eye) {
    if (sp->uImm < 0) return;
    static const float kZero[16] = {};
    unsigned id = 0;
    const float* m = eye < 0 ? kZero : vrDrawMatrix(eye, &id);
    // not cut either: the draws that only keep the game's books in the EFB's alpha, writing neither colour nor
    // depth (the shadow volumes' passes: their box clears it, their front faces mark it, then their back faces
    // darken by it). Cut where the table or the window ends, a mark or a clear could be lost while the darkening
    // stays, and the alpha left there by other draws darkened a part of the level (Delfino Plaza's water)
    const uint32_t zm = g.bp[BP_ZMODE];
    const bool booksOnly = !((g.bp[BP_CMODE0] >> 3) & 1) && !((zm & 1) && ((zm >> 4) & 1));
    const int tabOff =
        (s_vrNoClip && vrWindow()) || (booksOnly && (vrTable() || vrWindow())) || s_tabWaterPass ? 1 : 0;
    if (sp->immId == id && sp->tabOff == tabOff) return;
    sp->immId = id;
    sp->tabOff = tabOff;
    glUniformMatrix4fv(sp->uImm, 1, GL_FALSE, m);
    if (sp->uTab >= 0) glUniformMatrix4fv(sp->uTab, 1, GL_FALSE, eye < 0 || tabOff ? kZero : vrTableMatrix());
}

// u_immTex: a world draw sampling a copy of the picture (water, heat haze):
// its screen-space texture coordinates follow the eye's picture.
static void setImmTexUniform(const ShaderProgram* sp, bool on) {
    if (sp->uImmTex < 0 || sp->immTex == int(on)) return;
    sp->immTex = int(on);
    glUniform1i(sp->uImmTex, int(on));
}

// A HUD draw: as the game sets it, over black and over white (see s_hudFbo).
static void drawToHud(GLenum mode, size_t iOff, size_t vOff) {
    // the HUD target is the start's size: with a lower scale (gx_dynres) the draw is stretched over all of it,
    // as it is over the EFB's drawn corner
    const bool scaled = s_scale != s_scaleMax && g_glc.vp[2] > 0 && g_glc.vp[3] > 0;
    if (scaled) {
        const float kx = float(s_hudW) / float(g_glc.vp[2]), ky = float(s_hudH) / float(g_glc.vp[3]);
        glViewport(0, 0, s_hudW, s_hudH);
        glScissor(int(float(g_glc.sc[0]) * kx + 0.5f), int(float(g_glc.sc[1]) * ky + 0.5f),
                  int(float(g_glc.sc[2]) * kx + 0.5f), int(float(g_glc.sc[3]) * ky + 0.5f));
    }
    for (GLuint fbo : {s_hudFbo, s_hudFboW}) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glDrawElementsBaseVertex(mode, GLsizei(s_bidx.size), GL_UNSIGNED_INT, reinterpret_cast<const void*>(iOff),
                                 GLint(vOff / s_bstride));
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    if (scaled) {  // back to the EFB's, as the state cache has them
        glViewport(g_glc.vp[0], g_glc.vp[1], g_glc.vp[2], g_glc.vp[3]);
        glScissor(g_glc.sc[0], g_glc.sc[1], g_glc.sc[2], g_glc.sc[3]);
    }
}

unsigned vrHudTexture(int* w, int* h) {
    *w = s_hudW;
    *h = s_hudH;
    return s_hudPic;
}

// A mirror's picture (Bianco Hills' lake): the sun and its glow are drawn there with the 2D screens' camera (at
// 300,240,1300 looking down z: identity rotation, the model just in front of the lens), so the sun covered the whole
// picture in white and the lake was flat grey. Their draws are left out: additive, into a part of the EFB, placed by
// that camera.
static bool twoDCameraPart();
static bool mirrorStraySun() {
    const uint32_t cm = g.bp[BP_CMODE0];
    if (!(cm & 1) || ((cm >> 8) & 7) != 4 || ((cm >> 5) & 7) != 1) return false;  // not SRCALPHA + ONE
    return twoDCameraPart();
}

// The mirror camera's view this frame (decomp-patches/zzzzzz-vr-11): the sky drawn into a mirror's picture came with
// the 2D screens' camera too, fixed to the picture (the lake's sky turned with Mario's camera). It is drawn with the
// mirror's turn instead (centred on its eye: the dome is ~100 km across).
static float s_mirrorView[12];
static bool s_mirrorViewSet;
static uint32_t s_mirrorViewFrame;
extern "C" void GXPC_SetMirrorView(const float* view) {
    memcpy(s_mirrorView, view, sizeof s_mirrorView);
    s_mirrorViewSet = true;
    s_mirrorViewFrame = s_frameNo;
    if (traceFile())
        fprintf(traceFile(), "# mirror view: %g %g %g %g | %g %g %g %g | %g %g %g %g%c", view[0], view[1], view[2], view[3],
                view[4], view[5], view[6], view[7], view[8], view[9], view[10], view[11], 10);
}
// 3D: a mirror's picture (a perspective drawing into part of the EFB on a stage with a mirror this frame) is moved per
// eye by its depth like the world, at its own lens's scale (the same angles), and the water reading it moves its
// texture coordinates the same way (u_texSt): the reflection then lies at its depth behind the water, not painted
// on the surface and sliding over it as the camera moved.
static bool s_mirrorDrawn;  // a mirror's picture drawn since the last copy: the next copy is the mirror's
static float s_mainP00;      // the world's projection x scale (the last full-picture perspective drawing)
static float s_mirrorSt[4];  // the left eye's shift of this frame's mirror picture
static bool mirrorActive() { return s_mirrorViewSet && s_frameNo - s_mirrorViewFrame <= 1; }
static void mirrorShift(float out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (!mirrorActive() || !(s_mainP00 > 0.0f) || (g.xfReg[XFR_PROJ + 6] & 1)) return;
    const float k = fabsf(xff(XFR_PROJ)) / s_mainP00;
    out[0] = -s_stK * s_stFar * k;
    out[1] = s_stDepth * s_stFocus / s_stFar;
    out[2] = kStereoNear / s_stFar;
}
static void setTexStUniform(const ShaderProgram* sp, const float v[4]) {
    if (sp->uTexSt < 0 || !memcmp(sp->texSt, v, sizeof(sp->texSt))) return;
    memcpy(sp->texSt, v, sizeof(sp->texSt));
    glUniform4fv(sp->uTexSt, 1, v);
}

// The VR modes: a mirror's picture (a perspective drawing into part of the EFB on a stage with a mirror) is drawn
// from each eye reflected in the mirror, and the surface reading it (a world draw sampling a copy that is not of
// the whole screen) finds each point in the eye's own picture (gx_vr.h vrMirrorMatrices). Drawn from the game
// camera, the reflection belonged to another viewpoint than the head's and slid and stretched as it moved.
static void setMirUniform(const ShaderProgram* sp, int mode, int eye) {
    if (sp->uMir < 0) return;
    float pass[16], tex[16];
    if (mode && !vrMirrorMatrices(eye, s_mirrorView, pass, tex)) mode = 0;
    if (mode == 1 && sp->uMirPass >= 0) glUniformMatrix4fv(sp->uMirPass, 1, GL_FALSE, pass);
    if (mode == 2 && sp->uMirTex >= 0) glUniformMatrix4fv(sp->uMirTex, 1, GL_FALSE, tex);
    if (sp->mir != mode) {
        sp->mir = mode;
        glUniform1i(sp->uMir, mode);
    }
}

static bool twoDCameraPart() {  // a perspective draw into a part of the EFB, placed by the 2D screens' camera
    if (g.xfReg[XFR_PROJ + 6] & 1) return false;
    const float sx = xff(XFR_VIEWPORT), cx = xff(XFR_VIEWPORT + 3) - 342.0f;
    if (fabsf(fabsf(sx) * 2.0f - float(EFB_W)) < 2.0f && fabsf(cx - float(EFB_W) / 2) < 2.0f) return false;
    float m[12];
    memcpy(m, &g.xfMem[(g.xfReg[XFR_MATIDX_A] & 63) * 4], 48);
    if (fabsf(m[1]) + fabsf(m[2]) + fabsf(m[4]) + fabsf(m[6]) + fabsf(m[8]) + fabsf(m[9]) > 1e-4f) return false;
    return fabsf(m[3] + 300.0f) < 1.0f && fabsf(m[7] + 240.0f) < 1.0f && fabsf(m[11] + 1300.0f) < 50.0f;
}

void flushBatch() {
    if (!s_bidx.size || !s_ready) {
        s_bidx.size = s_bdata.size = 0;
        s_bcount = 0;
        return;
    }
    if (mirrorStraySun()) {
        s_bidx.size = s_bdata.size = 0;
        s_bcount = 0;
        return;
    }
    float skyKeep[12];
    uint32_t* skyMtx = nullptr;
    if (mirrorActive() && twoDCameraPart()) {
        skyMtx = &g.xfMem[(g.xfReg[XFR_MATIDX_A] & 63) * 4];
        memcpy(skyKeep, skyMtx, 48);
        const float k[3] = {skyKeep[0], skyKeep[5], skyKeep[10]};  // its scale
        float m[12];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) m[r * 4 + c] = s_mirrorView[r * 4 + c] * k[c];
            m[r * 4 + 3] = 0.0f;
        }
        memcpy(skyMtx, m, 48);
        s_xfDirty = true;
    }
    GxTimer timer;
    GxTimer tf(&g_flushSeconds);
    double probeClock = g_gxStats ? nowSeconds() : 0.0;
    s_xmap = drawXMap();
    const ShaderProgram* sp = shaderForCurrentState(s_bclass == PRIM_LINES);
    glcUseProgram(sp->prog);
    applyGlState();
    probeStep(0, probeClock);

    // textures: every map referenced by an enabled TEV stage or an indirect stage
    float texW[8] = {0}, texH[8] = {0};
    uint32_t used = 0;
    uint32_t gen = g.bp[BP_GENMODE];
    uint32_t nst = ((gen >> 10) & 15) + 1, nind = (gen >> 16) & 7;
    for (uint32_t s = 0; s < nst; s++) {
        uint32_t ord = (g.bp[BP_TREF + (s >> 1)] >> ((s & 1) * 12)) & 0x3FF;
        if ((ord >> 6) & 1) used |= 1u << (ord & 7);
    }
    for (uint32_t i = 0; i < nind && i < 4; i++) used |= 1u << ((g.bp[BP_RAS1_IREF] >> (6 * i)) & 7);
    for (int m = 0; m < 8; m++) {
        if (!(used & (1u << m))) continue;
        GxTimer tt(&s_texSeconds);
        bindTextureMap(m, &texW[m], &texH[m]);
    }

    probeStep(1, probeClock);
    uploadUniforms(sp, texW, texH);
    probeStep(2, probeClock);

    glcBindVertexArray(vaoForFormat(s_bfmt));
    uint32_t matA = g.xfReg[XFR_MATIDX_A], matB = g.xfReg[XFR_MATIDX_B];
    uint8_t defMtx[12] = {
        uint8_t(matA & 63), uint8_t((matA >> 6) & 63), uint8_t((matA >> 12) & 63), uint8_t((matA >> 18) & 63),
        uint8_t((matA >> 24) & 63), uint8_t(matB & 63), uint8_t((matB >> 6) & 63), uint8_t((matB >> 12) & 63),
        uint8_t((matB >> 18) & 63), 0, 0, 0,
    };
    if (!(s_bfmt & VF_MTX)) {  // the batch's default matrix indices, as a constant attribute
        static uint32_t cur[3] = {~0u, ~0u, ~0u};
        uint32_t m[3];
        memcpy(m, defMtx, 12);  // the shader unpacks the bytes little-endian
        if (memcmp(m, cur, 12) != 0) {
            memcpy(cur, m, 12);
            glVertexAttribI4ui(14, m[0], m[1], m[2], 0);
        }
    }
    // this batch's XF block (when it changed), vertices and indices, in one map
    static uint32_t xfBlock[736];
    static size_t s_xfOffset = 0;
    StreamPiece pc[3];
    int np = 0;
    size_t worst = sizeof(xfBlock) + size_t(s_uboAlign) + s_bdata.size + s_bstride + s_bidx.size * 4 + 4;
    // Keep every cached XF reader within the segment covered by its fence.
    if (s_stream.needsFreshXf(worst, s_xfOffset)) s_xfDirty = true;
    bool xfWritten = s_xfDirty;
    if (s_xfDirty) {
        memcpy(xfBlock, &g.xfMem[0], 256 * 4);
        memcpy(xfBlock + 256, &g.xfMem[0x400], 96 * 4);
        memcpy(xfBlock + 352, &g.xfMem[0x500], 256 * 4);
        memcpy(xfBlock + 608, &g.xfMem[0x600], 128 * 4);
        pc[np++] = {xfBlock, sizeof(xfBlock), size_t(s_uboAlign), 0};
        s_xfDirty = false;
    }
    pc[np++] = {s_bdata.data, s_bdata.size, s_bstride, 0};
    pc[np++] = {s_bidx.data, s_bidx.size * 4, 4, 0};
    s_stream.appendAll(pc, np);
    probeStep(3, probeClock);
    if (xfWritten) s_xfOffset = pc[0].at;
    if (xfWritten || g_glc.uniformBuffer == ~0u) {
        glBindBufferRange(GL_UNIFORM_BUFFER, 0, s_stream.buf, GLintptr(s_xfOffset), sizeof(xfBlock));
        g_glc.uniformBuffer = s_stream.buf;  // the range bind also sets the generic binding
    }
    size_t vOff = pc[np - 2].at, iOff = pc[np - 1].at;
    GLenum mode = s_bclass == PRIM_TRIS ? GL_TRIANGLES : s_bclass == PRIM_LINES ? GL_LINES : GL_POINTS;
    float st[4];
    float tst[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // u_texSt: a mirror's picture read in 3D
    int mirMode = 0;  // u_mir: a mirror's picture drawn (1) or read (2) in the VR modes
    uint32_t copies = 0;  // maps that sample EFB copies
    uint32_t screens = 0;  // those that are not a mirror's picture
    VrDraw vr = VR_NONE;
    if (s_stereoOn) {
        for (int m = 0; m < 8; m++)
            if ((used & (1u << m)) && efbCopyLookup(g.texImage[m], nullptr, nullptr)) {
                copies |= 1u << m;
                if (efbCopyIsScreen(g.texImage[m])) screens |= 1u << m;
            }
        vr = vrClassify(copies != 0);
        if (vr == VR_WORLD && vrTable()) tableAlpha();  // the translucent world's alpha for the mask
        s_tabWaterPass = false;
        if (vrTable()) tableWater();  // Mario's water over the room
        // work for a texture in a corner of the eye's EFB (Gelato Beach's mirrors draw the beach in 256x256 there
        // first): its alpha would stay where the world leaves no depth and show it, a rectangle fixed to the
        // head, over the room around the table. Its colour stays, but the mask goes by the alpha there.
        if (vr == VR_EYES && s_vrPartial && vrTable() && g_glc.cmask[3]) {
            g_glc.cmask[3] = GL_FALSE;
            glColorMask(g_glc.cmask[0], g_glc.cmask[1], g_glc.cmask[2], GL_FALSE);
        }
        // work for a texture (a mirror's picture in a corner of the EFB: Bianco Hills' lake) is not shifted per eye: the
        // water projects it from the world, the same for both eyes, and a shift by depth from Mario's moved the
        // reflection over the water as the camera turned
        const float vsx = xff(XFR_VIEWPORT), vcx = xff(XFR_VIEWPORT + 3) - 342.0f;
        const bool texWork = !(g.xfReg[XFR_PROJ + 6] & 1) &&
                             (fabsf(fabsf(vsx) * 2.0f - float(EFB_W)) >= 2.0f || fabsf(vcx - float(EFB_W) / 2) >= 2.0f);
        if (texWork && mirrorActive()) s_mirrorDrawn = true;
        if (vr == VR_NONE && !texWork) {
            stereoShift(st);
            if (st[0] != 0.0f && !(g.xfReg[XFR_PROJ + 6] & 1)) s_mainP00 = fabsf(xff(XFR_PROJ));
            if ((copies & ~screens) && mirrorActive()) memcpy(tst, s_mirrorSt, sizeof tst);  // reads a mirror's picture
        } else if (vr == VR_NONE) {
            mirrorShift(st);
            if (st[0] != 0.0f) memcpy(s_mirrorSt, st, sizeof s_mirrorSt);
        } else {
            st[0] = st[1] = st[2] = st[3] = 0.0f;
        }
        setStereoUniform(sp, st);
        setTexStUniform(sp, tst);
        if (mirrorActive()) {
            if (vr == VR_EYES && texWork) mirMode = 1;
            else if (vr == VR_WORLD && (copies & ~screens)) mirMode = 2;
        }
        setMirUniform(sp, mirMode, 0);
        setImmUniform(sp, vr == VR_WORLD ? 0 : -1);
        // the world's screen-space copies follow the eye's picture (the 3D's shift or the diorama); a mirror's
        // picture is projected from the world's own points (Bianco Hills' lake: moved to the game camera's ray, it
        // was smeared in streaks out from the middle of the picture)
        setImmTexUniform(sp, screens != 0 && (vr == VR_WORLD || (vr == VR_NONE && st[0] != 0.0f)));
    } else {
        if (sp->immId) setImmUniform(sp, -1);
        setImmTexUniform(sp, false);
        setTexStUniform(sp, tst);
        setMirUniform(sp, 0, 0);
    }
    if (vr == VR_HUD) {  // once, into the HUD target
        drawToHud(mode, iOff, vOff);
    } else if (vr != VR_SKIP) {
        glDrawElementsBaseVertex(mode, GLsizei(s_bidx.size), GL_UNSIGNED_INT, reinterpret_cast<const void*>(iOff),
                                 GLint(vOff / s_bstride));
    }
    if (s_stereoOn && vr != VR_HUD && vr != VR_SKIP) {  // again for the right eye, into its EFB with its copies
        g_stereoEye = 1;
        if (s_eyeX) {  // the EFB's right half: no framebuffer switch
            glViewport(g_glc.vp[0] + s_eyeX, g_glc.vp[1], g_glc.vp[2], g_glc.vp[3]);
            glScissor(g_glc.sc[0] + s_eyeX, g_glc.sc[1], g_glc.sc[2], g_glc.sc[3]);
        } else {
            glBindFramebuffer(GL_FRAMEBUFFER, s_efbFboR);
        }
        for (int m = 0; m < 8; m++)
            if (copies & (1u << m)) bindTextureMap(m, &texW[m], &texH[m]);
        st[0] = -st[0];
        st[3] = -st[3];
        setStereoUniform(sp, st);
        tst[0] = -tst[0];
        tst[3] = -tst[3];
        setTexStUniform(sp, tst);
        if (mirMode) setMirUniform(sp, mirMode, 1);
        if (vr == VR_WORLD) setImmUniform(sp, 1);
        glDrawElementsBaseVertex(mode, GLsizei(s_bidx.size), GL_UNSIGNED_INT, reinterpret_cast<const void*>(iOff),
                                 GLint(vOff / s_bstride));
        g_stereoEye = 0;
        if (s_eyeX) {  // back to the left half, as the state cache has it
            glViewport(g_glc.vp[0], g_glc.vp[1], g_glc.vp[2], g_glc.vp[3]);
            glScissor(g_glc.sc[0], g_glc.sc[1], g_glc.sc[2], g_glc.sc[3]);
        } else {
            glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
        }
        for (int m = 0; m < 8; m++)
            if (copies & (1u << m)) bindTextureMap(m, &texW[m], &texH[m]);
    }
    probeStep(4, probeClock);
    if (g_gxStats && ++s_probeCount == 512) {
        logmsg("[gx-probe] 512 flushes avg ms: shader+state %.3f, textures %.3f, uniforms %.3f, "
               "stream %.3f, draw+bindings %.3f%s",
               s_probeMs[0] / 512, s_probeMs[1] / 512, s_probeMs[2] / 512, s_probeMs[3] / 512,
               s_probeMs[4] / 512, s_stream.mapped ? " (persistent buffer)" : "");
        memset(s_probeMs, 0, sizeof(s_probeMs));
        s_probeCount = 0;
    }
    s_stats.draws++;
    s_flushes++;
    s_drawGen++;
    if (s_pixActive && s_bclass == PRIM_TRIS) s_pixTris += uint32_t(s_bidx.size / 3);
    if (traceFile()) {
        static std::vector<HostVertex> hv;
        hv.resize(s_bcount);
        for (uint32_t i = 0; i < s_bcount; i++) unpackVertex(s_bfmt, s_bdata.data + size_t(i) * s_bstride, defMtx, hv[i]);
        traceDraw(int(s_bclass), s_bcount, uint32_t(s_bidx.size), hv.data(), sp->id);
    }
    s_bidx.size = s_bdata.size = 0;
    s_bcount = 0;
    if (traceFile()) {
        traceProbe();
        if (traceDir()) {  // the EFB at a few points of the 256x256 corner after this draw (the left eye)
            const GLuint rf = efbReadFbo(false);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, rf);
            unsigned char px[4];
            {  // the default position matrix (MATIDX A's low bits)
                const uint32_t mi = (g.xfReg[XFR_MATIDX_A] & 63) * 4;
                float m[12];
                memcpy(m, &g.xfMem[mi], 48);
                fprintf(traceFile(), "  posmtx%u: %g %g %g %g | %g %g %g %g | %g %g %g %g%c", mi / 4, m[0], m[1], m[2], m[3],
                        m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 10);
            }
            if (s_mirrorViewSet) {  // the texture matrices of the texgens (MATIDX's tex fields)
                const uint32_t ma = g.xfReg[XFR_MATIDX_A];
                for (int t = 0; t < 2; t++) {
                    const uint32_t ti = (ma >> (6 + 6 * t)) & 63;
                    float m[12];
                    memcpy(m, &g.xfMem[ti * 4], 48);
                    fprintf(traceFile(), "  texmtx%u: %g %g %g %g | %g %g %g %g | %g %g %g %g%c", ti, m[0], m[1], m[2], m[3],
                            m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 10);
                }
            }
            fprintf(traceFile(), "  efb after:");
            const int pts[5][2] = {{128, 128}, {64, 64}, {192, 64}, {64, 192}, {192, 192}};
            for (const auto& pt : pts) {
                glReadPixels(int(float(pt[0]) * s_scale), int(float(pt[1]) * s_scale), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
                fprintf(traceFile(), " (%d,%d)=%02X%02X%02X%02X", pt[0], pt[1], px[0], px[1], px[2], px[3]);
            }
            fprintf(traceFile(), "%c", 10);
            glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
        }
        glcInvalidate();
    }
    if (skyMtx) {  // the game's matrix back
        memcpy(skyMtx, skyKeep, 48);
        s_xfDirty = true;
    }
}

// ------------------------------------------------------------------ EFB copies
// The framebuffer whose attachments hold the EFB's current pixels, and whose
// colour and depth are s_efbColor/s_efbDepth: with MSAA, the multisampled EFB
// is resolved into it first. Leaves the scissor test off.
//
// A resolve is a full-frame blit, colour and depth, which costs a lot of
// memory bandwidth on phone GPUs, and a frame reads the EFB several times
// (its copies, the peeks). So it is skipped when nothing has drawn into the
// EFB since the last one (s_drawGen counts every draw and clear), and the
// depth is resolved only for a read that uses it (depth copies, depth peeks).
// SMS_GX_RESOLVE_ALWAYS=1 resolves on every read as before.
static uint32_t s_resolvedGen = ~0u;
static bool s_resolvedDepth = false;
static int s_resolveAlways = -1;
static GLuint efbReadFbo(bool depth = true) {
    if (!s_msaa) return s_efbFbo;
    if (s_resolveAlways < 0) {
        const char* e = getenv("SMS_GX_RESOLVE_ALWAYS");
        s_resolveAlways = e && atoi(e) > 0;
    }
    glDisable(GL_SCISSOR_TEST);
    if (!s_resolveAlways && s_resolvedGen == s_drawGen && (!depth || s_resolvedDepth)) return s_efbResolveFbo;
    const int W = int(float(s_efbW) * s_scale + 0.5f), H = int(float(EFB_H) * s_scale + 0.5f);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_efbFbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_efbResolveFbo);
    // a colour resolve right after a depth one (same draws) only adds the colour
    const bool fresh = s_resolvedGen == s_drawGen;
    GLbitfield mask = fresh ? 0 : GL_COLOR_BUFFER_BIT;
    if (depth && !(fresh && s_resolvedDepth)) mask |= GL_DEPTH_BUFFER_BIT;
    if (mask) glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, mask, GL_NEAREST);
    s_resolvedDepth = (fresh && s_resolvedDepth) || depth;
    s_resolvedGen = s_drawGen;
    return s_efbResolveFbo;
}

static void clearRect(int x, int y, int w, int h) {
    uint32_t ar = g.bp[BP_CLEAR_AR], gb = g.bp[BP_CLEAR_GB], z = g.bp[BP_CLEAR_Z];
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    glEnable(GL_SCISSOR_TEST);
    int sx = int(float(x) * s_scale + 0.5f), sw = int(float(w) * s_scale + 0.5f);
    if (s_eyeX) sw = std::max(0, std::min(sw, s_eyeX - sx));  // the left eye's half
    glScissor(sx, int(float(y) * s_scale + 0.5f), sw, int(float(h) * s_scale + 0.5f));
    bool hasAlpha = (g.bp[BP_PE_CONTROL] & 7) == 1;
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    // the tabletop: the alpha unused by the game starts at 0 for the translucent draws (tableAlpha)
    glClearColor(float(ar & 255) / 255.0f, float((gb >> 8) & 255) / 255.0f, float(gb & 255) / 255.0f,
                 hasAlpha ? float((ar >> 8) & 255) / 255.0f : vrTable() ? 0.0f : 1.0f);
    glClearDepth(double(z & 0xFFFFFF) / 16777215.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (s_stereoOn && s_eyeX) {  // the right half
        glScissor(sx + s_eyeX, int(float(y) * s_scale + 0.5f), sw, int(float(h) * s_scale + 0.5f));
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    } else if (s_stereoOn) {
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFboR);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    }
}

// GXCopyTex stores into main memory on the hardware, and the game reads some
// copies back on the CPU: Delfino's goop is cleaned by drawing into the EFB
// and copying into the pollution texture, whose bytes TPollutionLayer::
// isPolluted then reads. So every texture copy is also read back and stored
// in RAM in its GX layout (the GL copy stays as the fast path for sampling).
// SMS_GX_COPY_WRITEBACK=0 turns this off.
static bool copyWriteBackEnabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("SMS_GX_COPY_WRITEBACK");
        if (e) on = !(e[0] == '0');
        else {
#if defined(__aarch64__) || defined(__arm__)
            on = 0;
#else
            on = 1;
#endif
        }
    }
    return on != 0;
}

// px: the copy as read back (ow x oh); stored as the tw x th texels the
// game asked for (sampled nearest when the EFB scale or widescreen made the
// copy larger).
static void encodeAndStore(const uint8_t* px, const void* dest, int ow, int oh, int tw, int th, uint32_t layout) {
    static std::vector<uint8_t> texels, enc;
    const uint8_t* src = px;
    if (ow != tw || oh != th) {
        texels.resize(size_t(tw) * th * 4);
        for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++)
                memcpy(&texels[(size_t(y) * tw + x) * 4],
                       &px[(size_t(y) * oh / th * ow + size_t(x) * ow / tw) * 4], 4);
        src = texels.data();
    }
    enc.resize(texLevelBytes(layout, tw, th));
    uint32_t n = encodeTexture(src, layout, tw, th, enc.data());
    static int logCopies = -1;
    if (logCopies < 0) logCopies = getenv("SMS_GX_COPY_LOG") ? atoi(getenv("SMS_GX_COPY_LOG")) : 0;
    if (logCopies > 0) {
        uint32_t changed = 0;
        for (uint32_t i = 0; i < n; i++) changed += enc[i] != static_cast<const uint8_t*>(dest)[i];
        logmsg("copy write-back %p layout %u %dx%d: %u bytes, %u changed", dest, layout, tw, th, n, changed);
        logCopies--;
    }
    memcpy(const_cast<void*>(dest), enc.data(), n);
    textureInvalidateRange(dest, n);
}

// A texture copy's write-back is read into a pixel buffer and stored one
// frame later, when the GPU has long finished it (or earlier, when the next
// copy to the same place comes). It is dropped when a newer copy of the same
// frame supersedes it or when the destination's bytes
// changed in the meantime (the CPU wrote them, or a stage load reused the
// memory). A cache flush of the range alone does not drop it: games flush
// copy destinations without writing them.
struct PendingWriteBack {
    const void* dest;
    uint32_t bytes;
    uint64_t hash;
    GLuint pbo;
    GLsync fence;
    int ow, oh, tw, th;
    uint32_t layout, frame;
    bool cancelled;
};
static std::vector<PendingWriteBack> s_writeBacks;
static std::vector<GLuint> s_freePbos;

static void resolveWriteBack(PendingWriteBack& w) {
    if (!w.cancelled && hashBytes(w.dest, w.bytes) == w.hash) {
        const void* px;
        {
            GxTimer tw(&s_waitSeconds);
            glClientWaitSync(w.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, w.pbo);
            px = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, GLsizeiptr(w.ow) * w.oh * 4, GL_MAP_READ_BIT);
        }
        if (px) encodeAndStore(static_cast<const uint8_t*>(px), w.dest, w.ow, w.oh, w.tw, w.th, w.layout);
        glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    }
    glDeleteSync(w.fence);
    s_freePbos.push_back(w.pbo);
}

// Stores the write-backs issued before this frame (all of them with `all`).
static void resolveWriteBacks(bool all) {
    size_t keep = 0;
    for (size_t i = 0; i < s_writeBacks.size(); i++) {
        PendingWriteBack& w = s_writeBacks[i];
        if (!all && !w.cancelled && w.frame >= s_frameNo) s_writeBacks[keep++] = w;
        else resolveWriteBack(w);
    }
    s_writeBacks.resize(keep);
}

// tw x th: the copy's size in texels as the game sees it.
static void writeBackCopy(const void* dest, GLuint tex, int ow, int oh, int tw, int th, uint32_t layout, bool cpuShared) {
    if (!dest || (!cpuShared && !copyWriteBackEnabled())) return;
    if (tw < 1 || th < 1) return;
    uint32_t bytes = texLevelBytes(layout, tw, th);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s_tmpFbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    efbCopySetBytes(dest, bytes);
    if (!asyncReads()) {
        s_syncReads++;
        static std::vector<uint8_t> px;
        px.resize(size_t(ow) * oh * 4);
        glReadPixels(0, 0, ow, oh, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
        encodeAndStore(px.data(), dest, ow, oh, tw, th, layout);
        return;
    }
    // A copy to the same place supersedes one of this frame; one from an
    // earlier frame (most games copy to the same buffer every frame) is
    // stored first, as the CPU may have read it in between.
    size_t keep = 0;
    for (size_t i = 0; i < s_writeBacks.size(); i++) {
        PendingWriteBack& w = s_writeBacks[i];
        if (w.dest != dest) s_writeBacks[keep++] = w;
        else if (w.frame < s_frameNo) resolveWriteBack(w);
        else {
            w.cancelled = true;
            resolveWriteBack(w);
        }
    }
    s_writeBacks.resize(keep);
    GLuint pbo;
    if (!s_freePbos.empty()) {
        pbo = s_freePbos.back();
        s_freePbos.pop_back();
    } else {
        glGenBuffers(1, &pbo);
    }
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, GLsizeiptr(ow) * oh * 4, nullptr, GL_STREAM_READ);
    glReadPixels(0, 0, ow, oh, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    PendingWriteBack w{dest, bytes, hashBytes(dest, bytes), pbo, glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0),
                       ow, oh, tw, th, layout, s_frameNo, false};
    s_writeBacks.push_back(w);
    (void)tex;
}

static void copyEfb(uint32_t ctrl) {
    GxTimer timer;
    GxTimer tc(&s_copySeconds);
    uint32_t src = g.bp[BP_COPY_SRC_TL], size = g.bp[BP_COPY_SRC_WH];
    int x = int(src & 0x3FF), y = int((src >> 10) & 0x3FF);
    int w = int(size & 0x3FF) + 1, h = int((size >> 10) & 0x3FF) + 1;
    const void* dest = g.copyDest;
    bool disp = (ctrl >> 14) & 1;
    bool clear = (ctrl >> 11) & 1;
    if (traceFile()) traceCopy(disp, x, y, w, h, dest, ctrl);
    // widescreen: a full-width copy takes the whole EFB, others the centred 4:3 part
    int gw = w;
    if (s_efbW != EFB_W) {
        if (x <= 0 && x + w >= EFB_W) {
            x = 0;
            w = s_efbW;
        } else if (s_stretch2D) {  // a fader's pieces of the frame: stretched like its drawing
            int r = int(float(x + w) * s_wide + 0.5f);
            x = int(float(x) * s_wide + 0.5f);
            w = r - x;
        } else {
            x += s_ox;
        }
    }
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
#ifndef SMS_GLES
    glDisable(GL_COLOR_LOGIC_OP);
#endif
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
#ifndef SMS_GLES
    glDisable(GL_CLIP_DISTANCE0);
    glDisable(GL_CLIP_DISTANCE0 + 1);
#endif
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    if (disp) {
        int scaledW = int(float(w) * s_scale + 0.5f);
        int scaledH = int(float(h) * s_scale + 0.5f);
        int scaledX = int(float(x) * s_scale + 0.5f);
        int scaledY = int(float(y) * s_scale + 0.5f);
        int scaledX2 = int(float(x + w) * s_scale + 0.5f);
        int scaledY2 = int(float(y + h) * s_scale + 0.5f);
        if (scaledW < 1) scaledW = 1;
        if (scaledH < 1) scaledH = 1;
        Xfb& xfb = s_xfbs[dest];
        if (!xfb.tex || xfb.w != scaledW || xfb.h != scaledH) {
            if (!xfb.tex) glGenTextures(1, &xfb.tex);
            glBindTexture(GL_TEXTURE_2D, xfb.tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, scaledW, scaledH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            xfb.w = scaledW;
            xfb.h = scaledH;
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, efbReadFbo(false));
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_tmpFbo);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, xfb.tex, 0);
        glBlitFramebuffer(scaledX, scaledY, scaledX2, scaledY2, 0, 0, scaledW, scaledH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        if (s_stereoOn) {  // the right eye's picture
            if (!xfb.texR || xfb.wR != scaledW || xfb.hR != scaledH) {
                if (!xfb.texR) glGenTextures(1, &xfb.texR);
                glBindTexture(GL_TEXTURE_2D, xfb.texR);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, scaledW, scaledH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                xfb.wR = scaledW;
                xfb.hR = scaledH;
            }
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s_eyeX ? s_efbFbo : s_efbFboR);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, xfb.texR, 0);
            glBlitFramebuffer(scaledX + s_eyeX, scaledY, scaledX2 + s_eyeX, scaledY2, 0, 0, scaledW, scaledH,
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
        } else if (xfb.texR) {  // 3D was turned off: the right eye shows the left's
            glDeleteTextures(1, &xfb.texR);
            xfb.texR = 0;
            xfb.wR = xfb.hR = 0;
        }
        s_vrWorldSeen = false;
        s_vrPartRect[0] = s_vrPartRect[2] = 0;
        if ((vrTable() || vrWindow()) && s_stereoOn) tableMask(scaledX, scaledY, scaledW, scaledH);
        if (vrImmersive() && s_stereoOn) eyeDepth(scaledX, scaledY, scaledW, scaledH);
        if (vrImmersive()) {  // the frame's HUD for its panel, and a clear target for the next
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, s_hudTexW);
            glBindSampler(1, 0);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, s_hudTex);
            glBindSampler(0, 0);
            glBindVertexArray(s_copyVao);
            // the veil, then the panel's picture without it
            glBindFramebuffer(GL_FRAMEBUFFER, s_hudVeilFbo);
            glViewport(0, 0, 1, 1);
            glUseProgram(s_hudVeilProg);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            glActiveTexture(GL_TEXTURE2);
            glBindTexture(GL_TEXTURE_2D, s_hudVeilTex);
            glBindSampler(2, 0);
            glActiveTexture(GL_TEXTURE0);
            glBindFramebuffer(GL_FRAMEBUFFER, s_hudPicFbo);
            glViewport(0, 0, s_hudW, s_hudH);
            glUseProgram(s_hudKeyProg);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            glBindVertexArray(s_vao);
            hudDumpCheck();
            glClearDepth(1.0);
            glDepthMask(GL_TRUE);
            for (int i = 0; i < 2; i++) {
                glBindFramebuffer(GL_FRAMEBUFFER, i ? s_hudFboW : s_hudFbo);
                glClearColor(float(i), float(i), float(i), float(i));
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            }
            glClearColor(0, 0, 0, 1);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_tmpFbo);
        }
        s_lastXfb = dest;
        s_stats.efbCopies++;
    } else {
        uint32_t fmt = ((ctrl >> 3) & 1) << 3 | ((ctrl >> 4) & 7);
        bool intensity = ((ctrl >> 15) & 3) == 3;
        bool zcopy = (g.bp[BP_PE_CONTROL] & 7) == 3;
        bool half = (ctrl >> 9) & 1;
        int ow = int(float(half ? w / 2 : w) * s_scale + 0.5f);
        int oh = int(float(half ? h / 2 : h) * s_scale + 0.5f);
        int tw = half ? gw / 2 : gw, th = half ? h / 2 : h;
        if (ow < 1) ow = 1;
        if (oh < 1) oh = 1;
        int cw = 0, chh = 0;
        GLuint tex = efbCopyLookup(dest, &cw, &chh);
        if (!tex || cw != ow || chh != oh) {
            if (!tex) glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, ow, oh, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        }
        uint32_t mode = fmt | (intensity ? 16u : 0u) | (zcopy ? 32u : 0u);
        // only a mirror's picture (drawn into a part of the EFB on a stage with a mirror) is read as one: the goop's
        // map and other work for textures stay as they were (Ricco Harbor's goop showed only from one place)
        efbCopyRegister(dest, tex, ow, oh, mode,
                        !(s_mirrorDrawn && !zcopy && !intensity && float(w) < 0.75f * float(EFB_W)));
        s_mirrorDrawn = false;
        efbReadFbo(zcopy);  // s_efbColor (s_efbDepth for a depth copy), sampled below, hold the current EFB
        glBindFramebuffer(GL_FRAMEBUFFER, s_tmpFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glViewport(0, 0, ow, oh);
        glUseProgram(s_copyProg);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, s_efbDepth);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, s_efbColor);
        const float pixelW = float(s_efbTexW);  // with both eyes in it, the left's half
        const float pixelH = float(s_efbTexH);  // the texture's (the drawn part is smaller with gx_dynres)
        const float left = floorf(float(x) * s_scale + 0.5f);
        const float top = floorf(float(y) * s_scale + 0.5f);
        const float right = floorf(float(x + w) * s_scale + 0.5f);
        const float bottom = floorf(float(y + h) * s_scale + 0.5f);
        float rect[4] = {left / pixelW, top / pixelH, (right - left) / pixelW, (bottom - top) / pixelH};
        glUniform4fv(s_copyURect, 1, rect);
        glUniform1i(s_copyUMode, GLint(mode));
        glUniform1i(s_copyUAlphaOne, (g.bp[BP_PE_CONTROL] & 7) != 1);
        glBindVertexArray(s_copyVao);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glBindVertexArray(s_vao);
        if (traceFile() && traceDir()) {  // the traced frame's copies as pictures (copy_<n>.pam, RGBA, bottom row first)
            static int s_copyNo = 0;
            char path[1024];
            snprintf(path, sizeof path, "%s/copy_%d.pam", traceDir(), s_copyNo);
            fprintf(traceFile(), "# copy picture %s %dx%d\n", path, ow, oh);
            s_copyNo++;
            std::vector<unsigned char> px(size_t(ow) * size_t(oh) * 4);
            glReadPixels(0, 0, ow, oh, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
            if (FILE* pf = fopen(path, "wb")) {
                fprintf(pf, "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", ow, oh);
                fwrite(px.data(), 1, px.size(), pf);
                fclose(pf);
            }
        }
        s_stats.efbCopies++;
        // R8 copies are the game's shared pollution map: Mario and NPCs
        // inspect its CPU bytes even with optional copy readbacks disabled.
        const uint32_t layout = copyLayout(fmt, zcopy);
        efbCopySetBytes(dest, texLevelBytes(layout, tw, th));
        writeBackCopy(dest, tex, ow, oh, tw, th, layout, !zcopy && fmt == 8);
        if (s_stereoOn) {  // the same copy from the right eye's EFB
            GLuint twin = efbCopyTwin(dest, ow, oh);
            glBindFramebuffer(GL_FRAMEBUFFER, s_tmpFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, twin, 0);
            glViewport(0, 0, ow, oh);
            glUseProgram(s_copyProg);
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, s_eyeX ? s_efbDepth : s_efbDepthR);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, s_eyeX ? s_efbColor : s_efbColorR);
            if (s_eyeX) {  // the EFB's right half
                rect[0] += float(s_eyeX) / pixelW;
                glUniform4fv(s_copyURect, 1, rect);
            }
            glBindVertexArray(s_copyVao);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            glBindVertexArray(s_vao);
        }
    }
    if (clear) clearRect(x, y, w, h);
    if (clear && disp) {  // the tabletop: the next frame's background (tableMask)
        const uint32_t ar = g.bp[BP_CLEAR_AR], gb = g.bp[BP_CLEAR_GB];
        s_tabBg[0] = float(ar & 255) / 255.0f;
        s_tabBg[1] = float((gb >> 8) & 255) / 255.0f;
        s_tabBg[2] = float(gb & 255) / 255.0f;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    if (clear) s_drawGen++;
    if (disp) {
        stereoFrame();
        resolveWriteBacks(false);
        hiresEndFrame();
        s_frameNo++;
#ifdef SMS_GLES
        pointsFrameShown();
#endif
        traceFrameAdvance();
        statsFrame();
        s_lastFrameStats = s_stats;
        s_stats.draws = s_stats.vertices = 0;
    }
}

void executeCopy(uint32_t ctrl) {
    if (!s_ready) return;
    flushBatch();
    glcInvalidate();  // copies, clears and write-backs set GL state directly
    pixMetricPause();
    struct Resume { ~Resume() { pixMetricResume(); } } resume;
    const void* dest = g.copyDest;
    bool disp = (ctrl >> 14) & 1;
    copyEfb(ctrl);
    // presenting (the hook) is timed apart from sms_gx: GXPC_GetTimes
    if (disp && g_displayCopyHook) g_displayCopyHook(dest);
}

}  // namespace gx

using namespace gx;

extern "C" {

int GXPC_Init(GXPCGetProcFn getProc, int efbScale) {
    if (!gl::load(getProc)) return 0;
    initPixelMetrics(getProc);
    resetState();
    rendererInit(efbScale);
    return glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
}

void GXPC_PrepareStage(int stage) {
    if (!s_ready) return;
    flushBatch();
    glcInvalidate();
    shaderPrepareStage(stage);
}

void GXPC_Shutdown(void) {
    if (!s_ready) return;
    shutdownPixelMetrics();
    textureShutdown();
    shaderShutdown();
    if (s_overlayTex) glDeleteTextures(1, &s_overlayTex);
    if (s_overlayProg) glDeleteProgram(s_overlayProg);
    s_overlayTex = s_overlayProg = 0;
    for (auto& kv : s_xfbs) {
        glDeleteTextures(1, &kv.second.tex);
        if (kv.second.texR) glDeleteTextures(1, &kv.second.texR);
    }
    s_xfbs.clear();
    s_ready = false;
}

void GXPC_InvalidateRange(const void* p, uint32_t size) {
    textureCpuWrote(p, size);
}

}  // extern "C"

namespace gx {
// GXPeekARGB/GXPeekZ: the sun's lens-flare test peeks 17 depths a frame and
// Mario's occlusion test one colour. Peeks with no drawing in between form a
// group; the first peek of a group starts an asynchronous read of the whole
// buffer, and the group is answered from the same group's read one frame
// earlier (synchronously the first time a group appears).
enum { kPeekGroups = 8 };
struct PeekSnap {
    GLuint pbo = 0;
    GLsync fence = 0;
    uint32_t frame = ~0u;
    const uint8_t* map = nullptr;
};
static PeekSnap s_peek[2][kPeekGroups][2];  // [frame parity][group][colour, depth]
static uint32_t s_peekDrawGen = ~0u, s_peekFrame = ~0u, s_peekIssued = 0;
static int s_peekGroup = -1;

static uint32_t peekSync(int x, int y, bool depth) {
    glcInvalidate();
    GxTimer tw(&s_waitSeconds);
    s_syncReads++;
    uint32_t v = 0;
    uint8_t px[4] = {0, 0, 0, 0};
    glBindFramebuffer(GL_FRAMEBUFFER, efbReadFbo(depth));
    if (depth) {
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(int(float(x) * s_scale + 0.5f), int(float(y) * s_scale + 0.5f), 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, &v);
        return v;
    }
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(int(float(x) * s_scale + 0.5f), int(float(y) * s_scale + 0.5f), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    return uint32_t(px[0]) | uint32_t(px[1]) << 8 | uint32_t(px[2]) << 16 | uint32_t(px[3]) << 24;
}

// A frame's peek snapshot is read at 1x: with a larger EFB scale the EFB is
// first blitted (nearest) into this buffer, so a read stays 1.3 MiB.
static GLuint s_peekFbo, s_peekColor, s_peekDepth;

static GLuint peekSource() {
    if (s_scale == 1.0f) return efbReadFbo();
    if (!s_peekFbo) {
        glGenRenderbuffers(1, &s_peekColor);
        glBindRenderbuffer(GL_RENDERBUFFER, s_peekColor);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, s_efbW, EFB_H);
        glGenRenderbuffers(1, &s_peekDepth);
        glBindRenderbuffer(GL_RENDERBUFFER, s_peekDepth);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, s_efbW, EFB_H);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        glGenFramebuffers(1, &s_peekFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, s_peekFbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s_peekColor);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, s_peekDepth);
    }
    glDisable(GL_SCISSOR_TEST);
    const GLuint src = efbReadFbo();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_peekFbo);
    const int W = int(float(s_efbW) * s_scale + 0.5f);
    const int H = int(float(EFB_H) * s_scale + 0.5f);
    glBlitFramebuffer(0, 0, W, H, 0, 0, s_efbW, EFB_H,
                      GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    return s_peekFbo;
}

#ifdef SMS_GLES
// GLES answers peeks without reading the EFB back. Reading it back where the
// game peeks made Adreno's driver flush the half-drawn frame: Mario's
// occlusion test and the sun's 17 lens-flare probes took 3 to 7 ms of a
// 16.7 ms frame, which is why SMS_FAST_PEEK (constant answers) is the ARM
// default. Instead a peek draws just its pixel, on the GPU, into a slot of a
// storage buffer of its frame, read once a fence after the frame has passed.
// A peek is answered from the latest frame read: that frame's value for the
// same pixel, or else for the peek in the same place in its order (as the
// snapshots answer from the frame before). Only a peek with neither waits.
// SMS_GX_PEEK_POINTS=0 keeps the snapshots. Adapted from chasem-dev/sms-pc-port
// 0e832d4 (MIT, third_party/chasem-pc-port).
enum { kPointSlots = 64, kPointFrames = 3 };
struct PointFrame {
    uint32_t frame = ~0u;
    int used = 0;
    int16_t x[kPointSlots], y[kPointSlots];
    bool depth[kPointSlots];
    GLuint buffer = 0;  // kPointSlots values, then one for peeks past them
    GLsync fence = 0;   // after the frame's peeks
    bool read = false;  // value holds the buffer's
    uint32_t value[kPointSlots];
};
static PointFrame s_points[kPointFrames];
static GLuint s_pointProg, s_pointTex, s_pointFbo;
static GLint s_pointUSrc, s_pointUSlot, s_pointUDepth;
static int s_pointState = 0;  // 1 ready, -1 unavailable (the snapshots answer), 0 not tried
static uint32_t s_pointAnswerFrame = ~0u;
static const PointFrame* s_pointAnswers = nullptr;
static const GLbitfield kBufferUpdateBarrier = 0x00000200;  // GL_BUFFER_UPDATE_BARRIER_BIT

// The value is the texel as peekSync reads it: R, G, B, A bytes, or the
// depth as a 32-bit unsigned integer.
static const char* kPointFs = R"(#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(std430, binding = 1) buffer SmsPeeks { uint u_values[]; };
uniform sampler2D u_color;
uniform sampler2D u_depth;
uniform ivec2 u_src;
uniform int u_slot;
uniform int u_isDepth;
layout(location = 0) out vec4 o_color;
void main() {
  uint v;
  if (u_isDepth != 0) {
    v = uint(clamp(texelFetch(u_depth, u_src, 0).r, 0.0, 1.0) * 16777215.0) << 8;
  } else {
    uvec4 c = uvec4(round(clamp(texelFetch(u_color, u_src, 0), 0.0, 1.0) * 255.0));
    v = c.r | (c.g << 8) | (c.b << 16) | (c.a << 24);
  }
  u_values[u_slot] = v;
  o_color = vec4(0.0);
}
)";

static bool pointsReady() {
    if (s_pointState) return s_pointState > 0;
    s_pointState = -1;
    if (const char* e = getenv("SMS_GX_PEEK_POINTS"))
        if (!atoi(e)) return false;
    if (!s_metricStorage || !s_metricBarrier) {
        logmsg("peeks: no fragment storage buffers, reading the EFB back");
        return false;
    }
    std::string vs = kCopyVs;
    vs.replace(0, vs.find('\n'), "#version 310 es");  // one GLSL ES version per program
    s_pointProg = compileProgram(vs.c_str(), kPointFs);
    GLint linked = 0;
    glGetProgramiv(s_pointProg, GL_LINK_STATUS, &linked);
    if (!linked) {
        logmsg("peeks: the point shader did not link, reading the EFB back");
        return false;
    }
    glUseProgram(s_pointProg);
    glUniform1i(glGetUniformLocation(s_pointProg, "u_color"), 0);
    glUniform1i(glGetUniformLocation(s_pointProg, "u_depth"), 1);
    s_pointUSrc = glGetUniformLocation(s_pointProg, "u_src");
    s_pointUSlot = glGetUniformLocation(s_pointProg, "u_slot");
    s_pointUDepth = glGetUniformLocation(s_pointProg, "u_isDepth");
    glGenTextures(1, &s_pointTex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s_pointTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &s_pointFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s_pointFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s_pointTex, 0);
    const bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    if (!complete) {
        logmsg("peeks: the point framebuffer is incomplete, reading the EFB back");
        return false;
    }
    for (PointFrame& p : s_points) {
        glGenBuffers(1, &p.buffer);
        glBindBuffer(kMetricStorage, p.buffer);
        glBufferData(kMetricStorage, (kPointSlots + 1) * 4, nullptr, GL_DYNAMIC_READ);
    }
    glBindBuffer(kMetricStorage, 0);
    s_pointState = 1;
    logmsg("peeks: drawn into a storage buffer, answered a frame later");
    return true;
}

static void drawPoint(const PointFrame& p, int slot, int x, int y, bool depth) {
    efbReadFbo(depth);  // with MSAA: s_efbColor/s_efbDepth hold the current EFB
    const GLint src[2] = {std::min(int(float(x) * s_scale + 0.5f), int(float(s_efbW) * s_scale + 0.5f) - 1),
                          std::min(int(float(y) * s_scale + 0.5f), int(float(EFB_H) * s_scale + 0.5f) - 1)};
    glBindFramebuffer(GL_FRAMEBUFFER, s_pointFbo);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glViewport(0, 0, 1, 1);
    glUseProgram(s_pointProg);
    glActiveTexture(GL_TEXTURE0);
    glBindSampler(0, 0);
    glBindTexture(GL_TEXTURE_2D, s_efbColor);
    glActiveTexture(GL_TEXTURE1);
    glBindSampler(1, 0);
    glBindTexture(GL_TEXTURE_2D, s_efbDepth);
    glUniform2iv(s_pointUSrc, 1, src);
    glUniform1i(s_pointUSlot, slot);
    glUniform1i(s_pointUDepth, depth ? 1 : 0);
    glBindBufferBase(kMetricStorage, 1, p.buffer);
    glBindVertexArray(s_copyVao);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(s_vao);
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
}

// Copies a frame's values out of its buffer once its fence has passed (or,
// with `wait`, once it does).
static bool readPoints(PointFrame& p, bool wait) {
    if (p.read) return true;
    if (!p.fence) return false;
    const GLenum r = glClientWaitSync(p.fence, wait ? GL_SYNC_FLUSH_COMMANDS_BIT : 0, wait ? 1000000000ull : 0);
    if (r != GL_ALREADY_SIGNALED && r != GL_CONDITION_SATISFIED) return false;
    glDeleteSync(p.fence);
    p.fence = 0;
    glBindBuffer(kMetricStorage, p.buffer);
    const void* m = glMapBufferRange(kMetricStorage, 0, GLsizeiptr(p.used) * 4, GL_MAP_READ_BIT);
    if (m) {
        memcpy(p.value, m, size_t(p.used) * 4);
        glUnmapBuffer(kMetricStorage);
    }
    glBindBuffer(kMetricStorage, 0);
    p.read = m != nullptr;
    return p.read;
}

// The frame this frame's peeks are answered from: the last one whose values
// are in without waiting, else the oldest kept, waited for.
static const PointFrame* pointAnswers() {
    if (s_pointAnswerFrame == s_frameNo) return s_pointAnswers;
    s_pointAnswerFrame = s_frameNo;
    s_pointAnswers = nullptr;
    for (uint32_t back = 1; back < kPointFrames; back++) {
        PointFrame& p = s_points[(s_frameNo - back) % kPointFrames];
        if (p.frame == s_frameNo - back && readPoints(p, false)) return s_pointAnswers = &p;
    }
    for (uint32_t back = kPointFrames - 1; back >= 1; back--) {
        PointFrame& p = s_points[(s_frameNo - back) % kPointFrames];
        if (p.frame == s_frameNo - back && readPoints(p, true)) return s_pointAnswers = &p;
    }
    return nullptr;
}

static uint32_t pointPeek(int x, int y, bool depth) {
    PointFrame& cur = s_points[s_frameNo % kPointFrames];
    if (cur.frame != s_frameNo) {
        if (cur.fence) glDeleteSync(cur.fence);
        cur.fence = 0;
        cur.frame = s_frameNo;
        cur.used = 0;
        cur.read = false;
    }
    const int index = cur.used;
    if (index < kPointSlots) {
        cur.x[index] = int16_t(x);
        cur.y[index] = int16_t(y);
        cur.depth[index] = depth;
        cur.used++;
    }
    const int slot = std::min(index, int(kPointSlots));
    drawPoint(cur, slot, x, y, depth);
    if (asyncReads())
        if (const PointFrame* p = pointAnswers()) {
            for (int i = 0; i < p->used; i++)
                if (p->depth[i] == depth && p->x[i] == x && p->y[i] == y) return p->value[i];
            if (index < p->used && p->depth[index] == depth) return p->value[index];
        }
    // nothing earlier to answer from: this peek's own value
    GxTimer tw(&s_waitSeconds);
    s_syncReads++;
    s_metricBarrier(kBufferUpdateBarrier);
    glBindBuffer(kMetricStorage, cur.buffer);
    uint32_t v = 0;
    if (const void* m = glMapBufferRange(kMetricStorage, GLintptr(slot) * 4, 4, GL_MAP_READ_BIT)) {
        memcpy(&v, m, 4);
        glUnmapBuffer(kMetricStorage);
    }
    glBindBuffer(kMetricStorage, 0);
    return v;
}

// The display copy: a fence after the peeks of the frame just shown.
static void pointsFrameShown() {
    if (s_pointState <= 0) return;
    PointFrame& p = s_points[(s_frameNo - 1) % kPointFrames];
    if (p.frame != s_frameNo - 1 || !p.used || p.fence || p.read) return;
    s_metricBarrier(kBufferUpdateBarrier);
    p.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
}
#endif

// Returns the raw texel: RGBA bytes packed little-endian, or the 32-bit depth.
static uint32_t peekRaw(int x, int y, bool depth) {
    if (s_efbW != EFB_W && x >= 0) x = int((float(x) + 0.5f) * s_wide);  // the game camera's coordinates: stretched
    flushBatch();
    glcInvalidate();
    GxTimer tp(&s_peekSeconds);
#ifdef SMS_GLES
    if (x >= 0 && y >= 0 && x < s_efbW && y < EFB_H && pointsReady()) return pointPeek(x, y, depth);
#endif
    if (!asyncReads() || x < 0 || y < 0 || x >= s_efbW || y >= EFB_H) return peekSync(x, y, depth);
    if (s_peekDrawGen != s_drawGen || s_peekFrame != s_frameNo) {
        if (s_peekFrame != s_frameNo) s_peekGroup = -1;
        s_peekGroup++;
        s_peekDrawGen = s_drawGen;
        s_peekFrame = s_frameNo;
        s_peekIssued = 0;
    }
    if (s_peekGroup >= kPeekGroups) return peekSync(x, y, depth);
    const GLsizeiptr bytes = GLsizeiptr(s_efbW) * EFB_H * 4;
    int cur = s_frameNo & 1, t = depth ? 1 : 0;
    if (!(s_peekIssued & (1u << t))) {
        s_peekIssued |= 1u << t;
        PeekSnap& now = s_peek[cur][s_peekGroup][t];
        if (!now.pbo) glGenBuffers(1, &now.pbo);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, now.pbo);
        if (now.map) {
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
            now.map = nullptr;
        }
        if (now.fence) glDeleteSync(now.fence);
        glBufferData(GL_PIXEL_PACK_BUFFER, bytes, nullptr, GL_STREAM_READ);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, peekSource());
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        if (depth) glReadPixels(0, 0, s_efbW, EFB_H, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
        else glReadPixels(0, 0, s_efbW, EFB_H, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
        now.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        now.frame = s_frameNo;
    }
    PeekSnap& prev = s_peek[cur ^ 1][s_peekGroup][t];
    if (prev.pbo && prev.frame + 1 == s_frameNo) {
        if (!prev.map) {
            GxTimer tw(&s_waitSeconds);
            glClientWaitSync(prev.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, prev.pbo);
            prev.map = static_cast<const uint8_t*>(glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, bytes, GL_MAP_READ_BIT));
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        }
        if (prev.map) {
            uint32_t v;
            memcpy(&v, prev.map + (size_t(y) * s_efbW + x) * 4, 4);
            return v;
        }
    }
    return peekSync(x, y, depth);
}

static bool fastPeekEnabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("SMS_FAST_PEEK");
        if (e) on = atoi(e) != 0;
        else {
#if defined(__aarch64__) || defined(__arm__)
            on = 1;
#else
            on = 0;
#endif
        }
    }
    return on != 0;
}

uint32_t peekColor(int x, int y) {
    if (fastPeekEnabled()) return 0x10000000;
    uint32_t p = peekRaw(x, y, false);
    uint32_t c = (p >> 24) << 24 | (p & 0xFF) << 16 | ((p >> 8) & 0xFF) << 8 | ((p >> 16) & 0xFF);
    if (FILE* f = traceFile()) fprintf(f, "  GXPeekARGB(%d,%d) = %08X\n", x, y, c);
    return c;
}
uint32_t peekZ(int x, int y) {
    if (fastPeekEnabled()) return 0x00FFFFFF;
    uint32_t v = peekRaw(x, y, true);
    if (FILE* f = traceFile()) fprintf(f, "  GXPeekZ(%d,%d) = %06X\n", x, y, v >> 8);
    return v >> 8;
}
}  // namespace gx

extern "C" {

// The cutscene frame (SMS_CUTSCENE_FRAME=<image>) while a movie plays
// (GXPC_SetBackdropMovie). The image, scaled to cover the window, fills the
// bars beside the picture's 4:3 middle (the game draws movies into its
// widened frame too, so the bars are part of the picture). A movie may have
// its own, overlay_<movie>.png beside it: that one is laid over everything
// with its transparency, so it can also cover bars inside the movie itself
// (Entrance has them at the top and bottom). Either may have a _20x9 version
// for screens wider than 2:1 (backdropImageFor).
struct BackdropImage {
    GLuint tex = 0;
    int w = 0, h = 0;
    bool tried = false;
};
static std::unordered_map<std::string, BackdropImage> s_backdrops;
static std::string s_backdropMovie;
static bool s_backdropOn = false;
static GLuint s_backdropProg = 0;
static GLint s_backdropUFlip = -1, s_backdropUAlpha = -1;
// it fades in when a movie starts and out when it ends
static const double kBackdropFade = 0.3;  // seconds
static double s_fadeT0 = 0;
static float s_fadeFrom = 0;
static bool s_fadingOut = false;
static int s_lastKeepX = 0, s_lastKeepW = 0;

static double backdropClock() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static float backdropAlpha() {
    const double t = backdropClock() - s_fadeT0;
    if (s_backdropOn) return float(std::min(1.0, t / kBackdropFade));
    if (s_fadingOut) return float(std::max(0.0, double(s_fadeFrom) * (1.0 - t / kBackdropFade)));
    return 0.0f;
}

extern "C" void GXPC_SetBackdropMovie(const char* ownOverlay) {
    if (ownOverlay) {
        if (!s_backdropOn) s_fadeT0 = backdropClock();
        s_backdropOn = true;
        s_fadingOut = false;
        s_backdropMovie = ownOverlay;
    } else if (s_backdropOn) {  // the movie's frame stays while it fades out
        s_fadeFrom = backdropAlpha();
        s_backdropOn = false;
        s_fadingOut = true;
        s_fadeT0 = backdropClock();
    }
}
extern "C" void GXPC_SetBackdropActive(int on) { GXPC_SetBackdropMovie(on ? "" : nullptr); }
extern "C++" {
namespace gx {
bool moviePlaying() { return s_backdropOn; }
}  // namespace gx
}
// the movie's width in the game's 640-wide units (more when it is drawn
// across the widened frame), so the frame goes only beside it
static float s_movieWidth = 640.0f;
extern "C" void GXPC_SetMovieWidth(float width) { s_movieWidth = width > 0 ? width : 640.0f; }

static const BackdropImage* backdropImage(const std::string& path) {
    BackdropImage& b = s_backdrops[path];
    if (b.tried) return b.tex ? &b : nullptr;
    b.tried = true;
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return nullptr;
    std::vector<uint8_t> rgba;
    if (!loadImageRgba(path.c_str(), rgba, b.w, b.h)) {
        logmsg("cutscene frame: cannot read %s (a PNG is needed)", path.c_str());
        return nullptr;
    }
    glGenTextures(1, &b.tex);
    glBindTexture(GL_TEXTURE_2D, b.tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, b.w, b.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    logmsg("cutscene frame: %s (%dx%d)", path.c_str(), b.w, b.h);
    return &b;
}

// On a screen wider than about 2:1 an image's _20x9 version (overlay_20x9.png
// beside overlay.png), when there is one; otherwise the image itself.
static const BackdropImage* backdropImageFor(const std::string& path, int winW, int winH) {
    if (winW * 1 > winH * 2) {
        const size_t dot = path.rfind('.');
        const std::string wide = dot == std::string::npos ? path + "_20x9"
                                                          : path.substr(0, dot) + "_20x9" + path.substr(dot);
        if (const BackdropImage* b = backdropImage(wide)) return b;
    }
    return backdropImage(path);
}

static void drawBackdrop(int winW, int winH, int keepX, int keepW) {
    if (!s_backdropOn && !s_fadingOut) return;
    const float alpha = backdropAlpha();
    if (s_backdropOn) {
        s_lastKeepX = keepX;
        s_lastKeepW = keepW;
    } else {  // fading out after the movie: where the movie was
        if (alpha <= 0.0f) {
            s_fadingOut = false;
            return;
        }
        keepX = s_lastKeepX;
        keepW = s_lastKeepW;
    }
    const char* frame = getenv("SMS_CUTSCENE_FRAME");
    if (!frame || !*frame || !strcmp(frame, "0")) return;
    const BackdropImage* img = nullptr;
    bool own = false;
    if (!s_backdropMovie.empty() && (img = backdropImageFor(s_backdropMovie, winW, winH)))
        own = true;
    else
        img = backdropImageFor(frame, winW, winH);
    if (!img) return;
    if (!own && keepX <= 0 && keepX + keepW >= winW) return; // no bars beside the picture
    if (!s_backdropProg) {
#ifdef SMS_GLES
        static const char* fs = R"(#version 300 es
precision mediump float;
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
void main() { vec4 c = texture(u_tex, v_uv); o_color = vec4(c.rgb, c.a * u_alpha); }
)";
#else
        static const char* fs = R"(#version 330 core
uniform sampler2D u_tex;
uniform float u_alpha;
in vec2 v_uv;
out vec4 o_color;
void main() { vec4 c = texture(u_tex, v_uv); o_color = vec4(c.rgb, c.a * u_alpha); }
)";
#endif
        s_backdropProg = compileProgram(kPostVs, fs);
        glUseProgram(s_backdropProg);
        glUniform1i(glGetUniformLocation(s_backdropProg, "u_tex"), 0);
        s_backdropUFlip = glGetUniformLocation(s_backdropProg, "u_flip");
        s_backdropUAlpha = glGetUniformLocation(s_backdropProg, "u_alpha");
    }
    // cover the window, keeping the image's shape; a movie's own overlay is
    // made with the movie at its full height, so it goes at the window's
    // height (on a phone wider than the overlay, cover would cut its top and
    // bottom off and move its frame away from the movie's edges); the
    // sides are filled with a plain blue (a wider overlay, 20:9, fills them itself)
    const float k = own ? float(winH) / float(img->h)
                        : std::max(float(winW) / float(img->w), float(winH) / float(img->h));
    const int dw = int(float(img->w) * k + 0.5f), dh = int(float(img->h) * k + 0.5f);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glBindSampler(0, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindVertexArray(s_copyVao);
    glUseProgram(s_backdropProg);
    glUniform1i(s_backdropUFlip, 1);  // the image's row 0 is its top
    glUniform1f(s_backdropUAlpha, alpha);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    const int ownX = (winW - dw) / 2;
    if (own && ownX > 0) {  // the strips beside the movie's own overlay
        glEnable(GL_SCISSOR_TEST);
        glClearColor(0.12f * alpha, 0.53f * alpha, 0.84f * alpha, 1.0f);
        glScissor(0, 0, ownX, winH);
        glClear(GL_COLOR_BUFFER_BIT);
        glScissor(ownX + dw, 0, std::max(0, winW - ownX - dw), winH);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        glClearColor(0, 0, 0, 1);
    }
    glViewport(ownX, (winH - dh) / 2, dw, dh);
    glBindTexture(GL_TEXTURE_2D, img->tex);
    if (own) {  // over everything, with its transparency
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    } else {    // the bars beside the picture
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, std::max(0, keepX), winH);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glScissor(keepX + keepW, 0, std::max(0, winW - keepX - keepW), winH);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glDisable(GL_SCISSOR_TEST);
    }
    glDisable(GL_BLEND);
    glBindVertexArray(s_vao);
}

int GXPC_PresentXFB(const void* xfb, int winW, int winH) {
    flushBatch();
    glcInvalidate();
    if (!xfb) xfb = s_lastXfb;
    auto it = s_xfbs.find(xfb);
    if (it == s_xfbs.end()) return 0;
    const Xfb& x = it->second;
    // letterbox to 4:3, or to the widened aspect
    float aspect = 4.0f / 3.0f * float(s_efbW) / float(EFB_W);
    int vw = winW, vh = winH;
    if (s_post.aspect != 1 && !g_presentStretch) {
        if (float(vw) > float(vh) * aspect) vw = int(float(vh) * aspect + 0.5f);
        else vh = int(float(vw) / aspect + 0.5f);
    }
    const int baseH = int(float(x.h) / s_scale + 0.5f);  // the picture's height at the GameCube's resolution
    if (s_post.aspect == 2 && baseH > 0 && vh >= baseH && !g_presentStretch) {
        vh = vh / baseH * baseH;
        vw = int(float(vh) * aspect + 0.5f);
    }
    // A movie's frame is 448 lines that the 4:3 mapping above shows as 480,
    // so its picture would come out 7 % too narrow. Movies are shown with
    // square pixels instead, at the window's height: the picture keeps its
    // shape and the widened frame's empty sides go past the window's edges.
    int keepW = std::min(vw, int(float(vh) * 4.0f / 3.0f + 0.5f));  // the movie's width
    if (s_backdropOn && s_post.aspect == 0 && x.h > 0 && !g_presentStretch) {
        vh = winH;
        vw = int(float(x.w) * float(winH) / float(x.h) + 0.5f);
        keepW = std::min(vw, int(float(vw) * s_movieWidth / float(s_efbW) + 0.5f));  // its share of the frame's width
    }
    int ox = (winW - vw) / 2, oy = (winH - vh) / 2;
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, g_presentFbo);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    postPresent(g_presentEye == 1 && x.texR ? x.texR : x.tex, x.w, x.h, ox, oy, vw, vh);
    drawBackdrop(winW, winH, ox + (vw - keepW) / 2, keepW);
    glViewport(0, 0, winW, winH);
    // Framebuffer 0 stays bound through the swap: macOS presents nothing
    // (a black window) if an FBO is bound at SDL_GL_SwapWindow.
    // GXPC_EndPresent restores the EFB.
    glBindFramebuffer(GL_FRAMEBUFFER, g_presentFbo);
    memset(&s_stats, 0, sizeof(s_stats));
    return 1;
}

void GXPC_EndPresent(void) {
    if (s_ready) glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
}

void GXPC_ReadEFB(uint8_t* rgba, int* w, int* h) {
    flushBatch();
    glcInvalidate();
    *w = int(float(s_efbW) * s_scale + 0.5f);
    *h = int(float(EFB_H) * s_scale + 0.5f);
    if (!rgba) return;
    glBindFramebuffer(GL_FRAMEBUFFER, efbReadFbo(false));
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, *w, *h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
}

int GXPC_ReadXFB(const void* xfb, uint8_t* rgba, int* w, int* h) {
    flushBatch();
    glcInvalidate();
    if (!xfb) xfb = s_lastXfb;
    auto it = s_xfbs.find(xfb);
    if (it == s_xfbs.end()) return 0;
    *w = it->second.w;
    *h = it->second.h;
    if (!rgba) return 1;
    glBindFramebuffer(GL_FRAMEBUFFER, s_tmpFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, it->second.tex, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, *w, *h, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    glBindFramebuffer(GL_FRAMEBUFFER, s_efbFbo);
    return 1;
}

void GXPC_GetLastFrameStats(GXPCStats* out) {
    *out = s_lastFrameStats;
    out->shaderCompiles = g_statShaderCompiles;
    out->textureUploads = g_statTexUploads;
}

void GXPC_SetStereoFocus(float depth) { s_stFocusRaw = depth; }

void GXPC_SetHud(int on) {
    if (s_stereoOn && s_hudStereo != (on != 0)) flushBatch();
    s_hudStereo = on != 0;
    if (!s_hudEdges || s_hud == (on != 0)) return;
    flushBatch();
    s_hud = on != 0;
    s_hudPanes.clear();
    s_hudAnchor = -1.0f;
}

// Anchor on the outermost pane that is a piece, not a container; the batch
// queued so far keeps its mapping when the anchor moves to another side.
static void hudReanchor() {
    float now = -1.0f;
    for (const HudPane& p : s_hudPanes) {
        if (p.x2 - p.x1 < float(EFB_W) * 3 / 4) {
            now = (p.x1 + p.x2) / 2;
            break;
        }
    }
    if (now == s_hudAnchor) return;
    if (now < 0.0f || s_hudAnchor < 0.0f || hudOffset(now) != hudOffset(s_hudAnchor)) flushBatch();
    s_hudAnchor = now;
}

void GXPC_HudPaneBegin(float x1, float x2) {
    if (!s_hud) return;
    s_hudPanes.push_back({std::min(x1, x2), std::max(x1, x2)});
    hudReanchor();
}

void GXPC_HudPaneEnd(void) {
    if (!s_hud || s_hudPanes.empty()) return;
    s_hudPanes.pop_back();
    hudReanchor();
}

void GXPC_SetStretch2D(int on) {
    if (s_efbW == EFB_W || s_stretch2D == (on != 0)) return;
    flushBatch();  // what was queued keeps its own mapping
    s_stretch2D = on != 0;
}

void GXPC_SetWide2D(int on) {
    if (s_efbW == EFB_W || s_wide2D == (on != 0)) return;
    flushBatch();
    s_wide2D = on != 0;
}

void GXPC_SetWidescreen(float widthOver43) {
    if (s_ready) return;  // the EFB size is fixed once it exists
    s_wide = widthOver43 > 1.0f ? widthOver43 : 1.0f;
}
float GXPC_GetWidescreen(void) { return s_wide; }

double GXPC_GxSeconds(void) { return s_gxSeconds + g_decodeSeconds; }

void GXPC_GetTimes(GXPCTimes* out) {
    out->gx = s_gxSeconds + g_decodeSeconds;
    out->vertices = g_decodeSeconds;
    out->draws = g_flushSeconds - s_texSeconds;
    out->textures = s_texSeconds;
    out->copies = s_copySeconds;
    out->peeks = s_peekSeconds;
    out->gpuWait = s_waitSeconds;
    out->present = g_presentSeconds;
    out->swap = g_swapSeconds;
    out->idle = s_idleClock ? s_idleClock() : 0;
}

void GXPC_SetDetailedTimers(int on) { g_gxStats = on || statsEnv(); }
void GXPC_SetIdleClock(double (*idleSeconds)(void)) { s_idleClock = idleSeconds; }

// Multiplies the alpha of the following GXPC_DrawOverlay calls (touch controls
// fading out); 1 draws them as they are.
void GXPC_SetOverlayAlpha(float alpha) { s_overlayAlpha = alpha < 0 ? 0 : alpha > 1 ? 1 : alpha; }

// Images drawn with GXPC_DrawOverlayStatic (the touch controls' sprites),
// uploaded once each: they are the same every frame, and uploading them all
// again each frame cost about 5 ms per frame on a Shield TV.
struct StaticOverlay {
    GLuint tex;
    int w, h;
};
static std::unordered_map<const uint8_t*, StaticOverlay> s_staticOverlays;

static void drawOverlay(const uint8_t* rgba, int w, int h, int x, int y, int scale, int winW, int winH, bool cached);

void GXPC_DrawOverlay(const uint8_t* rgba, int w, int h, int x, int y, int scale, int winW, int winH) {
    drawOverlay(rgba, w, h, x, y, scale, winW, winH, false);
}

void GXPC_DrawOverlayStatic(const uint8_t* rgba, int w, int h, int x, int y, int scale, int winW, int winH) {
    drawOverlay(rgba, w, h, x, y, scale, winW, winH, true);
}

void GXPC_ForgetOverlayCache(void) {
    if (s_staticOverlays.empty()) return; // also before GL is up: nothing to free
    for (auto& kv : s_staticOverlays) {
        glDeleteTextures(1, &kv.second.tex);
        glcForgetTexture(kv.second.tex);
    }
    s_staticOverlays.clear();
}

}  // extern "C"

static void drawOverlay(const uint8_t* rgba, int w, int h, int x, int y, int scale, int winW, int winH, bool cached) {
    if (!s_ready || !rgba || w <= 0 || h <= 0) return;
    flushBatch();
    glcInvalidate();
    // glBlitFramebuffer ignores alpha, so draw the panel with source-alpha blending.
    if (!s_overlayProg) {
#ifdef SMS_GLES
        static const char* vs = R"(#version 300 es
precision highp float;
precision highp int;
uniform vec4 u_rect;
uniform vec2 u_window;
out vec2 v_uv;
void main() {
    vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    v_uv = vec2(p.x, 1.0 - p.y);
    gl_Position = vec4((u_rect.xy + p * u_rect.zw) / u_window * 2.0 - 1.0, 0.0, 1.0);
}
)";
        static const char* fs = R"(#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_color;
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
uniform float u_alpha;
void main() { o_color = texture(u_color, v_uv) * vec4(1.0, 1.0, 1.0, u_alpha); }
)";
#else
        static const char* vs = R"(#version 330 core
uniform vec4 u_rect;
uniform vec2 u_window;
out vec2 v_uv;
void main() {
    vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    v_uv = vec2(p.x, 1.0 - p.y);
    gl_Position = vec4((u_rect.xy + p * u_rect.zw) / u_window * 2.0 - 1.0, 0.0, 1.0);
}
)";
        static const char* fs = R"(#version 330 core
uniform sampler2D u_color;
in vec2 v_uv;
out vec4 o_color;
uniform float u_alpha;
void main() { o_color = texture(u_color, v_uv) * vec4(1.0, 1.0, 1.0, u_alpha); }
)";
#endif
        s_overlayProg = compileProgram(vs, fs);
        s_overlayRect = glGetUniformLocation(s_overlayProg, "u_rect");
        s_overlayWindow = glGetUniformLocation(s_overlayProg, "u_window");
        s_overlayColor = glGetUniformLocation(s_overlayProg, "u_color");
        s_overlayUAlpha = glGetUniformLocation(s_overlayProg, "u_alpha");
    }
    GLint activeUnit = 0, boundTex = 0, rowLength = 0, unpackAlign = 4;
    GLint program = 0, vao = 0, drawFbo = 0, viewport[4], colorMask[4];
    GLint blend = 0, depth = 0, stencil = 0, cull = 0, scissor = 0;
#ifndef SMS_GLES
    GLint logic = 0, clip0 = 0, clip1 = 0;
#endif
    GLint srcRGB = 0, dstRGB = 0, srcAlpha = 0, dstAlpha = 0, eqRGB = 0, eqAlpha = 0;
    glGetIntegerv(GL_ACTIVE_TEXTURE, &activeUnit);
    glActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &boundTex);
    glGetIntegerv(GL_UNPACK_ROW_LENGTH, &rowLength);
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &unpackAlign);
    glGetIntegerv(GL_CURRENT_PROGRAM, &program);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFbo);
    glGetIntegerv(GL_VIEWPORT, viewport);
    glGetIntegerv(GL_COLOR_WRITEMASK, colorMask);
    glGetIntegerv(GL_BLEND, &blend);
    glGetIntegerv(GL_DEPTH_TEST, &depth);
    glGetIntegerv(GL_STENCIL_TEST, &stencil);
    glGetIntegerv(GL_CULL_FACE, &cull);
    glGetIntegerv(GL_SCISSOR_TEST, &scissor);
#ifndef SMS_GLES
    glGetIntegerv(GL_COLOR_LOGIC_OP, &logic);
    glGetIntegerv(GL_CLIP_DISTANCE0, &clip0);
    glGetIntegerv(GL_CLIP_DISTANCE1, &clip1);
#endif
    glGetIntegerv(GL_BLEND_SRC_RGB, &srcRGB);
    glGetIntegerv(GL_BLEND_DST_RGB, &dstRGB);
    glGetIntegerv(GL_BLEND_SRC_ALPHA, &srcAlpha);
    glGetIntegerv(GL_BLEND_DST_ALPHA, &dstAlpha);
    glGetIntegerv(GL_BLEND_EQUATION_RGB, &eqRGB);
    glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &eqAlpha);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    StaticOverlay* so = nullptr;
    if (cached) {
        auto it = s_staticOverlays.find(rgba);
        if (it != s_staticOverlays.end() && (it->second.w != w || it->second.h != h)) {
            glDeleteTextures(1, &it->second.tex);
            s_staticOverlays.erase(it);
            it = s_staticOverlays.end();
        }
        if (it != s_staticOverlays.end()) {
            so = &it->second;
            glBindTexture(GL_TEXTURE_2D, so->tex);
        } else {
            StaticOverlay n = {0, w, h};
            glGenTextures(1, &n.tex);
            so = &(s_staticOverlays[rgba] = n);
            glBindTexture(GL_TEXTURE_2D, so->tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        }
    } else {
        if (!s_overlayTex) glGenTextures(1, &s_overlayTex);
        glBindTexture(GL_TEXTURE_2D, s_overlayTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    }
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
#ifndef SMS_GLES
    glDisable(GL_COLOR_LOGIC_OP);
    glDisable(GL_CLIP_DISTANCE0);
    glDisable(GL_CLIP_DISTANCE1);
#endif
    glEnable(GL_BLEND);
    glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, g_presentFbo);
    glViewport(0, 0, winW, winH);
    glUseProgram(s_overlayProg);
    glUniform1i(s_overlayColor, 0);
    glUniform1f(s_overlayUAlpha, s_overlayAlpha);
    glBindVertexArray(s_copyVao);
    float rect[4] = {float(x), float(winH - y - h * scale), float(w * scale), float(h * scale)};
    float window[2] = {float(winW), float(winH)};
    glUniform4fv(s_overlayRect, 1, rect);
    glUniform2fv(s_overlayWindow, 1, window);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindTexture(GL_TEXTURE_2D, GLuint(boundTex));
    glActiveTexture(GLenum(activeUnit));
    glPixelStorei(GL_UNPACK_ROW_LENGTH, rowLength);
    glPixelStorei(GL_UNPACK_ALIGNMENT, unpackAlign);
    glBindVertexArray(GLuint(vao));
    glUseProgram(GLuint(program));
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, GLuint(drawFbo));
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    glBlendFuncSeparate(GLenum(srcRGB), GLenum(dstRGB), GLenum(srcAlpha), GLenum(dstAlpha));
    glBlendEquationSeparate(GLenum(eqRGB), GLenum(eqAlpha));
    glColorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
    if (!blend) glDisable(GL_BLEND);
    if (depth) glEnable(GL_DEPTH_TEST);
    if (stencil) glEnable(GL_STENCIL_TEST);
    if (cull) glEnable(GL_CULL_FACE);
    if (scissor) glEnable(GL_SCISSOR_TEST);
#ifndef SMS_GLES
    if (logic) glEnable(GL_COLOR_LOGIC_OP);
    if (clip0) glEnable(GL_CLIP_DISTANCE0);
    if (clip1) glEnable(GL_CLIP_DISTANCE1);
#endif
}

extern "C" {

void GXPC_GetStats(GXPCStats* out) {
    *out = s_stats;
    out->shaderCompiles = g_statShaderCompiles;
    out->textureUploads = g_statTexUploads;
}

}  // extern "C"
