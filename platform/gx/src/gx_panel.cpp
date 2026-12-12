// The settings panel in the headset (gx_panel.h), after WakerQuest's wq_panel.cpp: a CPU canvas (ui_canvas.h) into
// a swapchain of its own, a quad layer before the player; tabs and rows of switches, steppers and buttons.
#include "gx_panel.h"
#include "gx_internal.h"
#include "ui_canvas.h"

#include <time.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gx {
namespace {

using ui::Canvas;
using ui::Color;
using ui::kFontLarge;
using ui::kFontSmall;
using ui::rgb;

enum Kind { kSwitch, kStepper, kButton, kInfo, kRes };  // kRes: a mode's top resolution (0 = the launcher's)

struct Option {
    const char* value;
    const char* text;
};

struct Item {
    const char* key;  // settings.txt's (SMS_VR_...), "MODE", or for kButton what it does
    const char* label;
    const char* hint;
    Kind kind;
    const Option* options;
    int optionCount;
    float min, max, step;
    const char* format;  // of the number ("%.1f m"); its decimal point shown as a comma
};

#define OPTS(o) o, (int)(sizeof(o) / sizeof(o[0]))
const Option kMode[] = {{"ventana", "Ventana"}, {"maqueta", "Maqueta"}, {"inmersivo", "Inmersivo"}};
const Option kRefresh[] = {{"72", "72 Hz"}, {"80", "80 Hz"}, {"90", "90 Hz (recomendado)"}, {"120", "120 Hz"}};
const Option kShape[] = {{"sphere", "Burbuja"}, {"box", "Caja"}};
const Option kReprojStyle[] = {{"movimiento", "Movimiento"}, {"bordes", "Bordes finos"}};
const Option kStickCamera[] = {{"vista", "Subir y bajar"}, {"juego", "Del juego"}};
const Option kAimMode[] = {{"manguera", "Sí (manguera)"}, {"antiguo", "No (como en la 2.4)"}};
const Option kCoasterTurn[] = {{"suave", "Suave"}, {"saltos", "Saltos de 30°"}};

const Item kGeneral[] = {
    {"MODE", "Modo", "Ventana al mundo, maqueta en la mesa o el mundo a tu alrededor", kStepper, OPTS(kMode)},
    {"SMS_VR_PASSTHROUGH", "Passthrough (tu habitación)", "Apagado: negro alrededor de la ventana", kSwitch},
    {"SMS_VR_REFRESH", "Frecuencia de las gafas", "90 o 120: cada imagen del juego dura lo mismo (72 y 80 dan tirones)", kStepper, OPTS(kRefresh)},
    {"SMS_VR_REPROJECTION", "Reproyección", "Cada imagen de las gafas, para donde están tus ojos", kSwitch},
    {"REPROJ_STYLE", "Reproyección: prioridad", "Movimiento: sigue a Mario entre imágenes. Bordes finos: contornos sin escalones", kStepper, OPTS(kReprojStyle)},
    {"SMS_VR_CPU_BOOST", "CPU al máximo", "Más fluido donde manda la CPU; gasta más", kSwitch},
    {"SMS_VR_SUPER_RES", "Super Resolution", "Las gafas enfocan la imagen (maqueta e inmersivo)", kSwitch},
};
const Item kWindow[] = {
    {"SMS_VR_RES_WINDOW", "Resolución máxima", "La resolución dinámica baja de aquí si hace falta", kRes},
    {"SMS_VR_WINDOW_WIDTH", "Ancho de la ventana", "Los dos grips: cógela; separa o junta las manos", kStepper, nullptr, 0,
     0.3f, 4.0f, 0.1f, "%.1f m"},
    {"SMS_VR_WINDOW_SCALE", "Tamaño del mundo", "Grip derecho + stick derecho arriba / abajo", kStepper, nullptr, 0, 10.0f, 1000.0f,
     10.0f, "%.0f %%"},
    {"SMS_VR_WINDOW_DEPTH", "Cámara: adelante / atrás", "Grip izq. + stick der. a los lados; menos: Mario más cerca",
     kStepper, nullptr, 0, -2.0f, 3.0f, 0.05f, "%.2f m"},
    {"SMS_VR_WINDOW_LIFT", "Cámara: arriba / abajo", "Grip izquierdo + stick derecho arriba / abajo", kStepper, nullptr,
     0, -2.0f, 2.0f, 0.05f, "%.2f m"},
    {"SMS_VR_WINDOW_POPOUT", "Cuánto sale por delante", "Grip derecho + stick derecho a los lados; 0: nada", kStepper,
     nullptr, 0, 0.0f, 2.0f, 0.05f, "%.2f m"},
    {"reset_window", "Restablecer la ventana", "Delante de ti, con su tamaño y mundo de siempre", kButton},
};
const Item kTable[] = {
    {"SMS_VR_RES_TABLE", "Resolución máxima", "La resolución dinámica baja de aquí si hace falta", kRes},
    {"SMS_VR_TABLE_SHAPE", "Forma", "Una burbuja o una caja sobre la mesa", kStepper, OPTS(kShape)},
    {"SMS_VR_BUBBLE_SIZE", "Tamaño de la burbuja", "Los dos grips: cógela; separa o junta las manos", kStepper, nullptr, 0,
     30.0f, 400.0f, 5.0f, "%.0f cm"},
    {"SMS_VR_TABLE_SPAN", "Nivel a lo ancho", "Grip derecho + stick derecho: el tamaño del mundo", kStepper, nullptr,
     0, 5.0f, 200.0f, 1.0f, "%.0f m"},
    {"reset_table", "Restablecer la maqueta", "Otra vez delante de ti", kButton},
};
const Item kImmersive[] = {
    {"SMS_VR_RES_IMMERSIVE", "Resolución máxima", "La resolución dinámica baja de aquí si hace falta", kRes},
    {"SMS_VR_WORLD_SCALE", "Tamaño del mundo", "Los dos grips, o grip derecho + stick derecho", kStepper, nullptr, 0,
     10.0f, 1000.0f, 10.0f, "%.0f %%"},
    {"SMS_VR_DIORAMA_DISTANCE", "Distancia a Mario", "Grip izquierdo + stick derecho a los lados", kStepper, nullptr, 0,
     -5.0f, 10.0f, 0.1f, "%.1f m"},
    {"SMS_VR_DIORAMA_HEIGHT", "Mario bajo tus ojos", "", kStepper, nullptr, 0, -2.0f, 3.0f, 0.1f, "%.1f m"},
    {"SMS_VR_DIORAMA_FOV", "Campo de visión dibujado", "Menos: más nítido y más ligero", kStepper, nullptr, 0, 50.0f,
     100.0f, 5.0f, "%.0f %%"},
    {"reset_immersive", "Restablecer el mundo", "Otra vez delante de ti", kButton},
};
const Item kControls[] = {
    {"SMS_VR_STICK_CAMERA", "Stick derecho arriba / abajo", "Subir y bajar: tu vista, sin pasar del suelo. Del juego: gira alrededor de Mario", kStepper, OPTS(kStickCamera)},
    {"SMS_VR_AIM_MODE", "Apuntar en primera persona", "Con Y: ves desde Mario y el chorro sale con el ángulo del mando", kStepper, OPTS(kAimMode)},
    {"SMS_VR_SEE_THROUGH", "Ver a Mario tras las paredes", "Un hueco redondo en lo que lo tape", kSwitch},
    {"SMS_VR_COASTER_TURN", "Giro en la montaña rusa", "Primera persona en Pinna Park: el stick izquierdo te gira en la vagoneta", kStepper, OPTS(kCoasterTurn)},
    {"", "A, B, X, Y", "Los del mando de GameCube: A salta, B se lanza, X cambia la boquilla", kInfo},
    {"", "Gatillos", "Izq.: L, centrar la cámara. Der.: R, el chorro, según lo aprietes", kInfo},
    {"", "Menú (mando izq.), R3, L3", "Menú: Start, la pausa. R3: Z, el mapa. L3: abre y cierra este panel", kInfo},
    {"", "Los dos grips", "Coge la ventana, la maqueta o el mundo; separa o junta las manos: tamaño", kInfo},
    {"", "Los dos grips + los dos gatillos", "Coge el HUD: muévelo, gíralo; separa o junta las manos: tamaño", kInfo},
    {"", "Un grip + stick derecho", "Izq.: cámara arriba/abajo, adelante/atrás. Der.: tamaño del mundo", kInfo},
    {"", "En el panel", "Gatillo: pulsar. Stick izq.: filas y valores; der.: pestañas; B cierra", kInfo},
};

struct Tab {
    const char* name;
    const Item* items;
    int count;
};
#define TAB(name, items) {name, items, (int)(sizeof(items) / sizeof(items[0]))}
const Tab kTabs[] = {TAB("General", kGeneral), TAB("Ventana", kWindow), TAB("Maqueta", kTable),
                     TAB("Inmersivo", kImmersive), TAB("Mandos", kControls)};
#undef TAB
const int kTabCount = (int)(sizeof(kTabs) / sizeof(kTabs[0]));
const int kMaxItems = 11;  // 2.5.1: the Mandos tab's rows

const int kTexW = 900;
const float kRight = kTexW - 640.0f;
const float kTabsY0 = 92.0f, kTabH = 56.0f, kTabsX0 = 16.0f, kTabsX1 = kTexW - 16.0f;
const float kRowsTop = kTabsY0 + kTabH + 24.0f, kRowH = 88.0f;
const int kTexH = (int)(kRowsTop + kMaxItems * kRowH + 24.0f);
const float kWidthM = 0.8f;
const float kCloseX0 = 448.0f + kRight, kCloseX1 = 608.0f + kRight, kCloseY0 = 24.0f, kCloseY1 = 70.0f;
const float kControlY = 34.0f;
const float kButtonR = 28.0f;
const float kStepMinusX = 380.0f + kRight, kStepPlusX = 580.0f + kRight;
const float kSwitchX0 = 520.0f + kRight, kSwitchX1 = 608.0f + kRight, kSwitchR = 22.0f;

void tabSpan(int t, float* x0, float* x1, float* y0, float* y1) {
    float names = 0.0f;
    for (int i = 0; i < kTabCount; i++) names += ui::textWidth(kFontSmall, kTabs[i].name);
    const float spare = std::max(0.0f, (kTabsX1 - kTabsX0 - names) / float(kTabCount));
    float x = kTabsX0;
    for (int i = 0; i < t; i++) x += ui::textWidth(kFontSmall, kTabs[i].name) + spare;
    *x0 = x;
    *x1 = x + ui::textWidth(kFontSmall, kTabs[t].name) + spare;
    *y0 = kTabsY0;
    *y1 = kTabsY0 + kTabH;
}

enum Part { kNone, kClose, kTabButton, kToggle, kMinus, kPlus, kPress };
struct Hit {
    Part part = kNone;
    int index = 0;
    bool operator==(const Hit& o) const { return part == o.part && index == o.index; }
    bool operator!=(const Hit& o) const { return !(*this == o); }
};

struct Panel {
    panel::Host host{};
    XrSession session = XR_NULL_HANDLE;
    bool srgb = false, ready = false;
    XrSwapchain chain = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageOpenGLESKHR> images;
    Canvas statics, canvas;
    std::vector<uint32_t> upload;
    bool open = false, dirty = true;
    XrPosef pose{{0, 0, 0, 1}, {0, 0, -1}};
    int tab = 0, focus = 0;
    Hit hover, pressed;
    bool clickWas = false, owns = false;
    uint64_t pressMs = 0, repeatMs = 0;
    std::string shown;
    int navY = 0, navX = 0, navTab = 0;
    uint64_t navMs = 0;
    bool aWas = true, bWas = true;
};
Panel p;

uint64_t nowMs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000u + uint64_t(ts.tv_nsec / 1000000);
}

float heightM() { return kWidthM * kTexH / kTexW; }
bool isOn(const std::string& v) { return !v.empty() && v != "0" && v != "off"; }
std::string itemValue(const Item& it) { return p.host.get(it.key); }

void setValue(const Item& it, const std::string& v) {
    p.host.set(it.key, v.c_str());
    p.dirty = true;
}

std::string comma(std::string s) {
    for (char& c : s)
        if (c == '.') c = ',';
    return s;
}

float resMax() { return std::max(0.25f, (float)atof(p.host.get("RES_MAX").c_str())); }
float resMin() { return std::max(0.25f, std::floor(0.25f * resMax() * 4.0f + 0.999f) / 4.0f); }

std::string valueText(const Item& it) {
    if (it.kind == kInfo || it.kind == kButton) return "";
    const std::string v = itemValue(it);
    if (it.kind == kSwitch) return isOn(v) ? "Sí" : "No";
    char t[64];
    if (it.kind == kRes) {
        const float f = (float)atof(v.c_str()), top = resMax();
        if (f <= 0.0f || f >= top - 1e-3f) snprintf(t, sizeof t, "Máxima x%.2f", top);
        else snprintf(t, sizeof t, "x%.2f", f);
        return comma(t);
    }
    if (it.options) {
        for (int i = 0; i < it.optionCount; i++)
            if (v == it.options[i].value) return it.options[i].text;
        if (!strcmp(it.key, "MODE")) return "Pantalla";
        return v.empty() ? "?" : comma(v);
    }
    snprintf(t, sizeof t, it.format ? it.format : "%g", atof(v.c_str()));
    return comma(t);
}

void stepItem(const Item& it, int dir) {
    if (it.kind == kInfo || it.kind == kButton) return;
    const std::string v = itemValue(it);
    if (it.kind == kSwitch) {
        setValue(it, isOn(v) ? "0" : "1");
        return;
    }
    char t[32];
    if (it.kind == kRes) {
        const float top = resMax(), lo = std::min(resMin(), top);
        float f = (float)atof(v.c_str());
        if (f <= 0.0f || f > top) f = top;
        f = std::round(f * 4.0f) / 4.0f + 0.25f * dir;
        if (f >= top - 1e-3f) {
            setValue(it, "0");  // the launcher's (the top)
            return;
        }
        snprintf(t, sizeof t, "%g", std::max(f, lo));
        setValue(it, t);
        return;
    }
    if (it.options) {
        int at = -1;
        for (int i = 0; i < it.optionCount; i++)
            if (v == it.options[i].value) at = i;
        if (at < 0) {
            float best = 1e30f;
            for (int i = 0; i < it.optionCount; i++) {
                const float d = std::fabs((float)atof(it.options[i].value) - (float)atof(v.c_str()));
                if (d < best) best = d, at = i;
            }
            if (at < 0 || !strcmp(it.key, "MODE")) at = dir > 0 ? 0 : it.optionCount - 1;
        } else {
            at += dir;
        }
        at = at < 0 ? 0 : at >= it.optionCount ? it.optionCount - 1 : at;
        if (v != it.options[at].value) setValue(it, it.options[at].value);
        return;
    }
    float f = (float)atof(v.c_str()) + dir * it.step;
    f = std::round(f / it.step) * it.step;
    f = f < it.min ? it.min : f > it.max ? it.max : f;
    snprintf(t, sizeof t, "%g", f);
    if (std::fabs(f) < 1e-4f) snprintf(t, sizeof t, "0");
    setValue(it, t);
}

void press(const Item& it) {
    if (it.kind == kInfo) return;
    if (it.kind != kButton) {
        stepItem(it, 1);
        return;
    }
    p.host.action(it.key);
    p.dirty = true;
}

float rowTop(int i) { return kRowsTop + kRowH * i; }

std::string shownState() {
    std::string st = std::to_string(p.tab) + ":" + std::to_string(p.focus) + ":";
    const Tab& t = kTabs[p.tab];
    for (int i = 0; i < t.count; i++) st += valueText(t.items[i]) + "|";
    return st;
}

void drawStatic() {
    Canvas& c = p.statics;
    c.init(kTexW, kTexH);
    c.roundRect(0, 0, kTexW, kTexH, 30.0f, rgb(150, 40, 36, 0.95f));
    c.roundRect(2, 2, kTexW - 2, kTexH - 2, 28.0f, rgb(26, 22, 24));
    c.text(32, 62, kFontLarge, "Sunshine Quest", rgb(255, 255, 255));
}

void drawPanel() {
    p.canvas.px = p.statics.px;
    Canvas& c = p.canvas;
    const Color accent = rgb(214, 64, 52);
    const Color bright = rgb(214, 206, 204), dim = rgb(160, 150, 150), white = rgb(255, 255, 255),
                line = rgb(70, 60, 62);
    auto fill = [&](const Hit& h) { return p.pressed == h ? accent : p.hover == h ? rgb(110, 86, 86) : rgb(54, 46, 48); };
    const Tab& tab = kTabs[p.tab];

    c.roundRect(kCloseX0, kCloseY0, kCloseX1, kCloseY1, 23.0f, fill({kClose, 0}));
    c.text((kCloseX0 + kCloseX1) * 0.5f, 56, kFontSmall, "Cerrar", rgb(240, 234, 232), 1);
    for (int t = 0; t < kTabCount; t++) {
        float x0, x1, y0, y1;
        tabSpan(t, &x0, &x1, &y0, &y1);
        x0 += 3.0f, x1 -= 3.0f;
        const Hit h{kTabButton, t};
        const Color back = t == p.tab ? accent : p.pressed == h || p.hover == h ? rgb(110, 86, 86) : rgb(54, 46, 48);
        c.roundRect(x0, y0, x1, y1, 20.0f, back);
        c.text((x0 + x1) * 0.5f, y0 + 38.0f, kFontSmall, kTabs[t].name, t == p.tab ? white : bright, 1);
    }
    auto button = [&](const Hit& h, float x, float y, bool plus) {
        const float bar = 20.0f, thick = 5.0f;
        c.circle(x, y, kButtonR, fill(h));
        c.roundRect(x - bar * 0.5f, y - thick * 0.5f, x + bar * 0.5f, y + thick * 0.5f, thick * 0.5f, rgb(248, 243, 240));
        if (plus) c.roundRect(x - thick * 0.5f, y - bar * 0.5f, x + thick * 0.5f, y + bar * 0.5f, thick * 0.5f, rgb(248, 243, 240));
    };
    for (int i = 0; i < tab.count; i++) {
        const Item& it = tab.items[i];
        const float top = rowTop(i), y = top + kControlY;
        if (i == p.focus && it.kind != kInfo) c.roundRect(14, top + 3, kTexW - 14, top + kRowH - 3, 16.0f, rgb(44, 36, 38));
        if (i > 0) c.roundRect(32, top - 1.0f, kTexW - 32, top + 1.0f, 1.0f, line);
        c.text(32, top + 38.0f, kFontSmall, it.label, bright);
        c.text(32, top + 76.0f, kFontSmall, it.hint, dim);
        const std::string text = valueText(it);
        if (it.kind == kSwitch) {
            const Hit h{kToggle, i};
            const bool on = isOn(itemValue(it)), active = p.hover == h || p.pressed == h;
            c.roundRect(kSwitchX0, y - kSwitchR, kSwitchX1, y + kSwitchR, kSwitchR, on ? accent : active ? rgb(110, 86, 86) : line);
            c.circle(on ? kSwitchX1 - kSwitchR : kSwitchX0 + kSwitchR, y, active ? 19.0f : 17.0f, white);
            c.text(kSwitchX0 - 16, y + 10, kFontSmall, text.c_str(), rgb(240, 234, 232), 2);
        } else if (it.kind == kStepper || it.kind == kRes) {
            button({kMinus, i}, kStepMinusX, y, false);
            button({kPlus, i}, kStepPlusX, y, true);
            c.text((kStepMinusX + kStepPlusX) * 0.5f, y + 10, kFontSmall, text.c_str(), white, 1);
        } else if (it.kind == kButton) {
            const Hit h{kPress, i};
            c.roundRect(kStepMinusX - kButtonR, y - 24, kStepPlusX + kButtonR, y + 24, 24.0f, fill(h));
            c.text((kStepMinusX + kStepPlusX) * 0.5f, y + 10, kFontSmall, "Aplicar", white, 1);
        }
    }
    p.shown = shownState();
}

Hit hitAt(float x, float y) {
    auto near = [](float x, float y, float cx, float cy, float r) { return (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r; };
    if (x >= kCloseX0 - 8 && x <= kCloseX1 + 8 && y >= kCloseY0 - 8 && y <= kCloseY1 + 8) return {kClose, 0};
    for (int t = 0; t < kTabCount; t++) {
        float x0, x1, y0, y1;
        tabSpan(t, &x0, &x1, &y0, &y1);
        if (x >= x0 && x < x1 && y >= y0 - 4 && y <= y1 + 4) return {kTabButton, t};
    }
    const Tab& tab = kTabs[p.tab];
    for (int i = 0; i < tab.count; i++) {
        const Item& it = tab.items[i];
        const float top = rowTop(i), cy = top + kControlY;
        if (y < top + 2.0f || y > top + kRowH - 2.0f) continue;
        if (it.kind == kInfo) continue;
        if (it.kind == kSwitch) return {kToggle, i};
        if (it.kind == kButton) {
            if (x >= kStepMinusX - kButtonR - 10 && x <= kStepPlusX + kButtonR + 10 && std::fabs(y - cy) < 34) return {kPress, i};
            continue;
        }
        if (near(x, y, kStepMinusX, cy, kButtonR + 12.0f)) return {kMinus, i};
        if (near(x, y, kStepPlusX, cy, kButtonR + 12.0f)) return {kPlus, i};
    }
    return {};
}

void act(const Hit& h) {
    const Tab& tab = kTabs[p.tab];
    switch (h.part) {
    case kClose: panel::close(); break;
    case kTabButton:
        p.tab = h.index;
        p.focus = 0;
        break;
    case kToggle:
    case kPress: press(tab.items[h.index]); break;
    case kMinus: stepItem(tab.items[h.index], -1); break;
    case kPlus: stepItem(tab.items[h.index], 1); break;
    default: break;
    }
    if (h.part >= kToggle) p.focus = h.index;
    p.dirty = true;
}

XrSwapchain makeChain(uint32_t w, uint32_t h, std::vector<XrSwapchainImageOpenGLESKHR>& images) {
    XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    sc.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
    sc.format = p.srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8;
    sc.sampleCount = 1;
    sc.width = w;
    sc.height = h;
    sc.faceCount = 1;
    sc.arraySize = 1;
    sc.mipCount = 1;
    XrSwapchain chain = XR_NULL_HANDLE;
    if (XR_FAILED(xrCreateSwapchain(p.session, &sc, &chain))) {
        logmsg("panel: xrCreateSwapchain failed");
        return XR_NULL_HANDLE;
    }
    uint32_t n = 0;
    xrEnumerateSwapchainImages(chain, 0, &n, nullptr);
    images.assign(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    xrEnumerateSwapchainImages(chain, n, &n, (XrSwapchainImageBaseHeader*)images.data());
    return chain;
}

// The canvas into the next image of the chain, rows bottom up for GL.
void uploadTo(const Canvas& c) {
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo acq{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wait.timeout = XR_INFINITE_DURATION;
    if (XR_FAILED(xrAcquireSwapchainImage(p.chain, &acq, &idx))) return;
    XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    if (XR_FAILED(xrWaitSwapchainImage(p.chain, &wait))) {
        xrReleaseSwapchainImage(p.chain, &rel);
        return;
    }
    p.upload.resize((size_t)c.w * c.h);
    for (int y = 0; y < c.h; y++) memcpy(&p.upload[(size_t)y * c.w], &c.px[(size_t)(c.h - 1 - y) * c.w], c.w * 4);
    glBindTexture(GL_TEXTURE_2D, p.images[idx].image);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, c.w, c.h, GL_RGBA, GL_UNSIGNED_BYTE, p.upload.data());
    glBindTexture(GL_TEXTURE_2D, 0);
    xrReleaseSwapchainImage(p.chain, &rel);
}

}  // namespace

namespace panel {

void init(const Host& host, XrSession session, bool srgb) {
    p.host = host;
    p.session = session;
    p.srgb = srgb;
    ui::initFonts();
    drawStatic();
    p.canvas.init(kTexW, kTexH);
    p.chain = makeChain(kTexW, kTexH, p.images);
    p.ready = p.chain != XR_NULL_HANDLE;
    logmsg("panel: %s", p.ready ? "ready" : "not available");
}

bool isOpen() { return p.open; }
XrPosef pose() { return p.pose; }

void open(const XrPosef& pose) {
    if (!p.ready) return;
    p.pose = pose;
    p.open = true;
    p.dirty = true;
    p.owns = false;
    p.hover = p.pressed = {};
    p.aWas = p.bWas = true;  // the buttons and triggers that opened it are not presses
    p.clickWas = true;
    logmsg("panel: open");
}

void close() {
    if (!p.open) return;
    p.open = false;
    logmsg("panel: closed");
}

float pointer(XrVector3f o, XrVector3f d, bool clickDown, bool* tick, bool* hovering) {
    *tick = false;
    *hovering = false;
    if (!p.open) {
        p.clickWas = clickDown;
        return 0.0f;
    }
    const XrQuaternionf& q = p.pose.orientation;
    auto rot = [&](XrVector3f v) {
        const XrVector3f u{q.x, q.y, q.z};
        const XrVector3f t{2 * (u.y * v.z - u.z * v.y), 2 * (u.z * v.x - u.x * v.z), 2 * (u.x * v.y - u.y * v.x)};
        return XrVector3f{v.x + q.w * t.x + (u.y * t.z - u.z * t.y), v.y + q.w * t.y + (u.z * t.x - u.x * t.z),
                          v.z + q.w * t.z + (u.x * t.y - u.y * t.x)};
    };
    const XrVector3f right = rot({1, 0, 0}), up = rot({0, 1, 0}), normal = rot({0, 0, 1});
    const XrVector3f c = p.pose.position;
    auto dot = [](XrVector3f a, XrVector3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    float hitT = 0.0f, px = 0.0f, py = 0.0f;
    const float dn = dot(d, normal);
    if (dn < -1e-4f) {
        const XrVector3f co{c.x - o.x, c.y - o.y, c.z - o.z};
        const float t = dot(co, normal) / dn;
        const XrVector3f h{o.x + d.x * t - c.x, o.y + d.y * t - c.y, o.z + d.z * t - c.z};
        const float u = dot(h, right) / kWidthM + 0.5f, v = dot(h, up) / heightM() + 0.5f;
        if (t > 0.0f && u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
            hitT = t;
            px = u * kTexW;
            py = (1.0f - v) * kTexH;
        }
    }
    const Hit over = hitT > 0.0f ? hitAt(px, py) : Hit{};
    if (over != p.hover) {
        p.hover = over;
        p.dirty = true;
        if (over.part != kNone) *tick = true;
        if (over.part >= kToggle) p.focus = over.index;
    }
    *hovering = over.part != kNone;
    const uint64_t now = nowMs();
    if (clickDown && !p.clickWas && hitT > 0.0f) {
        p.owns = true;
        p.pressed = over;
        p.pressMs = p.repeatMs = now;
        *tick = true;
        act(over);
    }
    if (p.owns && clickDown && (p.pressed.part == kMinus || p.pressed.part == kPlus) && over == p.pressed &&
        now - p.pressMs > 450 && now - p.repeatMs > 130) {
        p.repeatMs = now;
        stepItem(kTabs[p.tab].items[p.pressed.index], p.pressed.part == kPlus ? 1 : -1);
    }
    if (!clickDown) {
        if (p.pressed.part != kNone) p.dirty = true;
        p.owns = false;
        p.pressed = {};
    }
    p.clickWas = clickDown;
    return hitT;
}

void nav(float sx, float sy, float tx, bool a, bool b, bool* tick) {
    *tick = false;
    if (!p.open) return;
    const uint64_t now = nowMs();
    const int ny = sy > 0.6f ? -1 : sy < -0.6f ? 1 : 0;
    const int nx = sx > 0.6f ? 1 : sx < -0.6f ? -1 : 0;
    const int nt = tx > 0.6f ? 1 : tx < -0.6f ? -1 : 0;
    auto repeat = [&](int v, int& was) {
        if (v == 0) {
            was = 0;
            return false;
        }
        if (v != was) {
            was = v;
            p.navMs = now + 350;
            return true;
        }
        if (now >= p.navMs) {
            p.navMs = now + 120;
            return true;
        }
        return false;
    };
    const Tab& tab = kTabs[p.tab];
    if (repeat(ny, p.navY)) {
        const int f = p.focus + ny;
        if (f >= 0 && f < tab.count) p.focus = f, *tick = true, p.dirty = true;
    }
    if (repeat(nx, p.navX) && p.focus < tab.count) {
        const Item& it = tab.items[p.focus];
        if (it.kind == kStepper || it.kind == kRes) stepItem(it, nx), *tick = true;
        else if (it.kind == kSwitch && isOn(itemValue(it)) != (nx > 0)) stepItem(it, nx), *tick = true;
    }
    if (nt != p.navTab) {
        p.navTab = nt;
        if (nt) {
            p.tab = (p.tab + nt + kTabCount) % kTabCount;
            p.focus = 0;
            p.dirty = true;
            *tick = true;
        }
    }
    if (a && !p.aWas && p.focus < tab.count) {
        press(tab.items[p.focus]);
        *tick = true;
    }
    p.aWas = a;
    if (b && !p.bWas) close();
    p.bWas = b;
}

bool layer(XrSpace space, XrCompositionLayerQuad* out) {
    if (!p.open || !p.ready) return false;
    if (!p.dirty && shownState() != p.shown) p.dirty = true;  // a value changed elsewhere (the grips)
    if (p.dirty) {
        drawPanel();
        uploadTo(p.canvas);
        p.dirty = false;
    }
    *out = {XR_TYPE_COMPOSITION_LAYER_QUAD};
    out->layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
    out->space = space;
    out->eyeVisibility = XR_EYE_VISIBILITY_BOTH;
    out->subImage.swapchain = p.chain;
    out->subImage.imageRect = {{0, 0}, {kTexW, kTexH}};
    out->pose = p.pose;
    out->size = {kWidthM, heightM()};
    return true;
}

}  // namespace panel
}  // namespace gx
