// Immersive VR (Meta Quest): the diorama, after GalaxyQuest's (bigmak94,
// public domain).  The game's world is shown in third person as a scaled-down
// model in front of the player: Mario stands a fixed distance ahead and a
// little below the eyes, the world follows him smoothly and turns with the
// game camera, and the player looks around with their own head.
//
// The game draws as always, from its own camera; gx_render takes the world's
// 3D draws (perspective, over the whole picture, not the HUD) and draws them
// for each eye with clip = eyeProj * eyeView * stageFromWorld * worldFromView,
// worldFromView being the inverse of the game camera's view matrix (the one
// baked into the draws' matrices).  Stage space is the headset's LOCAL space
// (metres).  The HUD and the menus go to a panel of their own (gx_xr).
#ifndef SMS_GX_VR_H
#define SMS_GX_VR_H

namespace gx {

struct VrParams {
    float scale = 1.0f / 500.0f;  // metres per game unit
    float distance = 1.5f;        // Mario in front of the eyes, metres
    float height = 0.8f;          // Mario below the eyes, metres
    // the tabletop: the world cut to a rectangle of 2 * halfX by 2 * halfZ
    // metres around Mario, its ground at the anchor (a table), `below` metres
    // under it shown, the edges fading out over `fade` metres
    bool table = false;
    float halfX = 0.5f, halfZ = 0.5f, below = 0.25f, fade = 0.08f;
    // or cut to a bubble: a sphere of radius halfX (= halfZ), its centre
    // `drop` metres under the anchor (Mario), the edge fading over `fade`
    bool sphere = false;
    float drop = 0.0f;
    // or the window (stage space is the window's: its middle at the origin, +z toward the player): what is in
    // front of its plane is drawn only within the pop-out's half cylinder standing on it (winHalfW across,
    // popout toward the player, winHalfH up and down); what is behind it is cut by its frame (gx_xr's mask)
    bool window = false;
    float winHalfW = 0.6f, winHalfH = 0.34f, popout = 0.3f;
    // 2.3.2: the world also turns with the game camera's pitch (up and down about Mario), not only its yaw: the
    // right stick's up and down left to the game's own camera (the panel's Mandos tab)
    bool followPitch = false;
    // 2.5: the hose (SMS_VR_AIM_MODE): in the game's first-person view (Y) the hand aims FLUDD directly and the eyes
    // go into Mario's head, the world at the player's own size (see vrFirstPerson); off: as 2.4
    bool hose = false;
    float eyeHeight = 0.0f;  // the player's eyes above the floor (m; 0 not known), for the first person's scale
    float level = 0.0f;      // the turn about stage x that puts the room's up on the world's (the window's tilt)
    // 2.5: Mario seen through what stands between the eyes and him (SMS_VR_SEE_THROUGH): a round hole (vrConeMatrix)
    bool seeThrough = false;
    // 2.5.1: the coaster's left-stick turn in 30 degree steps (SMS_VR_COASTER_TURN saltos); false: smooth
    bool coasterSnap = false;
};

// The frame loop (gx_xr), at each present: whether the diorama is wanted,
// the eyes for the next game frame (GL column-major; eyeView is
// eye-from-stage), and the settings.  Returns whether that frame is drawn
// as the diorama (wanted, and the game has Mario and its own camera now).
bool vrConfigure(bool wanted, const float eyeProj[2][16], const float eyeView[2][16], const VrParams& params);
// This game frame is drawn as the diorama (gx_render).
bool vrImmersive();
// A cutscene movie plays (the cutscene frame's flag, gx_render): the VR modes show it on the flat screen.
bool moviePlaying();
// Once a frame, at the display copy: the world follows Mario (dt seconds).
void vrFrame(double dt);
// 2.3: the right hand's ray in stage space (gx_xr's input, every game frame; valid false: none), for the first-person
// view's aim (GXPC_VrAimDir, the camera's ctrlLButtonCamera_).
void vrSetAim(bool valid, const float stageDir[3]);
// 2.3.2: the first-person view aims with the hand now (its camera is the hand's: the right stick's lift leaves it alone)
bool vrAiming();
// 2.5: the first person's share now (vrFrame): 0 the diorama, 1 the eyes in Mario's head, between: the move in or
// out (the world's cuts, the table's and the window's, are left out from its start to its end)
float vrFirstPerson();
// 2.5.1: Pinna Park's coaster aimed with the hand in the first person (the hose): the crosshair is shown
bool vrCoasterSight();
// 2.5.1: the left stick's x (-100..100) on the coaster in the first person: the player turns in the cart, smoothly
// (past a dead zone, up to 90 degrees a second, vrFrame) or 30 degrees each push past the dead zone (again once let
// back, VrParams::coasterSnap); true: the stick is taken (the game gets none of it)
bool vrCoasterStick(int stickX);
// 2.5: the see-through cone (u_cone) for eye `eye`'s world draws, from the game view (the same id as vrDrawMatrix's):
// its xy within +-z (z within 0..1, 1 just in front of Mario) is inside the hole, w the height above Mario's feet
// (nothing under them is cut); zero when there is none
const float* vrConeMatrix(int eye);
// The frame just drawn (read after its display copy, at the present): the stage-from-world matrix its draws had
// (GL column-major) and Mario's place in stage space at its display copy, for the reprojection's motion between
// game frames (gx_reproj). False: not the diorama, or no Mario.
bool vrDrawnMotion(float stageFromWorld[16], float marioStage[3]);
// A world draw's clip-from-game-view matrix for eye `eye` (0 left, 1 right;
// GL clip space, y up: the vertex shader puts it in the game's viewport),
// and an id that changes with it.
const float* vrDrawMatrix(int eye, unsigned* id);
// The tabletop (this frame): the world draws' table coordinates from the game
// view (u_tab: x and z within +-1 on the table, y -1 at the cut below it,
// w 1; the bubble: within 1 of its centre, w 2), changing with
// vrDrawMatrix's id; zero when not the tabletop.
bool vrTable();
// The window (this frame): the world draws get its coordinates (u_tab, w 3: x, y within +-1 on the window, z 1
// at the pop-out's front), and the display copy its mask (in front of the window's plane or not)
bool vrWindow();
const float* vrTableMatrix();
// A mirror in the eyes (VR modes): the game draws a mirror's picture from its own camera, the game camera
// reflected in the mirror's plane (`view`, 3x4 rows); in the eyes it is drawn from eye `eye` reflected instead.
// pass: the mirror's drawing's eye clip coordinates (y turned over) from its view space; tex: the same from the
// game view, for the surface reading the picture. False when not in a VR mode.
bool vrMirrorMatrices(int eye, const float view[12], float pass[16], float tex[16]);
// Eye `eye`'s table coordinates from its picture's GL normalized device
// coordinates (y up from the picture's bottom: the game's picture is upside
// down in the EFB), and the edges' fade in table units (x, z), for the mask
// at the display copy; *sphere: the bubble (its fade is fade[0]).
void vrTableMask(int eye, float tableFromNdc[16], float fade[2], bool* sphere);
// The mask's shape: 0 the table, 1 the bubble, 2 the window
int vrMaskShape();

}  // namespace gx

#endif
