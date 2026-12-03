// Draw distances changed while playing (Meta Quest's VR settings), and the
// adaptive draw distance, after WakerQuest's: while the game runs below its
// frame rate in ordinary play on the headset, the distances map objects,
// static objects and actors are drawn to shrink a step at a time; once it
// holds its frame rate again they grow back.
//
// The decomp asks for them every frame (decomp-patches/
// zzzzzz-vr-02-draw-distance-live.patch): GXPC_NpcDrawDistance,
// GXPC_ActorDrawDistance and GXPC_AdaptiveDrawDistance; TMarDirector::direct
// says what the game is doing (GXPC_SetPlayState) and when a stage starts
// (GXPC_DrawDistanceNewStage), and every display copy counts a frame
// (drawDistFrame).
#ifndef SMS_GX_DRAWDIST_H
#define SMS_GX_DRAWDIST_H

namespace gx {

// One setting (settings.txt or the environment); false when the key is not
// one of these: SMS_VR_NPC_DISTANCE (m, 0 = no limit), SMS_VR_ACTOR_DISTANCE
// (m), SMS_VR_ADAPTIVE (0/1), SMS_VR_ADAPTIVE_MIN (the smallest share, 0.3-1).
// They are read from the environment at the first use; gx_xr passes
// settings.txt's again whenever the file changes.
bool drawDistSetting(const char* key, const char* value);

// The adaptive draw distance works only on the headset (gx_xr, once its
// session exists), with the headset's refresh rate (Hz): at 72 or 80 Hz the
// game cannot show exactly 30 fps, so less is asked of it.
void drawDistSetXr(bool active);
void drawDistSetRefresh(float hz);

// Once per game frame (display copy), `now` in seconds.
void drawDistFrame(double now);

}  // namespace gx

extern "C" {
// cm: the characters' (NPCs') draw distance, `fallback` (SMS_NPC_DRAW_DISTANCE)
// when SMS_VR_NPC_DISTANCE is not set; 0 or less is no limit.
float GXPC_NpcDrawDistance(float fallback);
// cm: the actors' draw distance, `fallback` (SMS_ACTOR_DRAW_DISTANCE) when
// SMS_VR_ACTOR_DISTANCE is not set.
float GXPC_ActorDrawDistance(float fallback);
// cm: `dist` shortened by the adaptive draw distance (down to
// SMS_VR_ADAPTIVE_MIN of it), never below 25 m (nor below `dist`, when that is
// less); unchanged in talks and cutscenes, and 0 or less (no limit) as it is.
float GXPC_AdaptiveDrawDistance(float dist);
// 1 ordinary play, 2 a talk or a cutscene, 0 anything else; once a frame.
void GXPC_SetPlayState(int state);
// A stage starts: back to the full distance.
void GXPC_DrawDistanceNewStage(void);
}

#endif
