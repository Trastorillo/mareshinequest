// VR on Meta Quest, game side, after GalaxyQuest: for the screen's
// stereoscopic 3D, how far in front of the camera Mario is (sms_gx makes it
// the depth of the virtual screen: Mario stands a little in front of it, the
// world goes on behind it); for the immersive diorama, where Mario is and the
// game camera's view matrix (the one its draws are made with), while the game
// shows Mario from its own camera (not a demo's).  Built into the game
// library, as it uses the decomp's classes; called once a frame from
// port_ach_game_frame.
#include <Camera/Camera.hpp>
#include <Player/MarioAccess.hpp>
#include <math.h>

extern "C" void GXPC_SetStereoFocus(float depth); // platform/gx (0: not known)
extern "C" void GXPC_SetVrScene(const float* viewMtx, const float* marioPos, int ok); // platform/gx

extern "C" void port_vr_game_frame(void)
{
	float depth = 0.0f;
	if (gpCamera && gpMarioPos) {
		const JGeometry::TVec3<f32>& eye = gpCamera->mPosition;
		const JGeometry::TVec3<f32>& at  = gpCamera->mTarget;
		float dx = at.x - eye.x, dy = at.y - eye.y, dz = at.z - eye.z;
		float len = sqrtf(dx * dx + dy * dy + dz * dz);
		if (len > 1e-3f) {
			const JGeometry::TVec3<f32>& m = *gpMarioPos;
			depth = ((m.x - eye.x) * dx + (m.y - eye.y) * dy + (m.z - eye.z) * dz) / len;
		}
	}
	// a cutscene's camera (the intro's airport, court and jail) shows what it looks at, not Mario, who may be far
	// off or out of the shot: the focus is the distance to what it looks at, or Mario's if he is nearer, and
	// never far (a far focus with the shot's things close to the camera put them before the eyes, doubled)
	if (gpCamera && gpCamera->isDemoCamera()) {
		const JGeometry::TVec3<f32>& eye = gpCamera->mPosition;
		const JGeometry::TVec3<f32>& at  = gpCamera->mTarget;
		float dx = at.x - eye.x, dy = at.y - eye.y, dz = at.z - eye.z;
		float look = sqrtf(dx * dx + dy * dy + dz * dz);
		if (!(look > 1.0f))
			look = 1000.0f;
		if (depth > 0.0f && depth < look)
			look = depth;
		depth = look < 1000.0f ? look : 1000.0f;
	}
	GXPC_SetStereoFocus(depth > -1e30f && depth < 1e30f ? depth : 0.0f); // 0 for NaN too

	// the view matrix is read where it is (CPolarSubCamera::perform makes it
	// in the camera's movement, before the frame is drawn); demos draw from
	// their own cameras
	const bool ok = gpCamera && gpMarioPos && !gpCamera->isDemoCamera();
	GXPC_SetVrScene(ok ? &gpCamera->getUnk1EC()[0][0] : 0, ok ? &gpMarioPos->x : 0, ok);
}
