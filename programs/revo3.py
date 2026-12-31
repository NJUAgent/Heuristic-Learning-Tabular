"""LLM + symbolic regression refit of Revo3 commands. MIT, see LICENSE.
The original controller supplies the joint encoding. Requires NumPy, MuJoCo
and revo3_ball_scene.xml with its assets alongside this file.
"""
from pathlib import Path
import numpy as np

def policy(time):
    phase = 8 * time
    weights = [*b'8go.7,;GG[LI)|W^U{+ip'] ** np.c_[15:18]
    wave = [3, np.sin(phase), np.cos(phase)]
    return 0.5 + wave @ weights * 3e-20

if __name__ == "__main__":
    import mujoco as mj
    scene = Path(__file__).with_name("revo3_ball_scene.xml")
    model = mj.MjModel.from_xml_path(str(scene))
    state = mj.MjData(model)
    for _ in range(5000):
        state.ctrl[:] = policy(state.time)
        mj.mj_step(model, state)
    print("Elapsed seconds", round(state.time, 3))
    print("Ball position", state.body("ball").xpos)
