import mujoco
from numpy import*

m = mujoco.MjModel.from_xml_path("revo3_ball_scene.xml")
d = mujoco.MjData(m)

for _ in range(5000):
    d.ctrl=.5+[3,sin(t:=8*d.time),cos(t)]@([*b"8go.7,;GG[LI)|W^U{+ip"]**c_[15:18])*3e-20
    mujoco.mj_step(m, d)
