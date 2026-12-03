"""Probe the pinned SAPIEN ray-tracing renderer on an allocated GPU."""
import json
from pathlib import Path
import numpy as np
import sapien.core as sapien
import sapien.render

engine=sapien.Engine()
renderer=sapien.SapienRenderer()
engine.set_renderer(renderer)
sapien.render.set_camera_shader_dir('rt')
scene=engine.create_scene()
scene.add_ground(0)
scene.set_ambient_light([.5,.5,.5])
camera=scene.add_camera('probe',64,64,1.0,.1,10)
camera.set_pose(sapien.Pose([0,0,1],[1,0,0,0]))
scene.update_render()
camera.take_picture()
image=camera.get_picture('Color')
assert image.shape==(64,64,4) and np.isfinite(image).all()
output=Path('/home/dengjjgroup/zhuangxy/vlajepa_context_scaling/robotwin_training/20261115/RENDER_PASS.json')
output.write_text(json.dumps({'renderer':'sapien3_rt','shape':list(image.shape),'finite':True}))
print(output.read_text(),flush=True)
