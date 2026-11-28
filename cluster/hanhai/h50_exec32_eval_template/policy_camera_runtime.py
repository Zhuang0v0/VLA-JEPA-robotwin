"""Collect only policy-consumed cameras after the unmodified scene is initialized."""
POLICY_CAMERAS=('head_camera','left_camera','right_camera')

def restrict_policy_cameras(env):
    cameras=env.cameras
    data_type=getattr(env,'data_type',{})
    if data_type.get('pointcloud',False) or data_type.get('third_view',False):
        raise RuntimeError('Policy camera selection supports RGB evaluation without pointcloud or third_view')
    if not cameras.collect_head_camera or not cameras.collect_wrist_camera:
        raise RuntimeError('Three-view policy requires head and both wrist cameras')
    names=list(cameras.static_camera_name)
    values=list(cameras.static_camera_list)
    if len(names)!=len(values) or names.count('head_camera')!=1:
        raise RuntimeError('Unexpected static camera mapping')
    # Keep all initialized cameras in the scene: scene construction, RNG use,
    # physics, poses, lighting and the three policy camera objects stay intact.
    selected=[(name,camera) for name,camera in zip(names,values) if name=='head_camera']
    # Hold strong references too: no omitted camera should be destroyed as a
    # side effect of replacing the Python capture list.
    unused=getattr(cameras,'_policy_unused_static_cameras',{})
    unused.update({name:camera for name,camera in zip(names,values) if name!='head_camera'})
    cameras._policy_unused_static_cameras=unused
    cameras.static_camera_name=[name for name,_ in selected]
    cameras.static_camera_list=[camera for _,camera in selected]
    cameras.static_camera_num=len(selected)
    return dict(policy_cameras=list(POLICY_CAMERAS),omitted_static_captures=[name for name in names if name!='head_camera'],
                scene_cameras_removed=False,shader_changed=False,denoiser_changed=False)
