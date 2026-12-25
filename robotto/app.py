"""Opens the simulation window and the control centre, and runs the robot."""
import time
import numpy as np
import mujoco
import mujoco.viewer

from .behaviour.robot import Robot
from .config import CW, CH
from .motion.flight import draw_discs
from .perception.camera import camera_capture, depth_picture
from .perception.lidar import lidar_scan, lidar_panel, scan
from .perception.segmentation import segmentation_panel, visible
from .simulation import m, d
from .ui.link import Link
from .voice.io import Voice, heard
from .world.mapping import Mapper


def main():
    robot, voice, link, mapper = Robot(), Voice(), Link(), Mapper()
    colour, depth, segment = (mujoco.Renderer(m, CH, CW) for _ in range(3))
    depth.enable_depth_rendering()
    segment.enable_segmentation_rendering()
    robot.look_around = lambda: visible(segment)
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = (0.2, -0.3, 0.5)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 4.0, 60, -30
        look = np.array(v.cam.lookat)
        last, frame = time.time(), 0
        while v.is_running():
            now = time.time()
            for text in link.commands():                # typed or clicked in the control centre
                heard.put(text)
            with v.lock():
                # a double click selects a point: the floor is body 0, and its local position is the point itself
                p = getattr(v, 'perturb', None)
                if p is not None and p.select == 0 and np.any(p.localpos):
                    robot.clicked = np.array(p.localpos[:2])
                az, el = np.radians(v.cam.azimuth), np.radians(v.cam.elevation)
                robot.me = np.array(v.cam.lookat[:2]) - v.cam.distance * np.cos(el) * np.array([np.cos(az), np.sin(az)])
                if not heard.empty():
                    said = heard.get()
                    link.said('you', said)
                    robot.command(said)
                robot.step(min(now - last, 0.05))
                look += (np.array([d.qpos[0], d.qpos[1], max(0.45, d.qpos[2] * 0.6)]) - look) * 0.03
                v.cam.lookat[:] = look
                lidar_scan()
                v.user_scn.ngeom = 0
                draw_discs(v.user_scn)
            while robot.log:
                link.said('robot', robot.log.pop(0))
            voice.update(robot)
            if link.mute_clicks % 2:
                voice.toggle_mute()
            link.mute_clicks = 0
            if link.alive():
                link.microphone(voice.meter())
            for origin, points in scan['new']:
                mapper.add_lidar(origin, points)
            scan['new'] = []
            mapper.follow()
            if link.reset_map:
                mapper.reset()
                link.reset_map = False
            last = now
            frame += 1
            if frame % 5 == 0 and link.alive():
                rgb, z, seg = camera_capture(colour, depth, segment)
                sweep = lidar_panel()
                mapper.add_camera(z, seg, {t.body for t in robot.carried})
                state = link.state(robot, 'MIC: MUTED' if voice.muted else voice.status)
                state['pictures'] = dict(camera=rgb, depth=depth_picture(z), segment=segmentation_panel(rgb, z, seg, *link.segment_size),
                                         lidar=sweep[1:335, 1:-1], range=sweep[345:-1, 1:-1])
                state['map'] = mapper.snapshot()
                link.show(state)
            v.sync()
            time.sleep(max(0, 1 / 60 - (time.time() - now)))
    link.close()
    voice.close()
