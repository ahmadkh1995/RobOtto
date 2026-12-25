"""Opens the viewer window and runs the robot."""
import time
import numpy as np
import mujoco
import mujoco.viewer

from .behaviour.robot import Robot
from .config import CW, CH
from .motion.flight import draw_discs
from .perception.camera import camera_capture, camera_views
from .perception.lidar import lidar_scan, lidar_panel
from .perception.segmentation import segmentation_panel, visible
from .simulation import m, d
from .ui.draw import shrink
from .ui.panels import talk_panel
from .voice.io import Voice, heard


def main():
    robot, voice, said = Robot(), Voice(), ''
    colour, depth, segment = (mujoco.Renderer(m, CH, CW) for _ in range(3))
    depth.enable_depth_rendering()
    segment.enable_segmentation_rendering()
    robot.look_around = lambda: visible(segment)
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = (0.2, -0.3, 0.5)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 4.0, 60, -30
        look = np.array(v.cam.lookat)
        last, frame = time.time(), 0
        while v.is_running():
            now = time.time()
            with v.lock():
                # a double click selects a point: the floor is body 0, and its local position is the point itself
                p = getattr(v, 'perturb', None)
                if p is not None and p.select == 0 and np.any(p.localpos):
                    robot.clicked = np.array(p.localpos[:2])
                az, el = np.radians(v.cam.azimuth), np.radians(v.cam.elevation)
                robot.me = np.array(v.cam.lookat[:2]) - v.cam.distance * np.cos(el) * np.array([np.cos(az), np.sin(az)])
                if not heard.empty():
                    said = heard.get()
                    robot.command(said)
                robot.step(min(now - last, 0.05))
                look += (np.array([d.qpos[0], d.qpos[1], max(0.45, d.qpos[2] * 0.6)]) - look) * 0.03
                v.cam.lookat[:] = look
                lidar_scan()
                v.user_scn.ngeom = 0
                draw_discs(v.user_scn)
            voice.update(robot)
            last = now
            frame += 1
            vp = v.viewport
            if frame % 4 == 0 and vp is not None and hasattr(v, 'set_images'):
                windows = []
                size = int(min(400, vp.width * 0.35, vp.height * 0.45))
                if size > 100:
                    windows.append((mujoco.MjrRect(vp.left + vp.width - size - 12, vp.bottom + 12, size, size),
                                    shrink(lidar_panel(), size, size)))
                    rgb, z, seg = camera_capture(colour, depth, segment)
                    swide = int(min(CW, vp.width - size - 40, vp.width * 0.45))
                    if swide > 240:
                        stall = swide * CH // CW
                        windows.append((mujoco.MjrRect(vp.left + 12, vp.bottom + 12, swide, stall),
                                        segmentation_panel(rgb, z, seg, swide, stall)))
                    tall = int(min(size * (2 * CH + 4) / CW, vp.height - size - 36))
                    wide = tall * CW // (2 * CH + 4)
                    if tall > 120:
                        windows.append((mujoco.MjrRect(vp.left + vp.width - wide - 12, vp.bottom + vp.height - tall - 12, wide, tall),
                                        shrink(camera_views(rgb, z), wide, tall)))
                    talk = int(min(640, vp.width - wide - 40)) // 4 * 4
                    if talk > 280:
                        windows.append((mujoco.MjrRect(vp.left + 12, vp.bottom + vp.height - 150 - 12, talk, 150),
                                        talk_panel(robot, voice, said, talk)))
                if windows:
                    v.set_images(windows)
            v.sync()
            time.sleep(max(0, 1 / 60 - (time.time() - now)))
    voice.ears.terminate()
