"""SLAM and the object recognition run in a process of their own, so they never slow the simulation down.

The simulation sends it sensor readings; it sends back the map and the recognition picture. Sweeps of the
LiDAR that arrive faster than they can be matched still move the estimate on (by odometry): none are lost.
"""
import copy
import multiprocessing as mp
import queue
import traceback

from .panel import draw
from .detector import Detector, prepare
from .system import Slam

BACKLOG = 2                 # sweeps waiting beyond this are not matched, only followed by odometry


class Core:
    """what the worker does with each message (also used directly by the tests)"""
    def __init__(self, standing, detector=None):
        self.standing, self.detector = standing, detector
        self.slam = Slam(standing)

    def pose_at(self, readings):
        """the estimate, carried on to the moment a camera picture was taken"""
        track = copy.copy(self.slam.odometry).predict(self.slam.pose, readings, self.standing)[0]
        return track[-1] if track else self.slam.pose

    def look(self, camera):
        """returns (recognition picture, names seen) or None"""
        if self.detector is None:
            return None
        labels, sure = self.detector(prepare(camera['rgb']))
        self.slam.see(labels, sure, camera, self.pose_at(camera['odometry']))
        seen = self.slam.objects.seen_now if self.slam.status == 'tracking' else []
        return draw(camera['rgb'], labels, sure, camera['depth'][:labels.shape[0], :labels.shape[1]]), list(seen)


def run(inbox, outbox, standing):
    try:
        try:
            detector, problem = Detector(), ''
        except Exception as error:                    # no model file, or no ONNX Runtime: SLAM still works
            detector, problem = None, str(error)
        core, epoch = Core(standing, detector), 0
        outbox.put(('ready', epoch, problem))
        while True:
            batch = [inbox.get()]
            while True:
                try:
                    batch.append(inbox.get_nowait())
                except queue.Empty:
                    break
            waiting = sum(kind == 'packet' for kind, *_ in batch)
            newest = max((n for n, (kind, *_) in enumerate(batch) if kind == 'camera'), default=-1)
            moved = False
            for n, (kind, *value) in enumerate(batch):
                if kind == 'quit':
                    return
                if kind == 'reset':
                    core, epoch = Core(standing, detector), value[0]
                elif kind == 'forget':
                    core.slam.forget(value[0])
                elif kind == 'packet':
                    if waiting > BACKLOG:
                        core.slam.skip(value[0])
                    else:
                        core.slam.process(value[0])
                    waiting -= 1
                    moved = True
                elif kind == 'camera' and n == newest:
                    seen = core.look(value[0])
                    if seen:
                        outbox.put(('picture', epoch, seen))
            if moved:
                outbox.put(('map', epoch, core.slam.snapshot()))
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:
        outbox.put(('error', 0, traceback.format_exc()))


class Client:
    """the simulation's side"""
    def __init__(self, standing):
        context = mp.get_context('spawn')
        self.inbox, self.outbox = context.Queue(), context.Queue()
        self.process = context.Process(target=run, args=(self.inbox, self.outbox, standing), daemon=True)
        self.process.start()
        self.epoch = 0
        self.map, self.picture, self.seen, self.problem = None, None, [], None

    def reset(self):
        self.epoch += 1
        self.map, self.picture, self.seen = None, None, []
        self.inbox.put(('reset', self.epoch))

    def send(self, packet):
        self.inbox.put(('packet', packet))

    def forget(self, key):
        self.inbox.put(('forget', key))

    def look(self, camera):
        self.inbox.put(('camera', camera))

    def poll(self):
        """takes in what has arrived; returns True if there is a newer map"""
        new = False
        while True:
            try:
                kind, epoch, value = self.outbox.get_nowait()
            except queue.Empty:
                return new
            if kind in ('ready', 'error') and value:
                self.problem = value
                print('SLAM process:', value)
            elif epoch != self.epoch:
                continue
            elif kind == 'map':
                self.map, new = value, True
            elif kind == 'picture':
                self.picture, self.seen = value

    def close(self):
        if self.process.is_alive():
            self.inbox.put(('quit',))
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()


class Local:
    """the same work done at once, in this process: for runs without a window, where simulated time waits"""
    def __init__(self, standing):
        try:
            self.detector, self.problem = Detector(), None
        except Exception as error:
            self.detector, self.problem = None, str(error)
        self.standing = standing
        self.process = self
        self.reset()

    def reset(self):
        self.core = Core(self.standing, self.detector)
        self.map, self.picture, self.seen, self.new = None, None, [], False

    def send(self, packet):
        self.core.slam.process(packet)
        self.map, self.new = self.core.slam.snapshot(), True

    def look(self, camera):
        found = self.core.look(camera)
        if found:
            self.picture, self.seen = found

    def forget(self, key):
        self.core.slam.forget(key)

    def poll(self):
        new, self.new = self.new, False
        return new

    def is_alive(self):
        return True

    def close(self):
        pass
