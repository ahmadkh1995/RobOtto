"""Recognises objects in the camera picture with a small neural network (trained by tools/train_detector.py).

It runs with ONNX Runtime, which is installed together with the speech recognition.
"""
import os
import numpy as np

CLASSES = ['background', 'apple', 'bag', 'ball', 'banana', 'bin', 'book', 'bottle', 'bowl', 'cabinet', 'chair', 'clock', 'crate', 'cup',
           'lamp', 'laptop', 'orange', 'phone', 'pillow', 'plant', 'shelf', 'shoe', 'sofa', 'stool', 'suitcase', 'table', 'tv', 'tv stand', 'vase']
WIDTH, HEIGHT = 320, 176                       # the size the network looks at
MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'assets', 'detector.onnx')


def prepare(rgb):
    """the 640 x 362 camera picture at half size: every 2 x 2 pixels averaged, the bottom rows cut off"""
    a = rgb[:HEIGHT * 2, :WIDTH * 2].astype(np.uint16)
    return ((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8)


class Detector:
    def __init__(self, path=MODEL, threads=2):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        self.session = ort.InferenceSession(path, options, providers=['CPUExecutionProvider'])

    def __call__(self, image):
        """image: HEIGHT x WIDTH x 3, from prepare(). Returns (class number, how sure) for every pixel."""
        x = image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        scores = self.session.run(None, {'image': x})[0][0]                # classes x h x w, at half size
        best = scores.argmax(0)
        top = np.take_along_axis(scores, best[None], 0)[0]
        sure = 1.0 / np.exp(scores - top[None]).sum(0)                       # the chance of the chosen class
        return np.repeat(np.repeat(best, 2, 0), 2, 1).astype(np.uint8), np.repeat(np.repeat(sure, 2, 0), 2, 1)
