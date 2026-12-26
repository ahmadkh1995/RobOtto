"""Trains the object recognition network and saves it as assets/detector.onnx.

    pip install jax onnx                                  (only needed for training)
    python tools/make_dataset.py 9000 data/train.npz
    SEED=2 python tools/make_dataset.py 600 data/check.npz
    python tools/train_detector.py data/train.npz data/check.npz

A small encoder-decoder network gives every pixel a class. It is small enough to train on a laptop's
processor, and runs in a few hundredths of a second.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp

from robotto.slam.detector import CLASSES, MODEL

N = len(CLASSES)
# name: (channels in, channels out, step, spacing)
LAYERS = dict(e1=(3, 16, 2, 1), e1b=(16, 24, 1, 1), e2=(24, 32, 2, 1), e2b=(32, 32, 1, 1), e3=(32, 64, 2, 1), e3b=(64, 64, 1, 1),
              e4=(64, 96, 2, 1), e4b=(96, 96, 1, 2), d3=(160, 64, 1, 1), d2=(96, 32, 1, 1), d1=(56, 24, 1, 1))
CROP = (128, 224)


def conv(x, w, step=1, space=1):
    pad = space * (w.shape[2] // 2)
    return jax.lax.conv_general_dilated(x, w, (step, step), [(pad, pad)] * 2, rhs_dilation=(space, space),
                                        dimension_numbers=('NCHW', 'OIHW', 'NCHW'))


def start(key):
    params, stats = {}, {}
    for name, (i, o, _, _) in LAYERS.items():
        key, k = jax.random.split(key)
        params[name] = dict(w=jax.random.normal(k, (o, i, 3, 3)) * np.sqrt(2 / (i * 9)), g=jnp.ones(o), b=jnp.zeros(o))
        stats[name] = dict(mean=jnp.zeros(o), var=jnp.ones(o))
    params['out'] = dict(w=jax.random.normal(key, (N, 24, 1, 1)) * 0.05, b=jnp.zeros(N).at[0].set(3.0))
    return params, stats


def forward(params, stats, x, train):
    new = {}

    def layer(name, x):
        p, (_, _, step, space) = params[name], LAYERS[name]
        x = conv(x, p['w'], step, space)
        if train:
            mean, var = x.mean((0, 2, 3)), x.var((0, 2, 3))
            new[name] = dict(mean=0.97 * stats[name]['mean'] + 0.03 * mean, var=0.97 * stats[name]['var'] + 0.03 * var)
        else:
            mean, var = stats[name]['mean'], stats[name]['var']
        x = (x - mean[:, None, None]) * (p['g'] / jnp.sqrt(var + 1e-4))[:, None, None] + p['b'][:, None, None]
        return jax.nn.relu(x)

    def up(x):
        return jax.image.resize(x, (*x.shape[:2], x.shape[2] * 2, x.shape[3] * 2), 'bilinear')

    a = layer('e1b', layer('e1', x))
    b = layer('e2b', layer('e2', a))
    c = layer('e3b', layer('e3', b))
    d = layer('e4b', layer('e4', c))
    c = layer('d3', jnp.concatenate([up(d), c], 1))
    b = layer('d2', jnp.concatenate([up(c), b], 1))
    a = layer('d1', jnp.concatenate([up(b), a], 1))
    return conv(a, params['out']['w']) + params['out']['b'][:, None, None], new


def loss_fn(params, stats, images, labels, weights):
    x = images.astype(jnp.float32).transpose(0, 3, 1, 2) / 255.0
    scores, new = forward(params, stats, x, True)
    logp = jax.nn.log_softmax(scores, axis=1)
    picked = jnp.take_along_axis(logp, labels[:, None].astype(jnp.int32), 1)[:, 0]
    w = weights[labels]
    return -(picked * w).sum() / w.sum(), new


@jax.jit
def step(params, stats, mom, images, labels, weights, lr, t):
    (loss, new), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, stats, images, labels, weights)
    m, v = mom
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, grads)
    v = jax.tree.map(lambda v, g: 0.99 * v + 0.01 * g * g, v, grads)
    params = jax.tree.map(lambda p, m, v: p * (1 - 0.01 * lr) - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.99 ** t)) + 1e-8),
                          params, m, v)
    return params, new, (m, v), loss


def batch(rng, images, labels, wanted, size=8):
    """random cut-outs, often round a rare object, mirrored and with changed light and colour"""
    ch, cw = CROP
    xs, ys = np.zeros((size, ch, cw, 3), np.uint8), np.zeros((size, ch // 2, cw // 2), np.uint8)
    for k in range(size):
        if rng.random() < 0.65:
            c = rng.integers(1, N)
            i = wanted[c][rng.integers(len(wanted[c]))]
            v, u = np.nonzero(labels[i] == c)
            j = rng.integers(len(v))
            top = int(np.clip(2 * v[j] - rng.integers(8, ch - 8), 0, images.shape[1] - ch)) // 2 * 2
            left = int(np.clip(2 * u[j] - rng.integers(8, cw - 8), 0, images.shape[2] - cw)) // 2 * 2
        else:
            i = rng.integers(len(images))
            top, left = 2 * rng.integers((images.shape[1] - ch) // 2 + 1), 2 * rng.integers((images.shape[2] - cw) // 2 + 1)
        x = images[i, top:top + ch, left:left + cw].astype(np.float32)
        y = labels[i, top // 2:(top + ch) // 2, left // 2:(left + cw) // 2]
        x = (x - 90) * rng.uniform(0.8, 1.25) + 90 * rng.uniform(0.7, 1.35)
        x = x * rng.uniform(0.9, 1.1, 3).astype(np.float32) + rng.standard_normal(x.shape, np.float32) * rng.uniform(0, 5)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs[k], ys[k] = np.clip(x, 0, 255), y
    return xs, ys


def score(params, stats, images, labels):
    run = jax.jit(lambda x: forward(params, stats, x.astype(jnp.float32).transpose(0, 3, 1, 2) / 255.0, False)[0].argmax(1))
    hit, union = np.zeros(N), np.zeros(N)
    right = total = 0
    for k in range(0, len(images) - 7, 8):
        got = np.asarray(run(images[k:k + 8]))
        want = labels[k:k + 8]
        for c in range(N):
            a, b = got == c, want == c
            hit[c] += (a & b).sum()
            union[c] += (a | b).sum()
        right += (got == want).sum()
        total += want.size
    return right / total, hit / np.maximum(union, 1)


def export(params, stats, path=MODEL):
    """writes the network in the ONNX format, with the normalisation folded into the convolutions"""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    nodes, weights = [], []

    def const(name, value):
        weights.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def layer(name, x, out=None):
        p, (_, _, step, space) = params[name], LAYERS[name]
        k = np.asarray(p['g']) / np.sqrt(np.asarray(stats[name]['var']) + 1e-4)
        w = np.asarray(p['w']) * k[:, None, None, None]
        b = np.asarray(p['b']) - np.asarray(stats[name]['mean']) * k
        nodes.append(helper.make_node('Conv', [x, const(name + '_w', w.astype(np.float32)), const(name + '_b', b.astype(np.float32))],
                                      [name + '_c'], strides=[step, step], dilations=[space, space], pads=[space] * 4))
        nodes.append(helper.make_node('Relu', [name + '_c'], [name]))
        return name

    const('twice', np.array([1, 1, 2, 2], np.float32))

    def up(x, skip, name):
        nodes.append(helper.make_node('Resize', [x, '', 'twice'], [name + '_up'], mode='linear', coordinate_transformation_mode='half_pixel'))
        nodes.append(helper.make_node('Concat', [name + '_up', skip], [name + '_in'], axis=1))
        return layer(name, name + '_in')

    a = layer('e1b', layer('e1', 'image'))
    b = layer('e2b', layer('e2', a))
    c = layer('e3b', layer('e3', b))
    d = layer('e4b', layer('e4', c))
    c = up(d, c, 'd3')
    b = up(c, b, 'd2')
    a = up(b, a, 'd1')
    nodes.append(helper.make_node('Conv', [a, const('out_w', np.asarray(params['out']['w'])), const('out_b', np.asarray(params['out']['b']))], ['scores']))
    graph = helper.make_graph(nodes, 'detector', [helper.make_tensor_value_info('image', TensorProto.FLOAT, [1, 3, 176, 320])],
                              [helper.make_tensor_value_info('scores', TensorProto.FLOAT, [1, N, 88, 160])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main(train, check, steps=int(os.environ.get('STEPS', 9000))):
    data, test = np.load(train), np.load(check)
    images, labels = data['images'], data['labels']
    share = np.bincount(labels[::4].ravel(), minlength=N) / labels[::4].size
    weights = jnp.array(np.clip((np.median(share[1:]) / np.maximum(share, 1e-6)) ** 0.35, 0.5, 2.5), jnp.float32)
    counts = np.stack([np.bincount(y.ravel(), minlength=N) for y in labels])
    wanted = {c: np.nonzero(counts[:, c] > 12)[0] for c in range(1, N)}
    rng = np.random.default_rng(0)
    params, stats = start(jax.random.PRNGKey(0))
    mom = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))
    if os.path.exists(train + '.state'):                                      # carry on where it stopped
        import pickle
        params, stats, mom, first = pickle.load(open(train + '.state', 'rb'))
    else:
        first = 0
    t0, losses = time.time(), []
    budget = float(os.environ.get('MINUTES', 1e9)) * 60
    for t in range(first, steps):
        lr = 4e-3 * min(1, (t + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * t / steps)))
        xs, ys = batch(rng, images, labels, wanted)
        params, stats, mom, loss = step(params, stats, mom, xs, ys, weights, lr, t + 1)
        losses.append(float(loss))
        if t % 250 == 249 or t == steps - 1 or time.time() - t0 > budget:
            acc, iou = score(params, stats, test['images'][:160], test['labels'][:160])
            print(f'step {t + 1}  loss {np.mean(losses[-250:]):.3f}  pixels right {acc:.3f}  mean IoU {iou[1:].mean():.3f}  {time.time() - t0:.0f}s', flush=True)
            import pickle
            pickle.dump((params, stats, mom, t + 1), open(train + '.state', 'wb'))
            export(params, stats)
            if time.time() - t0 > budget:
                return
    acc, iou = score(params, stats, test['images'], test['labels'])
    print(f'final: pixels right {acc:.3f}, mean IoU {iou[1:].mean():.3f}')
    print('  '.join(f'{n} {v:.2f}' for n, v in zip(CLASSES, iou)))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
