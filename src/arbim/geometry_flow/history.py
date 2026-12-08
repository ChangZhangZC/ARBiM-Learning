"""Causal detection windows with independent sampling and inference intervals."""
import numpy as np

def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value

class WindowHistory:
    def __init__(self, t, stride, inference_stride):
        self.t = positive_int(t, "window_size")
        self.stride = positive_int(stride, "sampling_stride")
        self.inference_stride = positive_int(inference_stride, "inference_stride")
        self.span = (self.t-1)*self.stride
        self.reset()

    def reset(self):
        self.frames = {}
        self.last_step = None

    def due(self, step):
        return step >= self.span and step % self.inference_stride == 0

    def needs_sample(self, step):
        if type(step) is not int or step < 0:
            raise ValueError("Expected a nonnegative integer step")
        # A sample belongs to at least one future complete detection window.
        return any((step+i*self.stride) >= self.span and
                   (step+i*self.stride) % self.inference_stride == 0
                   for i in range(self.t))

    def append(self, step, joint, features=None):
        if not self.needs_sample(step):
            raise ValueError("Unexpected sample step")
        if self.last_step is not None and step <= self.last_step:
            raise ValueError("Sample steps must increase")
        self.last_step = step
        self.frames[step] = (np.array(joint, copy=True), features)
        for old in tuple(self.frames):
            if old < step-self.span:
                del self.frames[old]

    def window(self, step):
        if not self.due(step):
            raise ValueError("Not a complete scheduled detection")
        indices = range(step-self.span, step+1, self.stride)
        if any(i not in self.frames for i in indices):
            raise ValueError("Missing scheduled history sample")
        frames = [self.frames[i] for i in indices]
        return np.stack([f[0] for f in frames])[None], [f[1] for f in frames]
