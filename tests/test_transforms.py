import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from holocron import transforms as T
from holocron.transforms.interpolation import ResizeMethod


def test_resize():
    # Arg check
    with pytest.raises(ValueError):
        T.Resize(16)

    with pytest.raises(TypeError):
        T.Resize((16, 16), mode="stretch")

    with pytest.raises(TypeError):
        T.Resize((16, 16), mode="pad")

    img1 = np.full((16, 32, 3), 255, dtype=np.uint8)
    img2 = np.full((32, 16, 3), 255, dtype=np.uint8)
    tf = T.Resize((32, 32), mode=ResizeMethod.PAD)
    assert isinstance(tf, nn.Module)

    # PIL Image
    out = tf(Image.fromarray(img1))
    assert isinstance(out, Image.Image)
    assert out.size == (32, 32)
    np_out = np.asarray(out)
    assert np.allclose(np_out[8:-8], 255, rtol=1e-4)
    assert np.allclose(np_out[:8], 0, rtol=1e-4)
    assert np.allclose(np_out[-8:], 0, rtol=1e-4)
    out = tf(Image.fromarray(img2))
    assert isinstance(out, Image.Image)
    assert out.size == (32, 32)
    np_out = np.asarray(out)
    assert np.allclose(np_out[:, 8:-8], 255, rtol=1e-4)
    assert np.allclose(np_out[:, :8], 0, rtol=1e-4)
    assert np.allclose(np_out[:, -8:], 0, rtol=1e-4)
    # Squish
    out = T.Resize((32, 32), mode=ResizeMethod.SQUISH)(Image.fromarray(img1))
    assert np.allclose(np.asarray(out), 255, rtol=1e-4)

    # Tensor
    out = tf(torch.from_numpy(img1).to(dtype=torch.float32).permute(2, 0, 1) / 255)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 32, 32)
    np_out = out.numpy()
    assert np.allclose(np_out[:, 8:-8], 1, rtol=1e-4)
    assert np.allclose(np_out[:, :8], 0, rtol=1e-4)
    assert np.allclose(np_out[:, -8:], 0, rtol=1e-4)
    out = tf(torch.from_numpy(img2).to(dtype=torch.float32).permute(2, 0, 1) / 255)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 32, 32)
    np_out = out.numpy()
    assert np.allclose(np_out[:, :, 8:-8], 1, rtol=1e-4)
    assert np.allclose(np_out[:, :, :8], 0, rtol=1e-4)
    assert np.allclose(np_out[:, :, -8:], 0, rtol=1e-4)


def test_randomzoomout():
    # Arg check
    with pytest.raises(ValueError):
        T.RandomZoomOut(224)

    with pytest.raises(ValueError):
        T.RandomZoomOut((16, 16), (1, 0.5))

    pil_img = Image.fromarray(np.full((64, 64, 3), 255, dtype=np.uint8))
    torch_img = torch.ones((3, 64, 64), dtype=torch.float32)
    tf = T.RandomZoomOut((32, 32), scale=(0.5, 0.5))
    assert isinstance(tf, nn.Module)

    # PIL Image
    out = tf(pil_img)
    assert isinstance(out, Image.Image)
    assert out.size == (32, 32)
    np_out = np.asarray(out)
    assert np.allclose(np_out[16, 16], 255, rtol=1e-4)
    assert np_out.mean() < 255

    # Tensor
    out = tf(torch_img)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, 32, 32)
    np_out = np.asarray(out)
    assert np.allclose(np_out[:, 16, 16], 1, rtol=1e-4)
    assert np_out.mean() < 1


def test_fitted_size():
    x = torch.ones(2, 3, 1, 16)
    padded = T.Resize((4, 4), ResizeMethod.PAD)(x)
    assert padded.shape == (2, 3, 4, 4)
    assert torch.equal(T.RandomZoomOut((4, 4), (1, 1))(x), padded)
    with pytest.raises(ValueError):
        T.RandomZoomOut((4, 4), (0, 1))


def test_padded_resize_filters_high_frequencies():
    x = (torch.arange(20) % 2).float().expand(1, 10, 20)
    padded = T.Resize((4, 4), ResizeMethod.PAD, antialias=False)(x)[:, 1:3]
    unfiltered = T.Resize((2, 4), antialias=False)(x)
    assert torch.equal(padded, T.Resize((2, 4))(x))
    assert not torch.equal(padded, unfiltered)
    assert torch.equal(T.RandomZoomOut((4, 4), (1, 1), antialias=False)(x)[:, 1:3], unfiltered)
