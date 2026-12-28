import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from holocron import transforms as T
from holocron.transforms.interpolation import ResizeMethod


def test_resize():
    with pytest.raises(ValueError):
        T.Resize(16)

    with pytest.raises(TypeError):
        T.Resize((16, 16), mode="stretch")

    with pytest.raises(TypeError):
        T.Resize((16, 16), mode="pad")


@pytest.mark.parametrize(("h", "w"), [(16, 32), (32, 16)])
def test_padded_resize(h, w):
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    expected = np.pad(image, ((16 - h // 2,) * 2, (16 - w // 2,) * 2, (0, 0)))
    resize = T.Resize((32, 32), ResizeMethod.PAD)
    assert isinstance(resize, nn.Module)
    pil = Image.fromarray(image)
    out = resize(pil)
    assert isinstance(out, Image.Image)
    np.testing.assert_array_equal(out, expected)
    assert np.asarray(T.Resize((32, 32))(pil)).min() == 255
    torch.testing.assert_close(resize(torch.ones(3, h, w)), torch.from_numpy(expected).permute(2, 0, 1) / 255)


def test_randomzoomout():
    with pytest.raises(ValueError):
        T.RandomZoomOut(224)

    with pytest.raises(ValueError):
        T.RandomZoomOut((16, 16), (1, 0.5))

    zoom = T.RandomZoomOut((32, 32), scale=(0.5, 0.5))
    assert isinstance(zoom, nn.Module)
    pil = zoom(Image.new("RGB", (64, 64), "white"))
    assert isinstance(pil, Image.Image)
    assert pil.size == (32, 32)
    assert pil.getpixel((16, 16)) == (255, 255, 255)
    assert np.asarray(pil).mean() < 255
    out = zoom(torch.ones(3, 64, 64))
    torch.testing.assert_close(out, torch.from_numpy(np.array(pil)).permute(2, 0, 1) / 255)


def test_fitted_size():
    assert T.Resize((100, 100), ResizeMethod.PAD).get_params(torch.empty(3, 115, 200)) == (57, 100)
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
