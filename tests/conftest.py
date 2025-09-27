import pytest
from PIL import Image
import numpy as np
import os
import trimesh

@pytest.fixture(scope="session")
def test_image_path(tmpdir_factory):
    """Create a temporary image file for testing."""
    img = Image.fromarray(np.uint8(np.zeros((10, 10, 3))))
    path = tmpdir_factory.mktemp("data").join("test.png")
    img.save(str(path))
    return str(path)

@pytest.fixture(scope="session")
def test_mesh():
    """Create a dummy trimesh object for testing."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return mesh