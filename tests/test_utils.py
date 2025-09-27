import pytest
import numpy as np
from PIL import Image
import os
import cv2
from unittest.mock import patch, MagicMock

from utils import (
    load_image,
    remove_background,
    preprocess_image,
    save_mesh,
    load_shap_e_models,
    generate_3d_mesh_shap_e
)

def test_load_image(test_image_path):
    """Test loading a valid image."""
    img = load_image(test_image_path)
    assert isinstance(img, np.ndarray)
    assert img.shape == (10, 10, 3)

def test_load_image_not_found():
    """Test loading a non-existent image."""
    with pytest.raises(ValueError):
        load_image("non_existent_image.png")

@patch("utils.remove")
def test_remove_background(mock_remove, test_image_path):
    """Test background removal."""
    # Create a dummy RGBA image to be returned by the mock
    dummy_output_img = Image.new('RGBA', (10, 10), (255, 0, 0, 255))
    mock_remove.return_value = dummy_output_img

    img = cv2.imread(test_image_path)
    result = remove_background(img)
    
    mock_remove.assert_called_once()
    assert isinstance(result, np.ndarray)
    assert result.shape == (10, 10, 4) # Should be RGBA

def test_preprocess_image():
    """Test image preprocessing."""
    img_array = np.uint8(np.zeros((100, 150, 3)))
    img = Image.fromarray(img_array)
    processed_img = preprocess_image(img, target_size=(50, 50))
    assert isinstance(processed_img, Image.Image)
    assert processed_img.size == (50, 50)

def test_save_mesh(test_mesh, tmpdir):
    """Test saving a mesh to a file."""
    # Test OBJ
    obj_path = os.path.join(str(tmpdir), "test.obj")
    save_mesh(test_mesh, obj_path)
    assert os.path.exists(obj_path)
    with open(obj_path, 'r') as f:
        content = f.read()
        assert 'v 0.000000 0.000000 0.000000' in content
        assert 'f 1 2 3' in content

    # Test STL
    stl_path = os.path.join(str(tmpdir), "test.stl")
    save_mesh(test_mesh, stl_path)
    assert os.path.exists(stl_path)

    # Test unsupported format
    with pytest.raises(ValueError):
        save_mesh(test_mesh, os.path.join(str(tmpdir), "test.txt"))

@patch("utils.torch.device")
@patch("utils.load_model")
@patch("utils.diffusion_from_config")
def test_load_shap_e_models(mock_diffusion, mock_load_model, mock_device):
    """Test the shap-e model loading function."""
    mock_device.return_value = "cpu"
    mock_load_model.return_value = MagicMock()
    mock_diffusion.return_value = MagicMock()
    
    device, xm, model, diffusion = load_shap_e_models()
    
    assert device == "cpu"
    assert mock_load_model.call_count == 2
    mock_diffusion.assert_called_once()

@patch("utils.sample_latents")
@patch("utils.decode_latent_mesh")
def test_generate_3d_mesh_shap_e(mock_decode_latent, mock_sample_latents, test_mesh):
    """Test the 3D mesh generation function."""
    mock_sample_latents.return_value = [MagicMock()]
    
    # Mock the TriMesh object that decode_latent_mesh returns
    mock_tri_mesh = MagicMock()
    mock_tri_mesh.verts.cpu().numpy.return_value = test_mesh.vertices
    mock_tri_mesh.faces.cpu().numpy.return_value = test_mesh.faces
    mock_decode_latent.return_value = mock_tri_mesh

    image = Image.new('RGB', (256, 256))
    device = "cpu"
    xm = MagicMock()
    model = MagicMock()
    diffusion = MagicMock()

    mesh = generate_3d_mesh_shap_e(image, device, xm, model, diffusion)

    mock_sample_latents.assert_called_once()
    mock_decode_latent.assert_called_once()
    assert isinstance(mesh, trimesh.Trimesh)
    np.testing.assert_array_equal(mesh.vertices, test_mesh.vertices)
    np.testing.assert_array_equal(mesh.faces, test_mesh.faces)