import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import os
import sys

# Add root project directory to path to allow importing `api`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock the model loading before importing the app
@patch('api.load_shap_e_models')
def mock_load_models(mock_load):
    mock_load.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
    from api import app
    return app

app = mock_load_models()
client = TestClient(app)

@pytest.fixture
def mock_generate_mesh():
    with patch('api.generate_3d_mesh_shap_e') as mock_generate:
        yield mock_generate

@pytest.fixture
def mock_save_mesh():
    with patch('api.save_mesh') as mock_save:
        yield mock_save

@pytest.fixture
def mock_image_processing():
    with patch('api.load_image') as mock_load, \
         patch('api.remove_background') as mock_remove, \
         patch('api.preprocess_image') as mock_preprocess, \
         patch('PIL.Image.fromarray') as mock_fromarray:
        
        mock_remove.return_value = MagicMock()
        # Mock the save method on the object returned by fromarray
        mock_fromarray.return_value.save = MagicMock()
        
        yield mock_load, mock_remove, mock_preprocess, mock_fromarray


def test_upload_image(mock_generate_mesh, mock_save_mesh, mock_image_processing, test_image_path):
    """Test the /upload-image endpoint."""
    
    # Mock the return value of the mesh generation
    mock_generate_mesh.return_value = MagicMock()

    with open(test_image_path, "rb") as f:
        response = client.post("/upload-image", files={"file": ("test.png", f, "image/png")})

    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert "nobg_url" in data
    assert "obj_url" in data
    
    session_id = data["id"]
    assert data["nobg_url"] == f"/image/{session_id}_nobg.png"
    assert data["obj_url"] == f"/model/{session_id}.obj"

    # Check that our mocks were called
    mock_image_processing[0].assert_called() # load_image
    mock_image_processing[1].assert_called() # remove_background
    mock_image_processing[2].assert_called() # preprocess_image
    mock_image_processing[3].return_value.save.assert_called() # saving the no-bg image
    mock_generate_mesh.assert_called_once()
    mock_save_mesh.assert_called_once()

    # Cleanup created files
    input_path = f"input/{session_id}.png"
    nobg_path = f"output/{session_id}_nobg.png"
    obj_path = f"output/{session_id}.obj"
    if os.path.exists(input_path):
        os.remove(input_path)
    if os.path.exists(nobg_path):
        os.remove(nobg_path)
    if os.path.exists(obj_path):
        os.remove(obj_path)


def test_get_image_not_found():
    """Test getting a non-existent image."""
    response = client.get("/image/non_existent_file.png")
    assert response.status_code == 404
    assert response.json() == {"error": "File not found"}

def test_get_model_not_found():
    """Test getting a non-existent model."""
    response = client.get("/model/non_existent_file.obj")
    assert response.status_code == 404
    assert response.json() == {"error": "File not found"}

@patch('api.FileResponse')
def test_get_image_found(mock_fileresponse, tmpdir):
    """Test getting an existing image."""
    # Create a dummy file
    p = tmpdir.join("test_image.png")
    p.write("dummy content")
    
    with patch('api.os.path.exists') as mock_exists:
        mock_exists.return_value = True
        # The path in FileResponse will be relative to the api.py file
        # so we need to adjust the mock
        with patch('api.f"output/test_image.png"', str(p)):
             client.get("/image/test_image.png")

    mock_fileresponse.assert_called_with(f"output/test_image.png")


@patch('api.FileResponse')
def test_get_model_found(mock_fileresponse, tmpdir):
    """Test getting an existing model."""
    p = tmpdir.join("test_model.obj")
    p.write("dummy content")
    
    with patch('api.os.path.exists') as mock_exists:
        mock_exists.return_value = True
        with patch('api.f"output/test_model.obj"', str(p)):
            client.get("/model/test_model.obj")

    mock_fileresponse.assert_called_with(f"output/test_model.obj")