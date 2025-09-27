import pytest
from unittest.mock import patch, MagicMock
import sys
import os

# This is a bit of a hack to allow importing main
# We need to add the root directory to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from main import main, parse_args

@patch('main.load_shap_e_models')
@patch('main.load_image')
@patch('main.remove_background')
@patch('main.preprocess_image')
@patch('main.generate_3d_mesh_shap_e')
@patch('main.save_mesh')
@patch('main.visualize_3d_model')
def test_main_flow(
    mock_visualize, mock_save, mock_generate, mock_preprocess,
    mock_remove_bg, mock_load_image, mock_load_models, tmpdir
):
    """Test the main execution flow of the script."""
    
    # Mock return values
    mock_load_models.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
    mock_load_image.return_value = MagicMock()
    mock_remove_bg.return_value = MagicMock()
    mock_preprocess.return_value = MagicMock()
    mock_generate.return_value = MagicMock()

    output_file = os.path.join(str(tmpdir), "output.obj")
    
    # 1. Test without visualization
    test_args = ['--input', 'dummy.png', '--output', output_file]
    with patch('sys.argv', ['main.py'] + test_args):
        main()

    mock_load_models.assert_called_once()
    mock_load_image.assert_called_with('dummy.png')
    mock_remove_bg.assert_called_once()
    mock_preprocess.assert_called_once()
    mock_generate.assert_called_once()
    mock_save.assert_called_with(mock_generate.return_value, output_file)
    mock_visualize.assert_not_called()

    # Reset mocks
    mock_visualize.reset_mock()

    # 2. Test with visualization
    vis_output_file = os.path.join(str(tmpdir), "vis.png")
    test_args_vis = test_args + ['--visualize', '--vis_output', vis_output_file]
    with patch('sys.argv', ['main.py'] + test_args_vis):
        main()
    
    mock_visualize.assert_called_with(output_file, vis_output_file)


def test_arg_parser():
    """Test the argument parser."""
    
    # Test required arguments
    with patch('sys.argv', ['main.py', '--input', 'in.png', '--output', 'out.obj']):
        args = parse_args()
        assert args.input == 'in.png'
        assert args.output == 'out.obj'
        assert not args.visualize
        assert args.guidance_scale == 3.0

    # Test optional arguments
    with patch('sys.argv', ['main.py', '--input', 'in.png', '--output', 'out.obj', '--visualize', '--guidance_scale', '5.0']):
        args = parse_args()
        assert args.visualize
        assert args.guidance_scale == 5.0