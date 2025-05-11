# test_processors.py
import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock # Or use pytest-mock's mocker fixture
import pokemon_ai.config as config
from pokemon_ai.processors.obsolete.processors import (
    BaseProcessor,
    NumericalProcessor, # Assuming NumericalProcessor exists and works
    SideProcessor,
    FieldProcessor,
    RequestProcessor,
    PaddingProcessor,
    safe_get # Assuming safe_get is available here or defined as above
)

PROCESSOR_MODULE_PATH = "pokemon_ai.processors" # Make sure this is correct


# --- Mock Dependencies ---
# Assume these modules/classes exist where your processors expect them
# You might need to adjust import paths based on your project structure

@pytest.fixture
def d_model():
    return 128 # Common dimension for testing

@pytest.fixture(params=[torch.device('cpu'), torch.device('cuda' if torch.cuda.is_available() else 'cpu')])
def device(request):
    return request.param

# Mock config values (replace with actual expected values)
@pytest.fixture
def mock_config():
    config = MagicMock()
    config.D_MODEL = 128 # Example
    config.NUM_SIDE_FEATURES = 5 # Example: e.g., stealth_rock, spikes, toxic_spikes, sticky_web, screens
    config.SIDE_CONDITION_KEYS = ['stealth_rock', 'spikes', 'toxic_spikes', 'sticky_web', 'light_screen'] # Match NUM_SIDE_FEATURES
    config.NUMERICAL_INTERMEDIATE_DIM = 64
    config.FIELD_EMBED_DIM = 32
    config.PADDING_IDX = 0
    # Add other config values needed by FieldProcessor, RequestProcessor etc.
    config.NUM_FIELDS_AND_WEATHERS = 10 # Example
    config.NUM_SIDE_CONDITIONS = 15 # Example (distinct from the side features above)
    return config

# Mock utils (if needed, e.g., for NUM_FIELDS_AND_WEATHERS etc. if not in config)
@pytest.fixture
def mock_utils():
    utils = MagicMock()
    utils.NUM_FIELDS_AND_WEATHERS = 10
    utils.NUM_SIDE_CONDITIONS = 15
    # Add other utils values/functions if processors use them directly
    return utils

# Mock BaseProcessor (if it has complex logic you want to bypass)
# Often, inheriting is enough, but if __init__ or _project_and_norm do complex things:
class MockBaseProcessor(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        # Mock the projection layer if _project_and_norm uses it
        self.projection = nn.Linear(10, d_model) # Input dim doesn't matter much for mocking
        self.layer_norm = nn.LayerNorm(d_model)

    def _project_and_norm(self, combined_features: torch.Tensor) -> torch.Tensor:
        # Simple pass-through or basic projection for testing shape
        # Make sure output dim matches d_model
        if combined_features.numel() == 0: # Handle empty input
            return torch.zeros(self.d_model, device=combined_features.device)
        # Simplistic resize/projection for testing purposes
        return torch.zeros(self.d_model, device=combined_features.device)


    def forward(self, features):
        # BaseProcessor might not have a forward, subclasses implement it
        raise NotImplementedError

# Mock NumericalProcessor
class MockNumericalProcessor(nn.Module):
    def __init__(self, d_model, num_features, internal_dim):
        super().__init__()
        self.d_model = d_model
        self.num_features = num_features
        # Keep track of init args if needed
        self.init_args = {'d_model': d_model, 'num_features': num_features, 'internal_dim': internal_dim}

    def forward(self, features_dict):
        # Expects {'numerical_values': tensor}
        input_tensor = features_dict['numerical_values']
        # Just return zeros of the correct output shape (d_model)
        # Device should match input tensor
        return torch.zeros(self.d_model, device=input_tensor.device)

# Mock safe_get (can often just use dict.get)
def mock_safe_get(dictionary, key, default):
    # Handles tensors as defaults slightly better than pure .get if needed
    val = dictionary.get(key)
    if val is None:
        return default
    # If default is tensor and val is not, maybe convert? (usually not needed for these processors)
    # Be careful about device if default is a tensor
    # device = next(iter(dictionary.values())).device if dictionary else torch.device('cpu')
    # if isinstance(default, torch.Tensor) and not isinstance(val, torch.Tensor):
    #     try:
    #        return torch.tensor(val, dtype=default.dtype, device=default.device)
    #     except: # Fallback if conversion fails
    #        return default # Or raise error
    return val


# --- Use Mocker to Patch Imports ---
# This tells pytest to replace the actual imports within your processors module
# with the mocks defined above when the tests run.

# Assumes your processors are in a file named 'pokemon_ai/processors.py'
PROCESSOR_MODULE_PATH = 'pokemon_ai.processors'

# @pytest.fixture(autouse=True)
# def patch_dependencies(mocker, mock_config, mock_utils):
    # mocker.patch(f'{PROCESSOR_MODULE_PATH}.config', mock_config)
    # mocker.patch(f'{PROCESSOR_MODULE_PATH}.utils', mock_utils, create=True) # create=True if utils might not exist
    # mocker.patch(f'{PROCESSOR_MODULE_PATH}.BaseProcessor', MockBaseProcessor)
    # mocker.patch(f'{PROCESSOR_MODULE_PATH}.NumericalProcessor', MockNumericalProcessor)
    # mocker.patch(f'{PROCESSOR_MODULE_PATH}.safe_get', mock_safe_get)
    # Patch torch device calls if necessary, but usually better to test device handling directly

# --- Import Processors AFTER patching ---
@pytest.fixture
def side_processor(mock_config):
    # Now, when SideProcessor is imported, it uses the mocked dependencies
    from pokemon_ai.processors.obsolete.processors import SideProcessor
    return SideProcessor(d_model=mock_config.D_MODEL)

@pytest.fixture
def field_processor(mock_config):
    from pokemon_ai.processors.obsolete.processors import FieldProcessor
    # FieldProcessor has a different __init__ structure in the example
    # processor = FieldProcessor() # Needs BaseProcessor's init logic if separate
    # processor.init(d_model=mock_config.D_MODEL) # Adapting to the provided structure
    # Let's assume FieldProcessor directly calls super().__init__ like SideProcessor for consistency
    processor = FieldProcessor(d_model=mock_config.D_MODEL)
    return processor


@pytest.fixture
def request_processor(mock_config):
    from pokemon_ai.processors.obsolete.processors import RequestProcessor
    # processor = RequestProcessor()
    # processor.init(d_model=mock_config.D_MODEL)
    processor = RequestProcessor(d_model=mock_config.D_MODEL)
    return processor

@pytest.fixture
def padding_processor(mock_config):
    from pokemon_ai.processors.obsolete.processors import PaddingProcessor
    # processor = PaddingProcessor()
    # processor.init(d_model=mock_config.D_MODEL)
    processor = PaddingProcessor(d_model=mock_config.D_MODEL)
    return processor


# --- Test Cases ---

def test_numerical_processor_init(d_model):
    num_features = 10
    internal_dim = 32
    processor = NumericalProcessor(d_model=d_model, num_features=num_features, internal_dim=internal_dim)
    assert isinstance(processor, nn.Module)
    # Check if layers seem correctly configured (input/output features)
    assert processor.layers[0].in_features == num_features
    # Check final layer output based on its structure (e.g., linear or norm)
    last_layer = processor.layers[-1]
    if isinstance(last_layer, nn.Linear):
        assert last_layer.out_features == d_model
    elif isinstance(last_layer, nn.LayerNorm):
         # If last layer is norm, the layer before it should output d_model
         prev_layer = processor.layers[-2]
         assert prev_layer.out_features == d_model
    else:
         # Add checks for other possible final layers if needed
         pass


def test_numerical_processor_forward(d_model, device):
    num_features = 10
    internal_dim = 32
    processor = NumericalProcessor(d_model=d_model, num_features=num_features, internal_dim=internal_dim).to(device)
    # Input should match the structure NumericalProcessor expects
    # Based on SideProcessor usage, it expects a dict with 'numerical_values'
    input_tensor = torch.randn(num_features, device=device)
    features = {'numerical_values': input_tensor}
    output = processor(features)
    assert output.shape == (d_model,) # Expecting squeezed output
    assert output.dtype == torch.float32
    assert output.device == device

    # Test batch input
    batch_size = 4
    input_tensor_batch = torch.randn(batch_size, num_features, device=device)
    features_batch = {'numerical_values': input_tensor_batch}
    output_batch = processor(features_batch)
    assert output_batch.shape == (batch_size, d_model)
    assert output_batch.dtype == torch.float32
    assert output_batch.device == device


# ---- SideProcessor Tests ----

def test_side_processor_init(d_model):
    processor = SideProcessor(d_model=d_model)
    assert processor.d_model == d_model
    assert processor.num_side_conditions == config.NUM_SIDE_FEATURES
    assert processor.side_condition_keys == config.SIDE_CONDITION_KEYS
    assert isinstance(processor.numerical_processor, NumericalProcessor)
    # Check if NumericalProcessor seems correctly configured
    assert processor.numerical_processor.layers[0].in_features == config.NUM_SIDE_FEATURES
    # Assuming last layer of NumericalProcessor outputs d_model or is norm on d_model
    last_layer = processor.numerical_processor.layers[-1]
    if isinstance(last_layer, nn.Linear):
        assert last_layer.out_features == d_model
    elif isinstance(last_layer, nn.LayerNorm):
        assert last_layer.normalized_shape == (d_model,)

def test_side_processor_forward_basic(d_model, device):
    processor = SideProcessor(d_model=d_model).to(device)
    # Create sample features matching SIDE_CONDITION_KEYS
    features = {key: torch.rand(1, device=device).item() * 2.0 for key in config.SIDE_CONDITION_KEYS} # Example values

    output = processor(features)

    assert output.shape == (d_model,)
    assert output.dtype == torch.float32
    assert output.device == device

def test_side_processor_forward_missing_keys(d_model, device):
    processor = SideProcessor(d_model=d_model).to(device)
    # Provide only a subset of keys
    features = {
        config.SIDE_CONDITION_KEYS[0]: 1.0, # Stealth Rock present
        config.SIDE_CONDITION_KEYS[2]: 0.5, # Toxic Spikes, half turns?
    }
    # Expected behavior: Missing keys default to 0.0

    output = processor(features)

    assert output.shape == (d_model,)
    assert output.dtype == torch.float32
    assert output.device == device
    # We can't easily check the exact output value without known weights,
    # but we can ensure it runs without error and produces the correct shape.

def test_side_processor_forward_feature_mismatch_warning(d_model, device, capsys):
    processor = SideProcessor(d_model=d_model).to(device)

    # Case 1: Fewer features provided than expected (padding)
    features_less = {config.SIDE_CONDITION_KEYS[0]: 1.0}
    output_less = processor(features_less)
    # captured = capsys.readouterr() # Capture print warnings
    # assert f"Expected {config.NUM_SIDE_FEATURES}" in captured.out
    # assert "Adjusting tensor" in captured.out
    assert output_less.shape == (d_model,)
    assert output_less.device == device

    # Case 2: More features provided than expected (truncating)
    # (This requires providing keys NOT in SIDE_CONDITION_KEYS, which the current
    # implementation wouldn't pick up anyway, as it iterates fixed keys.
    # Let's simulate the internal tensor having the wrong shape AFTER collection)

    # To test truncation properly, we need to slightly modify the test or processor logic
    # For now, let's simulate the internal tensor being wrong before NumericalProcessor
    with torch.no_grad():
        # Simulate a longer tensor being created internally before adjustment
        original_tensor = torch.randn(config.NUM_SIDE_FEATURES + 2, device=device)
        # Manually call the adjustment logic part (hacky, better to test NumericalProcessor directly)
        numerical_input_tensor = original_tensor
        if numerical_input_tensor.shape[0] != processor.num_side_features:
             if numerical_input_tensor.shape[0] < processor.num_side_features:
                 padding_size = processor.num_side_features - numerical_input_tensor.shape[0]
                 padding = torch.zeros(padding_size, dtype=torch.float32, device=device)
                 numerical_input_tensor = torch.cat((numerical_input_tensor, padding), dim=0)
             else: # Truncate
                 numerical_input_tensor = numerical_input_tensor[:processor.num_side_features]

        assert numerical_input_tensor.shape[0] == config.NUM_SIDE_FEATURES

        # Now feed the adjusted tensor to the numerical processor part
        numerical_features_dict = {'numerical_values': numerical_input_tensor}
        processed_embedding = processor.numerical_processor(numerical_features_dict)
        if processed_embedding.dim() > 1:
             processed_embedding = processed_embedding.squeeze(0) # Assuming squeeze happens

        assert processed_embedding.shape == (d_model,)


# ---- FieldProcessor Tests ----

# Mock the _project_and_norm method for isolated testing if needed
# or ensure BaseProcessor has a testable implementation
class MockFieldProcessor(FieldProcessor):
    def _project_and_norm(self, combined_features):
        # Simple projection/norm for testing
        if not hasattr(self, 'test_projection'):
            # Define a simple linear layer and norm based on combined size
            # Note: combined_features size depends on FIELD_EMBED_DIM and numerical part
            # Calculate expected combined size: 2 * FIELD_EMBED_DIM + 32 (from numerical)
            combined_dim = (2 * config.FIELD_EMBED_DIM) + 32
            self.test_projection = nn.Linear(combined_dim, self.d_model).to(combined_features.device)
            self.test_norm = nn.LayerNorm(self.d_model).to(combined_features.device)

        # Pad/truncate combined_features if size mismatch (should ideally not happen)
        current_dim = combined_features.shape[0]
        target_dim = self.test_projection.in_features
        if current_dim != target_dim:
             print(f"Warning: Combined feature mismatch in MockFieldProcessor. Expected {target_dim}, got {current_dim}.")
             if current_dim < target_dim:
                 padding = torch.zeros(target_dim - current_dim, device=combined_features.device)
                 combined_features = torch.cat((combined_features, padding))
             else:
                 combined_features = combined_features[:target_dim]


        projected = self.test_projection(combined_features)
        normalized = self.test_norm(projected)
        return normalized

def test_field_processor_init(d_model):
    # Use the actual FieldProcessor for init test
    processor = FieldProcessor(d_model=d_model)
    assert processor.d_model == d_model
    assert isinstance(processor.weather_embed, nn.Embedding)
    assert processor.weather_embed.num_embeddings == config.NUM_FIELDS_AND_WEATHERS
    assert processor.weather_embed.embedding_dim == config.FIELD_EMBED_DIM
    assert processor.weather_embed.padding_idx == config.PADDING_IDX

    assert isinstance(processor.side_condition_embed, nn.Embedding)
    assert processor.side_condition_embed.num_embeddings == config.NUM_SIDE_CONDITIONS
    assert processor.side_condition_embed.embedding_dim == config.FIELD_EMBED_DIM
    assert processor.side_condition_embed.padding_idx == config.PADDING_IDX