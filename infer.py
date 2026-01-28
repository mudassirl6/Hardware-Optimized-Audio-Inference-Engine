import torch
import torch.nn as nn
from dataclasses import dataclass
import torchaudio
from torch.nn import functional as F
# MatchboxBlock class (remains unchanged)


#Model Initialization.........
class MatchboxBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=11, stride=1, padding=5):
        super().__init__()

        # Pointwise 1
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()

        # Depthwise
        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding,
            groups=out_channels, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()

        # Pointwise 2
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)

        # Residual Connection
        self.residual = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
            nn.BatchNorm1d(out_channels)
        )

        self.final_relu = nn.ReLU()

    def forward(self, x):
        res = self.residual(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = self.conv3(x)
        x = self.bn3(x)

        x = x + res
        x = self.final_relu(x)
        return x

# --- MODIFIED MODEL ---
class MiniMatchboxNet(nn.Module):
    def __init__(self, in_mels=64, num_classes=10):
        super().__init__()

        hidden_channels = 64 # Use a power of 2

        # 1. Prologue
        self.prologue = nn.Sequential(
            nn.Conv1d(in_mels, hidden_channels, kernel_size=11, stride=1, padding=5, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU()
        )

        # 2. Body (Reduced from 3 blocks to 2)
        self.body = nn.Sequential(
            MatchboxBlock(hidden_channels, hidden_channels, kernel_size=11, padding=5),
            MatchboxBlock(hidden_channels, hidden_channels, kernel_size=11, padding=5)
        )

        # 3. Epilogue
        self.epilogue = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, num_classes, kernel_size=1, stride=1, padding=0, bias=True)
        )

        # 4. Pooling
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # Input x shape: [B, T, F] (e.g., [16, 100, 64])
        x = x.permute(0, 2, 1) # -> [B, F, T] (e.g., [16, 64, 100])

        x = self.prologue(x)  # -> [B, 128, T]
        x = self.body(x)       # -> [B, 128, T]
        x = self.epilogue(x)   # -> [B, 10, T]

        x = self.pool(x)       # -> [B, 10, 1]
        x = x.squeeze(2)       # -> [B, 10]

        return x

# ------------------------------------------------------------------
# 2. CONFIGURATION
# ------------------------------------------------------------------

@dataclass
class TaskConfig:
    num_classes: int = 10
    sample_rate: int = 16000
    device: torch.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Parameters from your Dataset
    n_mels: int = 64
    n_fft: int = 400
    hop_length: int = 160

# ------------------------------------------------------------------
# 3. PREPROCESSING FUNCTION (Copied from your Dataset)
# ------------------------------------------------------------------

def preprocess_for_inference(
    filepath: str,
    config: TaskConfig,
    mel_transform: nn.Module,
    db_transform: nn.Module
):
    """
    Loads and preprocesses a single audio file for inference.
    Matches the logic in your SpeechCommandDataset.
    """
    waveform, sr = torchaudio.load(filepath)
    waveform = waveform.to(config.device)

    # 1. Resample if needed
    if sr != config.sample_rate:
        resampler = torchaudio.transforms.Resample(sr, config.sample_rate).to(config.device)
        waveform = resampler(waveform)

    # 2. Remove channel dimension (to mono)
    if waveform.ndim > 1:
        waveform = waveform.squeeze(0)

    # 3. Feature extraction: Mel-Spectrogram
    mel_spec = mel_transform(waveform)
    
    # 4. Convert to DB
    mel_spec_db = db_transform(mel_spec)

    # 5. Normalize (Per-spectrogram mean/std)
    mel_spec_db = (mel_spec_db - mel_spec_db.mean()) / (mel_spec_db.std() + 1e-9)

    # 6. Transpose to [Time, Features]
    mel_spec_db = mel_spec_db.transpose(0, 1)
    
    return mel_spec_db

# ------------------------------------------------------------------
# 4. PREDICTION FUNCTION
# ------------------------------------------------------------------

def predict(
    model: nn.Module,
    filepath: str,
    config: TaskConfig,
    transforms: tuple,
    class_names: list
):
    """
    Runs a full prediction on a single audio file.
    """
    # Set model to evaluation mode (disables dropout, batchnorm updates)
    model.eval()
    
    mel_transform, db_transform = transforms
    
    # Process the audio file
    features = preprocess_for_inference(filepath, config, mel_transform, db_transform)
    
    # Add a batch dimension: [T, F] -> [1, T, F]
    # This is the shape your model's forward() pass expects
    features = features.unsqueeze(0) 

    # Run inference
    with torch.no_grad():
        logits = model(features)   
        # Convert logits to probabilities
        probabilities = F.softmax(logits, dim=1)
        # Get the top prediction
        confidence, pred_idx = torch.max(probabilities, dim=1)
        
        pred_label = class_names[pred_idx.item()]
        
    return pred_label, confidence.item()

# ------------------------------------------------------------------
# 5. EXAMPLE USAGE
# ------------------------------------------------------------------

if __name__ == "__main__":
    
    # --- Configuration ---
    MODEL_WEIGHTS_PATH = "epoch_48_0.1318_small.pth" # The .pth file with your weights
    TEST_AUDIO_FILE = "0132a06d_nohash_0.wav" # <-- !!! CHANGE THIS !!!
    CLASS_NAMES = [0,1,2,3,4,5,6,7,8,9] # Your labels
    
    # --- Setup ---
    config = TaskConfig()
    
    # 1. Initialize Model
    model = MiniMatchboxNet(
        in_mels=config.n_mels, 
        num_classes=config.num_classes
    ).to(config.device)
    
    # 2. Load Weights
    # Try to load the file. It may contain either:
    #  - a full nn.Module (dangerous if from untrusted source), or
    #  - a state_dict (OrderedDict / dict) with weights only.
    try:
        try:
            loaded = torch.load(MODEL_WEIGHTS_PATH, map_location=config.device)
        except TypeError:
            # Some torch versions support weights_only=True to avoid unpickling arbitrary objects.
            # If older torch raises TypeError for unknown kwarg, retry without it.
            loaded = torch.load(MODEL_WEIGHTS_PATH, map_location=config.device)

        # If the checkpoint is a plain state_dict (dict / OrderedDict), load into our model instance.
        if isinstance(loaded, dict):
            # Common checkpoint formats sometimes wrap the state_dict under a key like 'model' or 'state_dict'
            state_dict = None
            if "model" in loaded and isinstance(loaded["model"], dict):
                state_dict = loaded["model"]
            elif "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
                state_dict = loaded["state_dict"]
            else:
                state_dict = loaded

            try:
                model.load_state_dict(state_dict)
                print(f"Loaded state_dict into model from {MODEL_WEIGHTS_PATH}")
            except Exception:
                # Try non-strict load as a fallback
                model.load_state_dict(state_dict, strict=False)
                print(f"Loaded state_dict (non-strict) into model from {MODEL_WEIGHTS_PATH}")

            model.to(config.device)
            model.eval()

        # If the checkpoint is already a Module instance (not recommended for untrusted files), use it.
        elif isinstance(loaded, nn.Module):
            model = loaded.to(config.device)
            model.eval()
            print(f"Successfully loaded full model object from {MODEL_WEIGHTS_PATH}")

        else:
            raise RuntimeError(f"Unrecognized object returned by torch.load: {type(loaded)}")

    except FileNotFoundError:
        print(f"ERROR: Model file not found at {MODEL_WEIGHTS_PATH}")
        exit()
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Hint: the checkpoint may be a state_dict — this script now detects that and loads it into the model.\n" \
              "If you still see issues, try saving the model with `torch.save(model.state_dict(), path)` or pass a full model object only from a trusted source.")
        exit()

    # 3. Initialize Transforms
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels
    ).to(config.device)
    
    db_transform = torchaudio.transforms.AmplitudeToDB().to(config.device)
    transforms = (mel_transform, db_transform)

    # 4. Run Prediction

    print(f"Running prediction on: {TEST_AUDIO_FILE}...")
    label, confidence = predict(model, TEST_AUDIO_FILE, config, transforms, CLASS_NAMES)
    
    print("\n--- Prediction Result ---")
    print(f"  Label:      {label}")
    print(f"  Confidence: {confidence:.4f}")
