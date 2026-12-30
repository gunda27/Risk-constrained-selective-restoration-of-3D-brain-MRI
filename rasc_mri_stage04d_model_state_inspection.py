
from pathlib import Path
import torch

checkpoint_path = Path(
    r"G:\RASC_MRI_TMI\12_STAGE04C_CONDITIONED_BASELINE"
    r"\RUN_RESUME_EPOCH15_TO_100"
    r"\BEST_VALIDATION_MODEL_EPOCH100.pt"
)

print("=" * 75)
print("RASC-MRI STAGE 4D — MODEL STATE INSPECTION")
print("=" * 75)

if not checkpoint_path.exists():
    raise FileNotFoundError(checkpoint_path)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

state = checkpoint["model_state_dict"]

print("Checkpoint:", checkpoint_path)
print("Recorded epoch:", checkpoint.get("epoch"))
print("Number of state entries:", len(state))
print("Parameter count:", sum(
    tensor.numel()
    for tensor in state.values()
    if isinstance(tensor, torch.Tensor)
))

print("\nMODEL LAYER NAMES AND SHAPES")
print("-" * 75)

for name, tensor in state.items():
    if isinstance(tensor, torch.Tensor):
        print(f"{name:55s} {str(tuple(tensor.shape)):25s} {tensor.dtype}")
    else:
        print(f"{name:55s} NON-TENSOR: {type(tensor).__name__}")

print("\nCONDITION TYPES")
print(checkpoint.get("condition_types"))

print("\nPATCH SIZE:", checkpoint.get("patch_size"))
print("CONTEXT SIZE:", checkpoint.get("context_size"))

print("\nINSPECTION COMPLETED")
