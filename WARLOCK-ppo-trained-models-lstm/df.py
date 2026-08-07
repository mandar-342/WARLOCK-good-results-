import torch
print(f"Is CUDA active? {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Connected: {torch.cuda.get_device_name(0)}")
