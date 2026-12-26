"""Print model sizes and check output shapes without datasets or checkpoints."""
import torch

from models import ConvNet0, ConvNet1, ConvNet2, ConvNet3, ConvNet4, ConvNet5


@torch.inference_mode()
def check_models():
    image = torch.zeros(1, 3, 140, 140)
    for architecture in (ConvNet0, ConvNet1, ConvNet2, ConvNet3, ConvNet4, ConvNet5):
        model = architecture().eval()
        output = model(image)
        assert output.shape == (1, 6)
        torch.testing.assert_close(output.exp().sum(dim=1), torch.ones(1))
        count = sum(p.numel() for p in model.parameters())
        print(f"{architecture.__name__}  {count:>11,} parameters  {tuple(output.shape)}")


if __name__ == "__main__":
    check_models()
