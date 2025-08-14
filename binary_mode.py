from torch import nn


# Binary Task Model
class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dims):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, output_dims),
            nn.LayerNorm(output_dims),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.classifier(x)


class BinaryModel(nn.Module):
    def __init__(self, input_dim, hidden_dims=256, output_dims=512, num_classes=2):
        super().__init__()
        self.classifier = Classifier(input_dim, hidden_dims, output_dims)
        self.cls_head = nn.Linear(output_dims, num_classes)
        self.num_classes = num_classes

    def forward(self, x):
        x = self.classifier(x)
        x = self.cls_head(x)

        return x
