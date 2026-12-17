import torch
import torch.nn as nn


class AbstractModel:

    def __init__(self, func, *args, **kwargs):
        self.func, self.args, self.kwargs = func, args, kwargs

    def __call__(self, *more_args, **more_kwargs):
        all_kwargs = {**self.kwargs, **more_kwargs}
        return self.func(*self.args, *more_args, **all_kwargs)


class SimpleCNN(nn.Module):
    def __init__(self, output_channels=2, input_length=500):
        super(SimpleCNN, self).__init__()

        # Define the first convolutional layer with batch normalization
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

        # Define the second convolutional layer with batch normalization
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

        # Define the third convolutional layer with batch normalization
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
        # Define the fourth convolutional layer
        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )

        # Calculate the output size after convolutions
        conv_output_size = self._calculate_conv_output_size(input_length)
        
        # Define the first fully-connected layer
        self.fc1 = nn.Sequential(
            nn.Linear(conv_output_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4)
        )
        
        # Define the second fully-connected layer
        self.fc2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        # Define the output layer with softmax
        self.fc3 = nn.Sequential(
            nn.Linear(128, output_channels),
            nn.Softmax(dim=1)
        )

    def _calculate_conv_output_size(self, input_length):
        """Calculate the flattened output size after all convolutional layers."""
        # Simulate forward pass through conv layers
        x = torch.randn(1, 1, input_length)
        x = self.conv1[0](x)  # Just the conv layer
        x = self.conv2[0](x)
        x = self.conv3[0](x)
        x = self.conv4[0](x)
        return x.shape[1] * x.shape[2]  # channels * length

    def forward(self, x):
        # Pass the input through the convolutional layers
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        # Flatten the output of the convolutional layers for input to the fully-connected layers
        batch_size = x.shape[0]
        x = x.view(batch_size, -1)

        # Pass the output through the fully-connected layers
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)

        return x


class SimpleCNNMulti(nn.Module):
    """
    CNN model designed for multivariate time series classification.
    Supports configurable input channels for handling multiple time series variables.
    """
    def __init__(self, input_channels=1, output_channels=2, sequence_length=500):
        super(SimpleCNNMulti, self).__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        
        # Define the first convolutional layer
        self.conv1 = nn.Sequential(
            # input_channels input channels, 16 output channels, kernel size 5, stride 2
            nn.Conv1d(input_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

        # Define the second convolutional layer
        self.conv2 = nn.Sequential(
            # 16 input channels, 32 output channels, kernel size 5, stride 2
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

        # Define the third convolutional layer
        self.conv3 = nn.Sequential(
            # 32 input channels, 64 output channels, kernel size 5, stride 2
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # Define the fourth convolutional layer
        self.conv4 = nn.Sequential(
            # 64 input channels, 128 output channels, kernel size 3, stride 2
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )

        # Calculate the size of flattened features after convolutions
        # This is a rough calculation - actual size may vary based on input length
        self.feature_size = self._calculate_conv_output_size(sequence_length)
        
        # Global Average Pooling to make the model more robust to sequence length variations
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # Define fully-connected layers
        self.fc1 = nn.Sequential(
            nn.Linear(128, 256),  # Use 128 due to global avg pooling
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
        self.fc2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        # Output layer
        self.fc3 = nn.Linear(128, output_channels)

    def _calculate_conv_output_size(self, input_length):
        """Calculate the output size after all convolutional layers."""
        # Simulate the forward pass through conv layers to get output size
        x = torch.randn(1, self.input_channels, input_length)
        x = self.conv1[0](x)  # Just the conv layer, not the full sequential
        x = self.conv2[0](x)
        x = self.conv3[0](x)
        x = self.conv4[0](x)
        return x.shape[1] * x.shape[2]  # channels * length

    def forward(self, x):
        # Pass the input through the convolutional layers
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        # Apply global average pooling
        x = self.global_avg_pool(x)  # (batch, 128, 1)
        
        # Flatten for fully connected layers
        batch_size = x.shape[0]
        x = x.view(batch_size, -1)  # (batch, 128)

        # Pass through fully-connected layers
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)

        return x


def create_cnn_model(input_channels=1, sequence_length=500, num_classes=2):
    """
    Create a CNN model suitable for time series classification.
    
    Parameters:
    - input_channels: Number of input channels (1 for univariate, >1 for multivariate)
    - sequence_length: Length of input time series
    - num_classes: Number of output classes
    
    Returns:
    - PyTorch model
    """
    if input_channels == 1:
        # Use SimpleCNN for univariate data
        model = SimpleCNN(output_channels=num_classes)
    else:
        # Use SimpleCNNMulti for multivariate data
        model = SimpleCNNMulti(
            input_channels=input_channels,
            output_channels=num_classes,
            sequence_length=sequence_length
        )
    
    return model


class _ResNetBlock(nn.Module):
    def __init__(self, in_channels, n_filters, kernel_sizes):
        super().__init__()
        layers = []
        channels = in_channels
        for i, k in enumerate(kernel_sizes):
            layers.append(nn.Conv1d(channels, n_filters, kernel_size=k, padding="same"))
            layers.append(nn.BatchNorm1d(n_filters))
            if i < len(kernel_sizes) - 1:
                layers.append(nn.ReLU(inplace=True))
            channels = n_filters
        self.convs = nn.Sequential(*layers)
        # aeon always projects the shortcut with a 1x1 conv + BN, even when
        # the channel count already matches
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, n_filters, kernel_size=1, padding="same"),
            nn.BatchNorm1d(n_filters),
        )

    def forward(self, x):
        return torch.relu(self.convs(x) + self.shortcut(x))


class ResNet(nn.Module):
    """
    PyTorch port of aeon's ResNetNetwork / ResNetClassifier (Wang, Yan & Oates
    2017, "Time series classification from scratch with deep neural networks:
    A strong baseline"). Three residual blocks of three convolutions each,
    followed by global average pooling and a linear layer. Works for any number
    of input channels. Returns logits.
    """
    def __init__(self, input_channels=1, output_channels=2,
                 n_filters=(64, 128, 128), kernel_sizes=(8, 5, 3)):
        super(ResNet, self).__init__()
        blocks = []
        channels = input_channels
        for f in n_filters:
            blocks.append(_ResNetBlock(channels, f, kernel_sizes))
            channels = f
        self.blocks = nn.Sequential(*blocks)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, output_channels)

    def forward(self, x):
        x = self.blocks(x)
        x = self.global_avg_pool(x).flatten(1)
        return self.fc(x)


class _InceptionModule(nn.Module):
    def __init__(self, in_channels, n_filters=32, kernel_size=40, n_conv=3,
                 bottleneck_size=32, max_pool_size=3):
        super().__init__()
        # aeon skips the bottleneck when the input has a single channel
        if in_channels > 1:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_size, kernel_size=1, bias=False)
            conv_in = bottleneck_size
        else:
            self.bottleneck = nn.Identity()
            conv_in = in_channels
        kernel_sizes = [max(kernel_size // (2 ** i), 1) for i in range(n_conv)]
        self.convs = nn.ModuleList([
            nn.Conv1d(conv_in, n_filters, kernel_size=k, padding="same", bias=False)
            for k in kernel_sizes
        ])
        self.max_pool = nn.MaxPool1d(max_pool_size, stride=1, padding=max_pool_size // 2)
        self.conv_max_pool = nn.Conv1d(in_channels, n_filters, kernel_size=1, bias=False)
        self.out_channels = n_filters * (n_conv + 1)
        self.bn = nn.BatchNorm1d(self.out_channels)

    def forward(self, x):
        z = self.bottleneck(x)
        branches = [conv(z) for conv in self.convs]
        branches.append(self.conv_max_pool(self.max_pool(x)))
        return torch.relu(self.bn(torch.cat(branches, dim=1)))


class InceptionTime(nn.Module):
    """
    PyTorch port of aeon's InceptionNetwork / IndividualInceptionClassifier
    (Ismail Fawaz et al. 2020, "InceptionTime: Finding AlexNet for time series
    classification"). Six Inception modules (bottleneck, three parallel
    convolutions with kernel sizes 40/20/10, and a max-pool branch) with a
    residual connection every three modules, followed by global average
    pooling and a linear layer. This is a single network. The paper's
    InceptionTime averages five of these, which EnsembleModel can reproduce.
    Works for any number of input channels. Returns logits.
    """
    def __init__(self, input_channels=1, output_channels=2, n_filters=32,
                 kernel_size=40, depth=6, bottleneck_size=32):
        super(InceptionTime, self).__init__()
        self.modules_ = nn.ModuleList()
        self.shortcuts = nn.ModuleDict()
        channels, res_channels = input_channels, input_channels
        for d in range(depth):
            module = _InceptionModule(channels, n_filters, kernel_size, bottleneck_size=bottleneck_size)
            self.modules_.append(module)
            channels = module.out_channels
            if d % 3 == 2:
                self.shortcuts[str(d)] = nn.Sequential(
                    nn.Conv1d(res_channels, channels, kernel_size=1, bias=False),
                    nn.BatchNorm1d(channels),
                )
                res_channels = channels
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, output_channels)

    def forward(self, x):
        res = x
        for d, module in enumerate(self.modules_):
            x = module(x)
            if str(d) in self.shortcuts:
                x = torch.relu(x + self.shortcuts[str(d)](res))
                res = x
        x = self.global_avg_pool(x).flatten(1)
        return self.fc(x)


class MiniRocket(nn.Module):
    """
    PyTorch port of aeon's MiniRocketClassifier (Dempster, Schmidt & Webb 2021,
    "MINIROCKET: A very fast (almost) deterministic transform for time series
    classification"). The transform is fitted by aeon's own MiniRocket
    (dilations, biases, channel combinations) and then re-evaluated here in
    torch, so the features match aeon's. The head is aeon's default
    StandardScaler(with_mean=False) + RidgeClassifierCV, folded into one
    nn.Linear. Works for any number of input channels. Returns the ridge
    decision scores as logits.

    Unlike the other models, MiniRocket is not trained by gradient descent:
    call `fit(X, y)` once instead. Its features are proportions of positive
    values (step functions), so the true input gradient is zero almost
    everywhere. When the input requires grad, the step uses a sigmoid
    straight-through estimator (forward stays exact, backward uses
    sigmoid(diff / surrogate_temperature)), so the gradient-based CF methods
    still get a signal.
    """
    # the 84 fixed MiniRocket kernels: length 9, weight 2 at three positions, -1 elsewhere
    _indices = torch.combinations(torch.arange(9), 3)

    def __init__(self, input_channels=1, output_channels=2, series_length=500,
                 n_kernels=10_000, max_dilations_per_kernel=32, random_state=None,
                 surrogate_temperature=1.0, chunk_size=32):
        super(MiniRocket, self).__init__()
        from aeon.transformations.collection.convolution_based._minirocket import _fit_dilations

        self.input_channels = input_channels
        self.output_channels = output_channels
        self.n_kernels = max(n_kernels, 84)
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.random_state = random_state
        self.surrogate_temperature = surrogate_temperature
        self.chunk_size = chunk_size

        # dilations only depend on the series length, so the feature layout
        # (and every buffer shape) is known before fitting
        dilations, n_features_per_dilation = _fit_dilations(
            series_length, self.n_kernels, max_dilations_per_kernel
        )
        self.dilations = [int(d) for d in dilations]
        self.n_features_per_dilation = [int(n) for n in n_features_per_dilation]
        n_features = 84 * sum(self.n_features_per_dilation)

        weight = -torch.ones(84, 1, 9)
        weight[torch.arange(84).unsqueeze(1), 0, self._indices] = 2.0
        self.register_buffer("kernel_weight", weight, persistent=False)

        # aeon alternates between full-length ("padded") and cropped PPV
        # pooling per (dilation, kernel) pair
        valid = torch.ones(len(self.dilations), 84, series_length)
        for j, d in enumerate(self.dilations):
            pad = 4 * d
            for k in range(84):
                if (j + k) % 2 == 1:
                    valid[j, k, :pad] = 0
                    valid[j, k, series_length - pad:] = 0
        self.register_buffer("valid_mask", valid, persistent=False)

        self.register_buffer("biases", torch.zeros(n_features))
        self.register_buffer("channel_mask", torch.ones(len(self.dilations), 84, input_channels))
        self.fc = nn.Linear(n_features, output_channels)

    def fit(self, X, y):
        """Fit the aeon transform and the ridge head. X: (n, C, L), y: class indices (n,)."""
        from aeon.transformations.collection.convolution_based import MiniRocket as AeonMiniRocket
        from sklearn.linear_model import RidgeClassifierCV
        from sklearn.preprocessing import StandardScaler
        import numpy as np

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        transform = AeonMiniRocket(
            n_kernels=self.n_kernels, max_dilations_per_kernel=self.max_dilations_per_kernel,
            random_state=self.random_state,
        ).fit(X)
        n_channels_per_comb, channel_indices, dilations, _, biases = transform.parameters
        assert [int(d) for d in dilations] == self.dilations

        mask = torch.zeros_like(self.channel_mask, device="cpu")
        start = 0
        for comb, n in enumerate(n_channels_per_comb):
            mask[comb // 84, comb % 84, channel_indices[start:start + n]] = 1.0
            start += n
        self.channel_mask.copy_(mask)
        self.biases.copy_(torch.from_numpy(np.asarray(biases, dtype=np.float32)))

        features = transform.transform(X)
        scaler = StandardScaler(with_mean=False).fit(features)
        ridge = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(scaler.transform(features), y)
        coef = ridge.coef_ / scaler.scale_
        intercept = ridge.intercept_
        if coef.shape[0] == 1:
            # binary ridge has a single decision function; class 0's is its negation
            coef = np.vstack([-coef, coef])
            intercept = np.concatenate([-intercept, intercept])
        self.fc.weight.data.copy_(torch.from_numpy(coef.astype(np.float32)))
        self.fc.bias.data.copy_(torch.from_numpy(intercept.astype(np.float32)))
        return self

    def transform(self, x):
        """(batch, C, L) -> (batch, n_features) MiniRocket PPV features."""
        return torch.cat([self._transform(chunk) for chunk in x.split(self.chunk_size)], dim=0)

    def _transform(self, x):
        batch, n_channels, length = x.shape
        straight_through = torch.is_grad_enabled() and x.requires_grad
        features, f_start = [], 0
        for j, (d, n_f) in enumerate(zip(self.dilations, self.n_features_per_dilation)):
            conv = nn.functional.conv1d(x.reshape(batch * n_channels, 1, length), self.kernel_weight,
                                        padding=4 * d, dilation=d)
            conv = torch.einsum("bckl,kc->bkl", conv.reshape(batch, n_channels, 84, length), self.channel_mask[j])
            bias = self.biases[f_start:f_start + 84 * n_f].reshape(84, n_f)
            diff = conv.unsqueeze(2) - bias[None, :, :, None]  # (batch, 84, n_f, L)
            hit = (diff > 0).to(x.dtype)
            if straight_through:
                soft = torch.sigmoid(diff / self.surrogate_temperature)
                hit = soft + (hit - soft).detach()
            valid = self.valid_mask[j]
            ppv = (hit * valid[None, :, None, :]).sum(-1) / valid.sum(-1)[None, :, None]
            features.append(ppv.reshape(batch, -1))
            f_start += 84 * n_f
        return torch.cat(features, dim=1)

    def forward(self, x):
        return self.fc(self.transform(x))


class _DisjointBlock(nn.Module):
    def __init__(self, in_channels, width, n_filters, kernel_size):
        super().__init__()
        # temporal phase: convolve along time, separately for every variable
        self.temporal = nn.Sequential(
            nn.Conv2d(in_channels, n_filters, kernel_size=(kernel_size, 1), padding="same"),
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
        )
        # spatial phase: one convolution across all variables at each time step
        self.spatial = nn.Sequential(
            nn.Conv2d(n_filters, n_filters, kernel_size=(1, width)),
            nn.BatchNorm2d(n_filters),
            nn.ELU(),
        )

    def forward(self, x):
        return self.spatial(self.temporal(x))


class DisjointCNN(nn.Module):
    """
    PyTorch port of aeon's DisjointCNNNetwork / DisjointCNNClassifier (Foumani,
    Tan & Salehi 2021, "Disjoint-CNN for multivariate time series
    classification"). Each of the four layers splits a 2D convolution into a
    temporal convolution (along time, per variable) and a spatial convolution
    (across all variables at once), followed by max pooling over time, global
    average pooling, a 128-unit ReLU layer and a linear layer. Designed for
    multivariate input; works for any number of input channels. Returns logits.

    Deviation from aeon: aeon also permutes the filters back to the spatial axis
    after the last layer, so its global average pooling sees a single channel
    and reduces everything to one feature. Here the last layer's filters stay
    as channels (as in the original Disjoint-CNN code), so the head gets
    n_filters features.

    Layers 2-4 hold an (n_filters, L, n_filters) activation per sample, so
    memory grows fast with series length (about 200 MiB per sample to train on
    Cricket, L=1197). forward() therefore runs larger batches in chunks of
    `chunk_size` samples. That is exact in eval mode. For training, feed
    micro-batches of at most `chunk_size` samples and accumulate gradients.
    """
    def __init__(self, input_channels=1, output_channels=2, n_filters=64,
                 kernel_sizes=(8, 5, 5, 3), pool_size=5, hidden_fc_units=128, chunk_size=16):
        super(DisjointCNN, self).__init__()
        self.chunk_size = chunk_size
        blocks = []
        in_channels, width = 1, input_channels
        for k in kernel_sizes:
            blocks.append(_DisjointBlock(in_channels, width, n_filters, k))
            # after each block the filters move to the spatial axis, so the
            # next block sees one channel over n_filters "variables"
            in_channels, width = 1, n_filters
        self.blocks = nn.ModuleList(blocks)
        self.max_pool = nn.MaxPool2d(kernel_size=(pool_size, 1))
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Sequential(nn.Linear(n_filters, hidden_fc_units), nn.ReLU(inplace=True))
        self.fc2 = nn.Linear(hidden_fc_units, output_channels)
        # aeon uses Keras' he_uniform for every convolution
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return torch.cat([self._forward(chunk) for chunk in x.split(self.chunk_size)], dim=0)

    def _forward(self, x):
        x = x.transpose(1, 2).unsqueeze(1)  # (batch, C, L) -> (batch, 1, L, C)
        for i, block in enumerate(self.blocks):
            x = block(x)  # (batch, n_filters, L, 1)
            if i < len(self.blocks) - 1:
                x = x.permute(0, 3, 2, 1)  # -> (batch, 1, L, n_filters)
        x = self.global_avg_pool(self.max_pool(x)).flatten(1)
        return self.fc2(self.fc1(x))


class _SeparableConv1d(nn.Module):
    """Keras' SeparableConv1D (depth_multiplier=1, no bias): a depthwise
    convolution per channel followed by a 1x1 pointwise convolution."""
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, padding="same",
                                   dilation=dilation, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class LITEMV(nn.Module):
    """
    PyTorch port of aeon's LITENetwork with use_litemv=True / LITETimeClassifier
    (Ismail-Fawaz et al. 2023, "LITE: Light Inception with boosTing tEchniques
    for time series classification", and its multivariate version LITEMV from
    Ismail-Fawaz et al. 2024, "Look into the LITE in deep learning for time
    series classification"). One Inception-style module (three separable
    convolutions with kernel sizes 40/20/10 next to 17 fixed, non-trainable
    depthwise filters that detect increases, decreases and peaks), two dilated
    separable convolution layers, global average pooling and a linear layer.
    The depthwise filters handle each variable on its own, which is what
    adapts LITE to multivariate input. This is a single network. LITETime
    averages five of these, which EnsembleModel can reproduce. Works for any
    number of input channels. Returns logits.
    """
    def __init__(self, input_channels=1, output_channels=2, n_filters=32, kernel_size=40,
                 hybrid_kernel_sizes=(2, 4, 8, 16, 32, 64)):
        super(LITEMV, self).__init__()
        self.input_channels = input_channels
        self.inception_convs = nn.ModuleList([
            _SeparableConv1d(input_channels, n_filters, kernel_size // (2 ** i)) for i in range(3)
        ])
        hybrid_filters = self._hybrid_filters(hybrid_kernel_sizes)
        for i, f in enumerate(hybrid_filters):
            weight = torch.as_tensor(f, dtype=torch.float32).repeat(input_channels, 1, 1)
            self.register_buffer(f"hybrid_{i}", weight)
        self.n_hybrid = len(hybrid_filters)
        inception_channels = 3 * n_filters + self.n_hybrid * input_channels
        self.inception_bn = nn.BatchNorm1d(inception_channels)

        fcn = []
        channels = inception_channels
        for i in range(2):
            fcn += [
                _SeparableConv1d(channels, n_filters, (kernel_size // 2) // (2 ** i), dilation=2 ** (i + 1)),
                nn.BatchNorm1d(n_filters),
                nn.ReLU(inplace=True),
            ]
            channels = n_filters
        self.fcn = nn.Sequential(*fcn)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(n_filters, output_channels)

    @staticmethod
    def _hybrid_filters(kernel_sizes):
        """The hand-crafted filters of aeon's hybrid_layer, each as (1, 1, k)."""
        filters = []
        for k in kernel_sizes:  # increase detection: -1, 1, -1, 1, ...
            f = torch.ones(k)
            f[0::2] = -1
            filters.append(f)
        for k in kernel_sizes:  # decrease detection: 1, -1, 1, -1, ...
            f = torch.ones(k)
            f[1::2] = -1
            filters.append(f)
        for k in kernel_sizes[1:]:  # peak detection
            f = torch.zeros(k + k // 2)
            left = torch.linspace(0, 1, k // 4 + 1)[1:] ** 2
            right = left.flip(0)
            f[0:k // 4] = -left
            f[k // 4:k // 2] = -right
            f[k // 2:3 * k // 4] = 2 * left
            f[3 * k // 4:k] = 2 * right
            f[k:5 * k // 4] = -left
            f[5 * k // 4:] = -right
            filters.append(f)
        return [f.view(1, 1, -1) for f in filters]

    def forward(self, x):
        branches = [conv(x) for conv in self.inception_convs]
        hybrid = [
            nn.functional.conv1d(x, getattr(self, f"hybrid_{i}"), padding="same", groups=self.input_channels)
            for i in range(self.n_hybrid)
        ]
        branches.append(torch.relu(torch.cat(hybrid, dim=1)))
        x = torch.relu(self.inception_bn(torch.cat(branches, dim=1)))
        x = self.fcn(x)
        x = self.global_avg_pool(x).flatten(1)
        return self.fc(x)


class _TemporalBlock(nn.Module):
    def __init__(self, in_channels, n_filters, kernel_size, dilation, dropout):
        super().__init__()
        self.chomp = (kernel_size - 1) * dilation  # left-only padding keeps the convolutions causal
        weight_norm = nn.utils.parametrizations.weight_norm
        self.conv1 = weight_norm(nn.Conv1d(in_channels, n_filters, kernel_size, padding=self.chomp, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(n_filters, n_filters, kernel_size, padding=self.chomp, dilation=dilation))
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_channels, n_filters, 1) if in_channels != n_filters else nn.Identity()

    def forward(self, x):
        out = self.dropout(torch.relu(self.conv1(x)[..., :-self.chomp]))
        out = self.dropout(torch.relu(self.conv2(out)[..., :-self.chomp]))
        return torch.relu(out + self.residual(x))


class TCN(nn.Module):
    """
    PyTorch port of the Temporal Convolutional Network of Bai, Kolter & Koltun
    (2018, "An empirical evaluation of generic convolutional and recurrent
    networks for sequence modeling"), the same blocks as aeon's TCNNetwork.
    Stacked temporal blocks of two weight-normalised, dilated causal
    convolutions (dilation 2^i in block i) with dropout and a residual
    connection. The linear layer reads the last time step, as in the paper's
    sequential-MNIST classifier, whose defaults (8 blocks of 25 filters,
    kernel size 7, dropout 0.05) are used here. aeon's forecasting defaults
    (3 x 16 filters, kernel size 2) see only 15 time steps, so blocks are
    added until the receptive field covers ``input_length`` when it is given.
    Works for any number of input channels. Returns logits.
    """
    def __init__(self, input_channels=1, output_channels=2, input_length=None,
                 n_filters=25, n_blocks=8, kernel_size=7, dropout=0.05):
        super(TCN, self).__init__()
        receptive_field = lambda n: 1 + 2 * (kernel_size - 1) * (2 ** n - 1)
        while input_length is not None and receptive_field(n_blocks) < input_length:
            n_blocks += 1
        self.receptive_field = receptive_field(n_blocks)
        blocks = []
        channels = input_channels
        for i in range(n_blocks):
            blocks.append(_TemporalBlock(channels, n_filters, kernel_size, 2 ** i, dropout))
            channels = n_filters
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(channels, output_channels)

    def forward(self, x):
        return self.fc(self.blocks(x)[..., -1])
