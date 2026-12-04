import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward_propagation(self, input_data):
        raise NotImplementedError

    def backward_propagation(self, output_error):
        raise NotImplementedError

    def output_shape(self, input_shape=None):
        raise NotImplementedError

    def parameters(self):
        return 0


class Conv2D(Layer):
    def __init__(self, n_filters, kernel_size, stride=1, padding="valid",
                 input_shape=None):
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.input_shape = input_shape

        self.weights = None
        self.bias = None
        self.optimizer_weights = None
        self.optimizer_bias = None

        self.padded_input = None
        self.windows = None

    def _padding_amounts(self, size):
        if self.padding == "valid":
            return 0, 0

        if self.padding == "same":
            output_size = int(np.ceil(size / self.stride))
            total_padding = max(
                0,
                (output_size - 1) * self.stride + self.kernel_size - size
            )
            before = total_padding // 2
            after = total_padding - before
            return before, after

        if isinstance(self.padding, int):
            return self.padding, self.padding

        raise ValueError(
            "padding must be 'valid', 'same', or an integer"
        )

    def _output_size(self, size):
        before, after = self._padding_amounts(size)
        return (
            (size + before + after - self.kernel_size) // self.stride + 1
        )

    def initialize(self, input_shape, optimizer_class, **optimizer_kwargs):
        self.input_shape = tuple(input_shape)
        _, _, in_channels = self.input_shape
        k = self.kernel_size

        scale = np.sqrt(2 / (k * k * in_channels))
        self.weights = np.random.randn(k, k, in_channels, self.n_filters) * scale
        self.bias = np.zeros((1, self.n_filters))

        self.optimizer_weights = optimizer_class(**optimizer_kwargs)
        self.optimizer_bias = optimizer_class(**optimizer_kwargs)

    def output_shape(self, input_shape=None):
        if input_shape is not None:
            self.input_shape = tuple(input_shape)

        height, width, _ = self.input_shape
        return (
            self._output_size(height),
            self._output_size(width),
            self.n_filters,
        )

    def parameters(self):
        return self.weights.size + self.bias.size

    def _pad_input(self, input_data):
        if self.padding == "valid":
            return input_data

        height_before, height_after = self._padding_amounts(input_data.shape[1])
        width_before, width_after = self._padding_amounts(input_data.shape[2])

        return np.pad(
            input_data,
            (
                (0, 0),
                (height_before, height_after),
                (width_before, width_after),
                (0, 0),
            ),
        )

    def _extract_windows(self, padded_input):
        k = self.kernel_size
        stride = self.stride

        windows = sliding_window_view(
            padded_input,
            (k, k),
            axis=(1, 2),
        )
        windows = windows[:, ::stride, ::stride]
        return windows.transpose(0, 1, 2, 4, 5, 3)

    def forward_propagation(self, input_data):
        self.input = input_data
        self.padded_input = self._pad_input(input_data)
        self.windows = self._extract_windows(self.padded_input)

        n, output_height, output_width = self.windows.shape[:3]

        columns = self.windows.reshape(
            n * output_height * output_width,
            -1,
        )

        output = (
            columns @ self.weights.reshape(-1, self.n_filters)
            + self.bias
        )

        self.output = output.reshape(
            n,
            output_height,
            output_width,
            self.n_filters,
        )
        return self.output

    def backward_propagation(self, output_error):
        n, output_height, output_width, n_filters = output_error.shape
        k = self.kernel_size
        stride = self.stride
        _, _, in_channels = self.input_shape

        error = output_error.reshape(
            n * output_height * output_width,
            n_filters,
        )
        columns = self.windows.reshape(
            n * output_height * output_width,
            -1,
        )

        weights_error = (
            columns.T @ error
        ).reshape(k, k, in_channels, n_filters)

        bias_error = error.sum(axis=0, keepdims=True)

        windows_error = (
            error @ self.weights.reshape(-1, n_filters).T
        ).reshape(n, output_height, output_width, k, k, in_channels)

        padded_error = np.zeros_like(self.padded_input, dtype=float)

        for i in range(k):
            for j in range(k):
                padded_error[
                    :,
                    i:i + stride * output_height:stride,
                    j:j + stride * output_width:stride,
                    :,
                ] += windows_error[:, :, :, i, j, :]

        height_before, _ = self._padding_amounts(self.input_shape[0])
        width_before, _ = self._padding_amounts(self.input_shape[1])

        input_error = padded_error[
            :,
            height_before:height_before + self.input_shape[0],
            width_before:width_before + self.input_shape[1],
            :,
        ]

        self.weights = self.optimizer_weights.update(
            self.weights,
            weights_error,
        )
        self.bias = self.optimizer_bias.update(
            self.bias,
            bias_error,
        )

        return input_error


class MaxPooling2D(Layer):
    def __init__(self, pool_size, stride=None):
        self.pool_size = pool_size
        self.stride = stride if stride is not None else pool_size
        self.input_shape = None

        self.windows = None
        self.max_indices = None

    def initialize(self, input_shape, *args, **kwargs):
        self.input_shape = tuple(input_shape)

    def output_shape(self, input_shape=None):
        if input_shape is not None:
            self.input_shape = tuple(input_shape)

        height, width, channels = self.input_shape
        return (
            height // self.pool_size,
            width // self.pool_size,
            channels,
        )

    def parameters(self):
        return 0

    def forward_propagation(self, input_data):
        self.input = input_data

        n, height, width, channels = input_data.shape
        p = self.pool_size
        stride = self.stride

        output_height = height // p
        output_width = width // p

        windows = sliding_window_view(
            input_data,
            (p, p),
            axis=(1, 2),
        )
        windows = windows[:, ::stride, ::stride]
        windows = windows.transpose(0, 1, 2, 4, 5, 3)

        self.windows = windows
        self.output = windows.max(axis=(3, 4))
        self.max_indices = windows.reshape(
            n,
            output_height,
            output_width,
            p * p,
            channels,
        ).argmax(axis=3)

        return self.output

    def backward_propagation(self, output_error):
        n, output_height, output_width, channels = output_error.shape
        p = self.pool_size
        stride = self.stride

        input_error = np.zeros_like(self.input, dtype=float)

        rows, cols = np.divmod(self.max_indices, p)

        for i in range(output_height):
            for j in range(output_width):
                height_indices = i * stride + rows[:, i, j, :]
                width_indices = j * stride + cols[:, i, j, :]

                for batch in range(n):
                    for channel in range(channels):
                        input_error[
                            batch,
                            height_indices[batch, channel],
                            width_indices[batch, channel],
                            channel,
                        ] += output_error[batch, i, j, channel]

        return input_error


class Flatten(Layer):
    def __init__(self):
        self.input_shape = None

    def initialize(self, input_shape, *args, **kwargs):
        self.input_shape = tuple(input_shape)

    def output_shape(self, input_shape=None):
        if input_shape is not None:
            self.input_shape = tuple(input_shape)

        return (int(np.prod(self.input_shape)),)

    def parameters(self):
        return 0

    def forward_propagation(self, input_data):
        self.input = input_data
        self.input_shape = input_data.shape[1:]
        self.output = input_data.reshape(input_data.shape[0], -1)
        return self.output

    def backward_propagation(self, output_error):
        return output_error.reshape((-1,) + self.input_shape)