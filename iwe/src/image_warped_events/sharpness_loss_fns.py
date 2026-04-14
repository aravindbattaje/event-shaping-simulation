"""
Sharpness loss functions for contrast maximization.

This module implements various sharpness metrics used for evaluating
the quality of image warped events (IWE). These are used in the CMAX
(Contrast Maximization) framework.

Reference: https://arxiv.org/abs/1904.07235
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharpnessLossFunctionSuite:
    """Suite of sharpness loss functions for contrast maximization.

    Provides various metrics for evaluating image sharpness, including
    gradient-based, statistical, and spatial autocorrelation measures.

    Attributes:
        fn_type: The type of sharpness function to use
        img_area_kernel: Kernel type for image area loss function
    """

    def __init__(
        self,
        sharpness_fun_type: str = "variance",
        img_area_kernel: str = "exponential",
    ) -> None:
        """Initialize the sharpness loss function suite.

        Args:
            sharpness_fun_type: Type of sharpness function. Available options:
                'variance', 'magnitude_gradient', 'magnitude_hessian', 'poisson',
                'image_area', 'mean_square', 'mean_absolute_deviation',
                'mean_absolute_value', 'number_pixels_activated', 'entropy',
                'moran_index', 'geary_contiguity_ratio'.
                Can also use '-weighted' suffix (e.g., 'variance-weighted').
            img_area_kernel: Kernel for image area function.
                Options: 'exponential', 'gaussian', 'lorentzian', 'hyperbolic'
        """
        self.fn_type = sharpness_fun_type
        self.img_area_kernel = img_area_kernel

        # Sobel kernels for gradient computation
        self.sobel_kernel_x = torch.Tensor([
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ])
        self.sobel_kernel_y = torch.reshape(
            torch.transpose(self.sobel_kernel_x, 0, 1),
            (1, 1, self.sobel_kernel_x.shape[0], self.sobel_kernel_x.shape[1]),
        ).to(torch.float32)
        self.sobel_kernel_x = torch.reshape(
            self.sobel_kernel_x,
            (1, 1, self.sobel_kernel_x.shape[0], self.sobel_kernel_x.shape[1]),
        ).to(torch.float32)

        # Image area kernel function
        if img_area_kernel == "exponential":
            self.kernel_img_area: Callable[[torch.Tensor], torch.Tensor] = (
                lambda x: torch.Tensor([1.0]) - torch.exp(-x)
            )
        elif img_area_kernel == "gaussian":
            self.kernel_img_area = lambda x: torch.erf(x)
        elif img_area_kernel == "lorentzian":
            self.kernel_img_area = lambda x: torch.Tensor([2 / torch.pi]) * torch.arctan(x)
        elif img_area_kernel == "hyperbolic":
            self.kernel_img_area = lambda x: torch.tanh(x)
        else:  # default to exponential
            self.kernel_img_area = lambda x: torch.Tensor([1.0]) - torch.exp(-x)

        self.gaussian_kernel = self._create_centered_gaussian_kernel((5.0, 5), (1, 1))

    def fn_loss(self, image: torch.Tensor) -> torch.Tensor:
        """Compute the loss for the given image.

        Args:
            image: 2D tensor representing the image of warped events

        Returns:
            Scalar loss value
        """
        fn_type_splitted = self.fn_type.split("-")
        if len(fn_type_splitted) == 1:
            return getattr(self, f"fn_{self.fn_type}")(image)
        elif fn_type_splitted[1] == "weighted":
            return self.fn_weighted(image, fun=getattr(self, f"fn_{fn_type_splitted[0]}"))
        else:
            raise ValueError(f"Invalid fn_type: {self.fn_type}")

    def fn_magnitude_gradient(self, image: torch.Tensor) -> torch.Tensor:
        """Compute gradient magnitude loss (Sobel-based).

        Args:
            image: Input image tensor

        Returns:
            Normalized sum of squared gradients
        """
        img_reshaped = torch.reshape(image, (1, 1, image.shape[-2], image.shape[-1]))

        grad_x = nn.functional.conv2d(img_reshaped, self.sobel_kernel_x)
        grad_y = nn.functional.conv2d(img_reshaped, self.sobel_kernel_y)

        return torch.sum(grad_x**2 + grad_y**2) / (torch.sum(image) + 1)

    def fn_magnitude_hessian(self, image: torch.Tensor) -> torch.Tensor:
        """Compute Hessian magnitude loss (second derivatives).

        Args:
            image: Input image tensor

        Returns:
            Sum of squared second derivatives
        """
        img_reshaped = torch.reshape(image, (1, 1, image.shape[-2], image.shape[-1]))

        grad_x = nn.functional.conv2d(img_reshaped, self.sobel_kernel_x)
        grad_y = nn.functional.conv2d(img_reshaped, self.sobel_kernel_y)
        grad_xx = nn.functional.conv2d(grad_x, self.sobel_kernel_x)
        grad_yy = nn.functional.conv2d(grad_y, self.sobel_kernel_y)

        return torch.sum(grad_xx**2 + grad_yy**2)

    @staticmethod
    def fn_poisson(img: torch.Tensor) -> torch.Tensor:
        """Compute Poisson-based loss.

        Args:
            img: Input image tensor

        Returns:
            Negative normalized Poisson log-likelihood
        """
        r = torch.tensor(0.1)
        beta = torch.tensor(1.59)

        map_val = (
            (img + r).lgamma()
            + r * (beta).log()
            - (img + 1.0).lgamma()
            - (r).lgamma()
            - (img + r) * (beta + 1).log()
        )
        loss = map_val.sum() / img.sum()
        return -loss

    @staticmethod
    def fn_variance(img: torch.Tensor) -> torch.Tensor:
        """Compute negative variance loss.

        Higher variance means sharper image, so we negate it.

        Args:
            img: Input image tensor

        Returns:
            Negative variance of image values
        """
        return -torch.var(img)

    def fn_image_area(self, img: torch.Tensor) -> torch.Tensor:
        """Compute image area loss using exponential kernel.

        Args:
            img: Input image tensor

        Returns:
            Normalized area-based loss
        """
        return torch.sum(1 - torch.exp(-img / 5.0)) / (img.shape[0] * img.shape[1])

    @staticmethod
    def fn_mean_square(image: torch.Tensor) -> torch.Tensor:
        """Compute mean squared value.

        Args:
            image: Input image tensor

        Returns:
            Mean of squared pixel values
        """
        nels = image.shape[0] * image.shape[1]
        return torch.norm(image, p=2) ** 2 / nels

    @staticmethod
    def fn_mean_absolute_deviation(image: torch.Tensor) -> torch.Tensor:
        """Compute mean absolute deviation from mean.

        Args:
            image: Input image tensor

        Returns:
            Mean absolute deviation
        """
        return torch.mean(torch.abs(image - torch.mean(image)))

    @staticmethod
    def fn_mean_absolute_value(image: torch.Tensor) -> torch.Tensor:
        """Compute mean absolute value.

        Args:
            image: Input image tensor

        Returns:
            Mean of absolute pixel values
        """
        return torch.mean(torch.abs(image))

    @staticmethod
    def fn_number_pixels_activated(image: torch.Tensor) -> torch.Tensor:
        """Count number of pixels with non-zero values.

        Args:
            image: Input image tensor

        Returns:
            Count of activated pixels
        """
        activated_pixels = torch.where(image > 0, torch.Tensor([1.0]), torch.Tensor([0.0]))
        return torch.sum(activated_pixels)

    @staticmethod
    def fn_entropy(image: torch.Tensor) -> torch.Tensor:
        """Compute entropy-based loss.

        Args:
            image: Input image tensor

        Returns:
            Negative normalized log probability sum
        """
        p_i = lambda i_x: torch.sum(torch.where(image == i_x, 1.0, 0.0)) / (
            image.shape[0] * image.shape[1]
        )
        p_i_vmapped = torch.vmap(p_i, 0)
        img_uniques = torch.unique(image)
        p_i_values = p_i_vmapped(img_uniques)

        return -torch.sum(torch.log(p_i_values)) / (image.shape[0] * image.shape[1])

    def fn_image_range(self, image: torch.Tensor) -> torch.Tensor:
        """Compute image range loss based on histogram.

        Args:
            image: Input image tensor

        Returns:
            Image area loss applied to histogram probabilities
        """
        histogram, _ = torch.histogram(image.view(-1), bins=50)
        prob = histogram.float() / histogram.sum().float()
        return self.fn_image_area(prob)

    def _create_centered_gaussian_kernel(
        self,
        size: tuple[float, int],
        sigma: tuple[int, int] = (10, 10),
    ) -> torch.Tensor:
        """Create a centered Gaussian kernel.

        Args:
            size: Kernel size as (height, width)
            sigma: Standard deviations as (sigma_x, sigma_y)

        Returns:
            Normalized Gaussian kernel tensor
        """
        x_coord = torch.arange(0, size[1], dtype=torch.float32) - torch.tensor([size[1] // 2])
        y_coord = torch.arange(0, size[0], dtype=torch.float32) - torch.tensor([int(size[0]) // 2])
        rows_grid, column_grid = torch.meshgrid(y_coord, x_coord, indexing="ij")

        gaussian_kernel = torch.exp(
            -(column_grid**2 / (2.0 * sigma[0] ** 2) + rows_grid**2 / (2.0 * sigma[1] ** 2))
        )
        gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()

        return gaussian_kernel

    def fn_weighted(
        self,
        image: torch.Tensor,
        patch_size: tuple[int, int] = (10, 10),
        sigma: tuple[int, int] = (10, 10),
        fun: Callable[[torch.Tensor], torch.Tensor] = torch.var,
    ) -> torch.Tensor:
        """Compute weighted loss using patch-based evaluation.

        Divides image into patches, computes loss for each patch,
        and weights by a Gaussian centered on the image.

        Args:
            image: Input image tensor
            patch_size: Size of patches
            sigma: Gaussian weighting sigma
            fun: Loss function to apply to each patch

        Returns:
            Weighted sum of patch losses
        """
        pad_size_y = (
            0
            if image.shape[0] % patch_size[0] == 0
            else (patch_size[0] - image.shape[0] % patch_size[0]) // 2
        )
        pad_size_x = (
            0
            if image.shape[1] % patch_size[1] == 0
            else (patch_size[1] - image.shape[1] % patch_size[1]) // 2
        )

        image_padded = F.pad(image, (pad_size_x, pad_size_x, pad_size_y, pad_size_y))
        patches = image_padded.unfold(0, patch_size[0], patch_size[0]).unfold(
            1, patch_size[1], patch_size[1]
        )
        patches_flattened = patches.reshape((-1, patches.shape[-2], patches.shape[-1]))

        contrast_patches = torch.vmap(fun, 0)(patches_flattened)
        gaussian_kernel = self._create_centered_gaussian_kernel(
            (patches.shape[0], patches.shape[1]), sigma
        )
        gaussian_kernel_flattened = gaussian_kernel.view(-1)

        return torch.sum(torch.mul(gaussian_kernel_flattened, contrast_patches))

    def fn_moran_index(
        self,
        image: torch.Tensor,
        sigma: tuple[float, float] = (1.0, 1.0),
        kernel_size: tuple[int, int] = (5, 5),
    ) -> torch.Tensor:
        """Compute Moran's I spatial autocorrelation index.

        Measures the degree to which similar values cluster spatially.

        Args:
            image: Input image tensor
            sigma: Gaussian kernel sigma (unused, uses pre-computed kernel)
            kernel_size: Size of the spatial weights kernel

        Returns:
            Moran's I index value
        """
        gaussian_kernel = self.gaussian_kernel
        center_val = gaussian_kernel[int(kernel_size[0] / 2), int(kernel_size[1] / 2)]
        weights = gaussian_kernel / (1 - center_val)
        weights[int(kernel_size[0] / 2), int(kernel_size[1] / 2)] = 0

        standardized_image = (image - image.mean()) / image.std()

        spatially_convoluted_img = F.conv2d(
            standardized_image.view(1, 1, image.shape[0], image.shape[1]),
            weights.view(1, 1, weights.shape[0], weights.shape[1]),
            padding="same",
        ).squeeze()

        moran_index = torch.sum(torch.mul(standardized_image, spatially_convoluted_img)) / (
            image.shape[0] * image.shape[1]
        )

        return moran_index

    def fn_geary_contiguity_ratio(
        self,
        image: torch.Tensor,
        sigma: tuple[float, float] = (1.0, 1.0),
        kernel_size: tuple[int, int] = (5, 5),
    ) -> torch.Tensor:
        """Compute Geary's C contiguity ratio.

        Measures spatial autocorrelation based on squared differences.

        Args:
            image: Input image tensor
            sigma: Gaussian kernel sigma (unused, uses pre-computed kernel)
            kernel_size: Size of the spatial weights kernel

        Returns:
            Geary's C ratio value
        """
        gaussian_kernel = self.gaussian_kernel
        center_val = gaussian_kernel[int(kernel_size[0] / 2), int(kernel_size[1] / 2)]
        weights = gaussian_kernel / (1 - center_val)
        weights[int(kernel_size[0] / 2), int(kernel_size[1] / 2)] = 0

        standardized_image = (image - image.mean()) / image.std()
        squared_standardized_image = standardized_image**2

        second_term = F.conv2d(
            squared_standardized_image.view(1, 1, image.shape[0], image.shape[1]),
            weights.view(1, 1, weights.shape[0], weights.shape[1]),
            padding="same",
        ).squeeze()

        third_term = torch.mul(
            2 * standardized_image,
            F.conv2d(
                standardized_image.view(1, 1, image.shape[0], image.shape[1]),
                weights.view(1, 1, weights.shape[0], weights.shape[1]),
                padding="same",
            ).squeeze(),
        )

        c = squared_standardized_image + second_term + third_term

        return 0.5 * (1 / (image.shape[0] * image.shape[1])) * torch.sum(c)
