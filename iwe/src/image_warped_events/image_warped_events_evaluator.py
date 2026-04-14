"""
Image Warped Events Evaluator.

Provides tools for warping events according to motion models and evaluating
the sharpness of the resulting image of warped events (IWE).
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch.func import jacrev
from torchvision.transforms import GaussianBlur

from .sharpness_loss_fns import SharpnessLossFunctionSuite


class ImageWarpedEventsEvaluator:
    """Evaluator for image warped events using various motion models and sharpness metrics.

    This class implements event warping using different motion models (rotation,
    translation, translation with divergence) and evaluates the sharpness of
    the resulting accumulated image using various loss functions.

    Attributes:
        motion_model: The motion model used for warping ('rotation', 'translation',
            or 'translation_divergence')
        accumulation_type: How events are accumulated ('count_with_bilinear_voting',
            'count_with_gaussian_voting', or 'density_no_smoothing')
        use_polarity: Whether to use event polarity in accumulation
        device: The torch device (CPU or CUDA)
    """

    def __init__(
        self,
        camera_intrinsics: torch.Tensor,
        camera_intrinsics_inv: torch.Tensor,
        img_size: tuple[int, int],
        gauss_kernel_size: int,
        gaussian_sigma: torch.Tensor,
        sharpness_function_type: str = "variance",
        use_polarity: bool = False,
        motion_model: Literal["rotation", "translation", "translation_divergence"] = "rotation",
        param_to_eval: list[bool] | None = None,
        img_area_kernel: str = "exponential",
        accumulation_type: Literal[
            "count_with_bilinear_voting", "count_with_gaussian_voting", "density_no_smoothing"
        ] = "count_with_bilinear_voting",
        iwe_padding: tuple[int, int] = (10, 10),
        use_gpu: bool = False,
        dvs_threshold: float = 0.0,
    ) -> None:
        """Initialize the ImageWarpedEventsEvaluator.

        Args:
            camera_intrinsics: 3x3 camera intrinsics matrix
            camera_intrinsics_inv: 3x3 inverse camera intrinsics matrix
            img_size: Image size as (height, width)
            gauss_kernel_size: Size of the Gaussian kernel for voting scheme
            gaussian_sigma: 2D sigma for Gaussian kernel (torch.Tensor)
            sharpness_function_type: Type of sharpness function (see SharpnessLossFunctionSuite)
            use_polarity: Whether to use event polarity in accumulation
            motion_model: Motion model for warping events
            param_to_eval: Which parameters to evaluate [x, y, z] (default: all True)
            img_area_kernel: Kernel type for image area loss function
            accumulation_type: Method for accumulating events into image
            iwe_padding: Padding for the IWE image (height_pad, width_pad)
            use_gpu: Whether to use GPU if available
            dvs_threshold: DVS log-domain threshold for polarity weight correction.
                When > 0, negative events are scaled by exp(dvs_threshold) to
                compensate for the log-domain asymmetry between positive and
                negative threshold crossings. Set to 0 to disable (default).
        """
        if param_to_eval is None:
            param_to_eval = [True, True, True]

        self.use_polarity = use_polarity
        # Polarity weight correction: exp(th) compensates for log-domain asymmetry
        # where each positive event represents exp(th)-1 linear change but each
        # negative event represents only 1-exp(-th). Ratio = exp(th).
        self.neg_polarity_weight = float(np.exp(dvs_threshold)) if dvs_threshold > 0 else 1.0
        self.motion_model = motion_model
        self.param_to_eval = param_to_eval
        self.device = torch.device("cuda" if torch.cuda.is_available() and use_gpu else "cpu")
        self.sharpness_function = SharpnessLossFunctionSuite(sharpness_function_type, img_area_kernel)
        self.camera_intrinsics = camera_intrinsics.to(self.device).to(torch.float32)
        self.camera_intrinsics_inv = camera_intrinsics_inv.to(self.device).to(torch.float32)
        self.img_size = img_size  # (height, width)
        self.derivative_loss_fn = jacrev(self._loss_fn_with_aux, has_aux=True)
        self.accumulation_type = accumulation_type
        self.iwe_padding = iwe_padding

        # Bilinear voting path: GaussianBlur smoother (uses the caller's kernel size)
        self.gaussian_smoother = GaussianBlur(gauss_kernel_size, list(gaussian_sigma)).to(self.device)

        # Gaussian voting path: adaptive kernel sized to σ
        # The exponent uses exp(-r²/σ²), so weights drop to exp(-9) ≈ 0.01%
        # at r = 3σ. Kernel covers ±3σ with a minimum of 3×3.
        max_sigma = float(gaussian_sigma.max())
        voting_k_size = max(3, 2 * int(np.ceil(3 * max_sigma)) + 1)
        self.gaussian_sigma = gaussian_sigma.clone().detach().to(self.device)
        self.center_kernel = torch.Tensor(
            [voting_k_size // 2, voting_k_size // 2]
        ).to(self.device)
        self.idx_kernel = self._get_idx_kernel(voting_k_size).to(self.device)

        # Pre-computed constants for accumulate_events_gaussian_voting
        self._padding_offset = torch.flip(
            torch.Tensor(self.iwe_padding), [0]
        ).to(self.device)

    @staticmethod
    def _get_idx_kernel(k_size: int) -> torch.Tensor:
        """Generate index kernel for Gaussian voting.

        Args:
            k_size: Kernel size

        Returns:
            Tensor of kernel indices with shape (k_size*k_size, 2)
        """
        rows, cols = np.indices((k_size, k_size))
        kernel_idx = np.column_stack([cols.ravel(), rows.ravel()])
        return torch.Tensor(kernel_idx)

    def rotation_matrix(self, rot_vel: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Compute rotation matrix using Rodrigues formula.

        Args:
            rot_vel: Angular velocity vector (3,)
            time: Time scalar

        Returns:
            3x3 rotation matrix
        """
        time = time.to(self.device)

        # Rodrigues formula: closed-form matrix exponential for rotations
        rot_base = torch.stack([
            torch.stack([torch.tensor(0.0), -rot_vel[2], rot_vel[1]]),
            torch.stack([rot_vel[2], torch.tensor(0.0), -rot_vel[0]]),
            torch.stack([-rot_vel[1], rot_vel[0], torch.tensor(0.0)]),
        ]).to(self.device)

        rot_matrix = (
            torch.eye(3, device=self.device, dtype=torch.float32)
            + torch.sin(time) * rot_base
            + (1 - torch.cos(time)) * (rot_base @ rot_base)
        )
        return rot_matrix

    def rotate_event(self, event: torch.Tensor, rot_vel: torch.Tensor) -> torch.Tensor:
        """Rotate a single event according to angular velocity.

        Args:
            event: Event tensor (x, y, t, p)
            rot_vel: Angular velocity vector (3,)

        Returns:
            Warped event tensor (x_warped, y_warped, t, p)
        """
        time = event[2]
        rotation_m = self.rotation_matrix(rot_vel, time)
        point_2d = torch.stack([event[0], event[1], torch.tensor(1.0)]).to(torch.float32).to(self.device)
        point_3d = torch.matmul(self.camera_intrinsics_inv, point_2d)
        point_3d_rot = torch.matmul(rotation_m, point_3d)
        point_2d_warped = torch.matmul(self.camera_intrinsics, point_3d_rot)
        point_2d_warped = point_2d_warped / point_2d_warped[2]

        return torch.stack([point_2d_warped[0], point_2d_warped[1], event[2], event[3]])

    def translate_event(
        self, event: torch.Tensor, tran_vel: torch.Tensor, depth: torch.Tensor
    ) -> torch.Tensor:
        """Translate a single event according to translational velocity.

        Args:
            event: Event tensor (x, y, t, p)
            tran_vel: Translational velocity vector (3,)
            depth: Depth of the event point

        Returns:
            Warped event tensor (x_warped, y_warped, t, p)
        """
        tran_vel_mod = torch.stack([
            tran_vel[0] if self.param_to_eval[0] else torch.tensor(0.0),
            tran_vel[1] if self.param_to_eval[1] else torch.tensor(0.0),
            tran_vel[2] if self.param_to_eval[2] else torch.tensor(0.0),
        ])

        time = event[2]
        point_3d = torch.stack([
            torch.Tensor(((event[0] - self.camera_intrinsics[0, 2]) / self.camera_intrinsics[0, 0]) * depth),
            torch.Tensor(((event[1] - self.camera_intrinsics[1, 2]) / self.camera_intrinsics[1, 1]) * depth),
            depth,
        ])

        point_3d_trans = point_3d + tran_vel_mod * time
        x_warped = (point_3d_trans[0] * self.camera_intrinsics[0, 0]) / point_3d_trans[2] + self.camera_intrinsics[0, 2]
        y_warped = (point_3d_trans[1] * self.camera_intrinsics[1, 1]) / point_3d_trans[2] + self.camera_intrinsics[1, 2]

        return torch.stack([x_warped, y_warped, event[2], event[3]])

    def translate_event_with_divergence(
        self, event: torch.Tensor, divergence: torch.Tensor
    ) -> torch.Tensor:
        """Translate a single event using the divergence model.

        This models radial motion (expansion/contraction) from the optical center.
        Each image point moves radially: x' = x * (1 + D * dt), where D = v_Z / Z
        is the visual divergence.

        Args:
            event: Event tensor (x, y, t, p)
            divergence: Divergence parameter as a 1-element tensor [D]

        Returns:
            Warped event tensor (x_warped, y_warped, t, p)
        """
        D = divergence[0]
        event_0_centered_x = event[0] - self.camera_intrinsics[0, 2]
        event_0_centered_y = event[1] - self.camera_intrinsics[1, 2]

        event_warped_x = (
            event_0_centered_x + (event_0_centered_x * D * event[2])
        ) + self.camera_intrinsics[0, 2]
        event_warped_y = (
            event_0_centered_y + (event_0_centered_y * D * event[2])
        ) + self.camera_intrinsics[1, 2]

        return torch.stack([event_warped_x, event_warped_y, event[2], event[3]])

    def events_warping(
        self,
        events: torch.Tensor,
        motion_params: torch.Tensor,
        depth: torch.Tensor = torch.tensor(1.0),
    ) -> torch.Tensor:
        """Warp events using the configured motion model.

        Events are assumed to be referenced against the first event time,
        so the first event timestamp is always 0.

        Args:
            events: Events tensor with shape (N, 4) where columns are (x, y, t, p)
            motion_params: Motion parameters (interpretation depends on motion_model)
            depth: Depth for translation model (default: 1.0)

        Returns:
            Warped events tensor with shape (N, 4) where columns are (x_warped, y_warped, t, p)
        """
        if self.motion_model == "rotation":
            warped_events = torch.vmap(self.rotate_event, in_dims=(0, None))(events, motion_params)
        elif self.motion_model == "translation":
            warped_events = torch.vmap(self.translate_event, in_dims=(0, None, None))(
                events, motion_params, depth
            )
        elif self.motion_model == "translation_divergence":
            warped_events = torch.vmap(self.translate_event_with_divergence, in_dims=(0, None))(
                events, motion_params
            )
        else:
            raise ValueError(f"Motion model '{self.motion_model}' is not supported")

        return warped_events

    def accumulate_events_bilinear_voting(
        self, warped_xy: torch.Tensor, polarities: torch.Tensor
    ) -> torch.Tensor:
        """Accumulate events onto a 2D image using bilinear voting.

        Each event contributes to its 4 nearest pixels proportionally to
        the distance from each pixel center.

        Args:
            warped_xy: Warped event coordinates with shape (N, 2)
            polarities: Event polarities with shape (N,)

        Returns:
            2D image of accumulated events
        """
        iwe_size = torch.Size((
            self.img_size[0] + self.iwe_padding[0],
            self.img_size[1] + self.iwe_padding[1],
        ))
        iwe = torch.zeros(iwe_size, dtype=torch.float32).to(self.device)

        x_float = warped_xy[:, 0]
        y_float = warped_xy[:, 1]

        x_int = x_float.floor()
        y_int = y_float.floor()

        dx = (x_float - x_int).to(torch.float32).to(self.device)
        dy = (y_float - y_int).to(torch.float32).to(self.device)

        x_ind = (x_int + self.iwe_padding[1]).long()
        y_ind = (y_int + self.iwe_padding[0]).long()

        zero = torch.tensor([0.0]).to(self.device)
        one = torch.tensor([1.0]).to(self.device)

        valid_indexes = (
            torch.where(x_ind > 0, one, zero)
            * torch.where(y_ind > 0, one, zero)
            * torch.where(x_ind < iwe_size[1] - 1, one, zero)
            * torch.where(iwe_size[0] - 1 > y_ind, one, zero)
        )
        valid_indexes = valid_indexes.bool()

        y_ind = y_ind[valid_indexes]
        x_ind = x_ind[valid_indexes]
        dx = dx[valid_indexes]
        dy = dy[valid_indexes]
        polarities = polarities[valid_indexes]

        if self.use_polarity:
            iwe.index_put_((y_ind, x_ind), polarities * (1.0 - dx) * (1.0 - dy), accumulate=True)
            iwe.index_put_((y_ind, x_ind + 1), polarities * dx * (1.0 - dy), accumulate=True)
            iwe.index_put_((y_ind + 1, x_ind), polarities * (1.0 - dx) * dy, accumulate=True)
            iwe.index_put_((y_ind + 1, x_ind + 1), polarities * dx * dy, accumulate=True)
        else:
            iwe.index_put_((y_ind, x_ind), (1.0 - dx) * (1.0 - dy), accumulate=True)
            iwe.index_put_((y_ind, x_ind + 1), dx * (1.0 - dy), accumulate=True)
            iwe.index_put_((y_ind + 1, x_ind), (1.0 - dx) * dy, accumulate=True)
            iwe.index_put_((y_ind + 1, x_ind + 1), dx * dy, accumulate=True)

        return iwe

    def _gaussian_event_kernel(self, warped_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the Gaussian voting kernel for a single warped event.

        Args:
            warped_xy: Single event coordinates (x, y)

        Returns:
            Tuple of (kernel indices, normalized Gaussian weights)
        """
        event_int = warped_xy.long()
        decimals = warped_xy - event_int
        event_int = torch.where(decimals > 0.5, event_int + 1, event_int)
        decimals = torch.where(decimals > 0.5, decimals - 1.0, decimals)

        gaussian_mu = self.center_kernel + decimals
        inside_exp = (self.idx_kernel - gaussian_mu) ** 2 / self.gaussian_sigma**2
        sum_xy = torch.sum(inside_exp, 1)
        gaussian = torch.exp(-sum_xy)
        gaussian_norm = gaussian / torch.sum(gaussian)
        idx_in_img = event_int - self.center_kernel + self.idx_kernel

        return idx_in_img.long(), gaussian_norm

    def accumulate_events_gaussian_voting(
        self, warped_xy: torch.Tensor, polarities: torch.Tensor
    ) -> torch.Tensor:
        """Accumulate events using Gaussian voting.

        Each event contributes to surrounding pixels with Gaussian-weighted votes.
        The kernel size is adaptive to σ (set in __init__), so small σ values
        use a small kernel for efficiency.

        Args:
            warped_xy: Warped event coordinates with shape (N, 2)
            polarities: Event polarities with shape (N,)

        Returns:
            2D image of accumulated events
        """
        iwe_size = torch.Size((
            self.img_size[0] + self.iwe_padding[0],
            self.img_size[1] + self.iwe_padding[1],
        ))
        img = torch.zeros(iwe_size, dtype=torch.float32).to(self.device)

        idx_image, gaussian_norm = torch.vmap(self._gaussian_event_kernel)(warped_xy)

        if self.use_polarity:
            gaussian_norm = gaussian_norm * polarities.unsqueeze(1)

        idx_flat = idx_image.reshape((-1, 2)) + self._padding_offset
        weights_flat = gaussian_norm.reshape((-1,))

        valid = (
            (idx_flat[:, 0] >= 0)
            & (idx_flat[:, 1] >= 0)
            & (idx_flat[:, 0] < iwe_size[1])
            & (idx_flat[:, 1] < iwe_size[0])
        )

        img.index_put_(
            (idx_flat[valid, 1].long(), idx_flat[valid, 0].long()),
            weights_flat[valid],
            accumulate=True,
        )
        return img

    def accumulate_events_density_no_smoothing(
        self, warped_xy: torch.Tensor, polarities: torch.Tensor
    ) -> torch.Tensor:
        """Accumulate events with density estimation without smoothing.

        Uses a kernel density estimate where each event's contribution is based
        on its proximity to other events.

        Args:
            warped_xy: Warped event coordinates with shape (N, 2)
            polarities: Event polarities with shape (N,)

        Returns:
            2D image of accumulated events
        """
        iwe_size = torch.Size((
            self.img_size[0] + self.iwe_padding[0],
            self.img_size[1] + self.iwe_padding[1],
        ))
        img = torch.zeros(iwe_size, dtype=torch.float32).to(self.device)

        def density_kernel(
            diff: torch.Tensor, cov_det: torch.Tensor, cov_inv: torch.Tensor
        ) -> torch.Tensor:
            assert diff.shape[0] == 2  # Only works for 2D
            norm = 1 / ((2 * np.pi) * torch.sqrt(cov_det))
            return norm * torch.exp(-0.5 * diff @ cov_inv @ diff[:, None])

        density_kernel_vmapped = torch.vmap(
            torch.vmap(density_kernel, in_dims=(0, None, None)), in_dims=(0, None, None)
        )

        diffs = warped_xy[:, None] - warped_xy[None, :]

        # TODO: Move the sigma for the density kernel to class initialization
        cov = torch.eye(2, dtype=torch.float32, device=self.device) * 5
        cov_det = torch.det(cov)
        cov_inv = torch.inverse(cov)

        # Find contributions of each event to the other events
        grammatrix = density_kernel_vmapped(diffs, cov_det, cov_inv).squeeze()
        if self.use_polarity:
            event_contributions = grammatrix @ polarities
        else:
            event_contributions = grammatrix @ torch.ones_like(polarities)

        # Normalize contributions
        event_contributions = event_contributions / torch.max(event_contributions)

        # Get the rounded indices
        rounded_indices = warped_xy.round().long() + torch.tensor(self.iwe_padding).to(self.device)

        # Clip rounded indices to prevent out-of-bounds access
        rounded_indices[:, 0] = torch.clip(rounded_indices[:, 0], 0, iwe_size[1] - 1)
        rounded_indices[:, 1] = torch.clip(rounded_indices[:, 1], 0, iwe_size[0] - 1)

        # Accumulate the contributions
        img.index_put_(
            (rounded_indices[:, 1], rounded_indices[:, 0]),
            event_contributions,
            accumulate=True,
        )
        return img

    def compute_iwe(
        self,
        motion_params: torch.Tensor,
        batch: torch.Tensor,
        depth: torch.Tensor = torch.tensor(1.0),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the image of warped events.

        Args:
            motion_params: Motion parameters for warping
            batch: Events tensor with shape (N, 4) where columns are (x, y, t, p)
            depth: Depth for translation model (default: 1.0)

        Returns:
            (iwe, warped_events) — iwe is the 2D accumulated image,
            warped_events is the (N, 4) tensor of warped event coordinates.
        """
        warped_events = self.events_warping(batch, motion_params, depth)
        warped_xy = warped_events[:, :2]
        polarities = torch.where(
            warped_events[:, 3] > 0, 1.0, -self.neg_polarity_weight
        ).to(self.device)

        if self.accumulation_type == "count_with_bilinear_voting":
            iwe = self.accumulate_events_bilinear_voting(warped_xy, polarities)
            iwe = self.gaussian_smoother(iwe.view(1, iwe.shape[0], iwe.shape[1]))
            iwe = iwe.squeeze()
        elif self.accumulation_type == "count_with_gaussian_voting":
            iwe = self.accumulate_events_gaussian_voting(warped_xy, polarities)
        elif self.accumulation_type == "density_no_smoothing":
            iwe = self.accumulate_events_density_no_smoothing(warped_xy, polarities)
        else:
            raise ValueError(f"Accumulation type '{self.accumulation_type}' is not supported")

        return iwe, warped_events

    def loss_fn(
        self,
        motion_params: torch.Tensor,
        batch: torch.Tensor,
        depth: torch.Tensor = torch.tensor(1.0),
    ) -> torch.Tensor:
        """Evaluate the sharpness loss function.

        Args:
            motion_params: Motion parameters for warping
            batch: Events tensor with shape (N, 4)
            depth: Depth for translation model (default: 1.0)

        Returns:
            Scalar loss value (lower is sharper for most loss functions)
        """
        iwe, _ = self.compute_iwe(motion_params, batch, depth)
        return self.sharpness_function.fn_loss(iwe)

    def _loss_fn_with_aux(
        self,
        motion_params: torch.Tensor,
        batch: torch.Tensor,
        depth: torch.Tensor = torch.tensor(1.0),
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Loss function that returns (loss, (loss, warped_events)) for jacrev.

        The first element is differentiated; the tuple is passed through
        as auxiliary data so the caller gets the loss value and the
        warped events (for iterative refinement) for free.
        """
        iwe, warped_events = self.compute_iwe(motion_params, batch, depth)
        loss = self.sharpness_function.fn_loss(iwe)
        return loss, (loss, warped_events)

    def jacobian_loss_fn(
        self,
        motion_params: torch.Tensor,
        batch: torch.Tensor,
        depth: torch.Tensor = torch.tensor(1.0),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the Jacobian, loss, and warped events in one pass.

        Args:
            motion_params: Motion parameters for warping
            batch: Events tensor with shape (N, 4)
            depth: Depth for translation model (default: 1.0)

        Returns:
            (jacobian, loss, warped_events) — jacobian has shape matching
            motion_params, loss is a scalar, warped_events is (N, 4).
        """
        torch.cuda.empty_cache()
        motion_params = motion_params.to(self.device)
        batch = batch.to(self.device)
        depth = depth.to(self.device)
        jac, (loss, warped_events) = self.derivative_loss_fn(
            motion_params, batch, depth
        )
        return jac, loss, warped_events
