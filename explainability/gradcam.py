"""Grad-CAM and Grad-CAM++ explainability implementation using custom PyTorch hooks.

Supports both single-frame 2D spatial models (e.g. Xception, 4-channel CNN) and
sequence models (e.g. Phase 6 HybridModel with BiLSTM and temporal attention).
Generates per-frame heatmaps on the last convolution block, bilinear upsampling to
input resolution, min-max bounded normalization to [0, 1], Jet colormap overlays,
and ranking of top-attention frames from learned temporal attention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from explainability.heatmap_generator import (
    apply_colormap_on_image,
    bilinear_upsample_heatmap,
    create_composite_visualization,
    normalize_heatmap,
)


@dataclass
class TopFrameInfo:
    """Information for a ranked frame based on temporal attention."""
    frame_index: int
    rank: int
    attention_weight: float
    heatmap: np.ndarray
    overlay: Optional[np.ndarray] = None
    composite: Optional[np.ndarray] = None


@dataclass
class GradCAMResult:
    """Container for Grad-CAM execution outputs."""
    method: str
    target_layer_name: str
    logits: np.ndarray
    probabilities: np.ndarray
    heatmaps: np.ndarray  # (H, W) or (T, H, W) normalized to [0, 1]
    overlays: Optional[np.ndarray] = None  # (H, W, 3) or (T, H, W, 3) uint8 RGB
    attention_weights: Optional[np.ndarray] = None  # (T,) if temporal model
    top_frames: List[TopFrameInfo] = field(default_factory=list)


def find_last_conv_layer(model: nn.Module) -> Tuple[str, nn.Conv2d]:
    """Find the last nn.Conv2d module in the model's named modules."""
    last_name = None
    last_module = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_name = name
            last_module = module

    if last_module is None or last_name is None:
        raise ValueError("No nn.Conv2d layer found in the provided model.")
    return last_name, last_module


class GradCAM:
    """Grad-CAM engine supporting 2D spatial and temporal sequence models.
    
    Parameters
    ----------
    model:
        PyTorch neural network (eval or train mode; will be set to eval during explanation).
    target_layer:
        The target convolutional layer (or layer name). If None, automatically selects
        the last nn.Conv2d layer in the model.
    use_gradcam_pp:
        If True, applies Grad-CAM++ higher-order weighting instead of standard Grad-CAM.
    device:
        Torch device to run on. If None, inferred from model parameters.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[Union[nn.Module, str]] = None,
        use_gradcam_pp: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.use_gradcam_pp = use_gradcam_pp

        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = device

        # Resolve target layer
        if target_layer is None:
            self.layer_name, self.layer = find_last_conv_layer(model)
        elif isinstance(target_layer, str):
            named_dict = dict(model.named_modules())
            if target_layer not in named_dict:
                raise KeyError(f"Target layer name '{target_layer}' not found in model.")
            self.layer_name = target_layer
            self.layer = named_dict[target_layer]
        elif isinstance(target_layer, nn.Module):
            self.layer = target_layer
            self.layer_name = type(target_layer).__name__
            for n, m in model.named_modules():
                if m is target_layer:
                    self.layer_name = n
                    break
        else:
            raise TypeError(f"Invalid target_layer type: {type(target_layer)}")

        self._activations: Optional[torch.Tensor] = None
        self._hook_handle = None

    def _register_hooks(self) -> None:
        """Register forward hook on the target convolutional layer."""
        self._activations = None

        def forward_hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if isinstance(output, tuple):
                output = output[0]
            self._activations = output

        self._hook_handle = self.layer.register_forward_hook(forward_hook)

    def _remove_hooks(self) -> None:
        """Clean up registered hooks."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def _compute_cam_weights(
        self, gradients: torch.Tensor, activations: torch.Tensor
    ) -> torch.Tensor:
        """Compute channel importance weights from gradients and activations."""
        if not self.use_gradcam_pp:
            # Standard Grad-CAM: Global average pooling over spatial dimensions
            # gradients: (N, C, H, W) -> weights: (N, C, 1, 1)
            return gradients.mean(dim=(-2, -1), keepdim=True)

        # Grad-CAM++: Higher-order derivatives weighting
        grads_power_2 = gradients.pow(2)
        grads_power_3 = grads_power_2 * gradients
        sum_activations = torch.sum(activations, dim=(-2, -1), keepdim=True)
        denom = 2 * grads_power_2 + sum_activations * grads_power_3
        denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
        alphas = grads_power_2 / denom
        weights = (alphas * torch.relu(gradients)).sum(dim=(-2, -1), keepdim=True)
        return weights

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class_index: int = 0,
        source_images: Optional[Union[Image.Image, np.ndarray, List[Any]]] = None,
        alpha: float = 0.58,
    ) -> GradCAMResult:
        """Generate Grad-CAM heatmaps and overlays.
        
        Parameters
        ----------
        input_tensor:
            Input tensor: either 4D (B, C, H, W) or 5D (B, T, C, H, W).
            Typically B=1 during single-sample explainability analysis.
        target_class_index:
            Index of the logit to explain (default 0 for binary classification).
        source_images:
            Original image(s) for Jet overlay blending.
            Can be a single Image/ndarray for 4D input, or a list of T images for 5D input.
        alpha:
            Blending coefficient for image in Jet overlay: alpha * img + (1 - alpha) * heat.

        Returns
        -------
        GradCAMResult:
            Structured result containing heatmaps, overlays, logits, probabilities,
            and ranked top-attention frames.
        """
        self.model.eval()
        self._register_hooks()

        try:
            tensor = input_tensor.to(self.device)
            is_sequence = tensor.dim() == 5
            if is_sequence:
                B, T, C, H, W = tensor.shape
            elif tensor.dim() == 4:
                B, C, H, W = tensor.shape
                T = 1
            else:
                raise ValueError(
                    f"input_tensor must be 4D (B, C, H, W) or 5D (B, T, C, H, W), got {tensor.shape}"
                )

            self.model.zero_grad(set_to_none=True)

            # Forward pass with gradient tracking enabled
            with torch.enable_grad():
                tensor_var = tensor.clone().detach().requires_grad_(True)
                outputs = self.model(tensor_var)

                attn_weights_tensor: Optional[torch.Tensor] = None
                if isinstance(outputs, tuple):
                    logits_tensor, attn_weights_tensor = outputs[0], outputs[1]
                else:
                    logits_tensor = outputs

                if self._activations is None:
                    raise RuntimeError(
                        f"Hook failed to capture activations from layer {self.layer_name}."
                    )

                # Reshape logits to (B, num_outputs)
                class_logits = logits_tensor.reshape(B, -1)
                if target_class_index >= class_logits.shape[1]:
                    raise IndexError(
                        f"target_class_index {target_class_index} exceeds logit dimension {class_logits.shape[1]}"
                    )

                target_logit = class_logits[0, target_class_index]

                # Backpropagate target logit into target layer activations
                gradients = torch.autograd.grad(
                    target_logit,
                    self._activations,
                    retain_graph=False,
                    create_graph=False,
                )[0]

                activations = self._activations.detach()

                # Compute Grad-CAM weights and weighted combination
                weights = self._compute_cam_weights(gradients, activations)
                cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))

                # Bilinear upsample CAM to input spatial resolution (H, W)
                cam_upsampled = F.interpolate(
                    cam,
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                )

                # Squeeze channel dimension: (N, 1, H, W) -> (N, H, W)
                cam_np = cam_upsampled.squeeze(1).detach().cpu().numpy()

                # Normalize each frame heatmap independently to [0, 1]
                N = cam_np.shape[0]
                normalized_heatmaps = np.zeros((N, H, W), dtype=np.float32)
                for i in range(N):
                    normalized_heatmaps[i] = normalize_heatmap(cam_np[i])

                # Shape structuring
                if is_sequence:
                    # Reshape to (T, H, W) for B=1
                    final_heatmaps = normalized_heatmaps[:T]
                else:
                    # (H, W) for single image
                    final_heatmaps = normalized_heatmaps[0]

                # Compute probability via sigmoid
                logits_val = class_logits.detach().cpu().numpy()
                probs_val = 1.0 / (1.0 + np.exp(-logits_val))

                # Prepare overlays if source images are provided
                overlays_np: Optional[np.ndarray] = None
                top_frames_list: List[TopFrameInfo] = []

                # Handle temporal attention ranking if available
                attn_np: Optional[np.ndarray] = None
                if attn_weights_tensor is not None:
                    attn_np = attn_weights_tensor[0].detach().cpu().numpy()

                # Unify source images list
                img_list: Optional[List[Any]] = None
                if source_images is not None:
                    if isinstance(source_images, (list, tuple)):
                        img_list = list(source_images)
                    else:
                        img_list = [source_images]

                if img_list is not None:
                    if is_sequence:
                        overlays = []
                        for i in range(min(T, len(img_list))):
                            ov = apply_colormap_on_image(
                                img_list[i], final_heatmaps[i], alpha=alpha
                            )
                            overlays.append(ov)
                        overlays_np = np.stack(overlays, axis=0)
                    else:
                        overlays_np = apply_colormap_on_image(
                            img_list[0], final_heatmaps, alpha=alpha
                        )

                # Rank top-attention frames
                if is_sequence and attn_np is not None:
                    sorted_order = np.argsort(attn_np)[::-1]  # descending
                    for rank, idx in enumerate(sorted_order):
                        frame_idx = int(idx)
                        frame_heat = final_heatmaps[frame_idx]
                        frame_ov = overlays_np[frame_idx] if overlays_np is not None else None
                        frame_comp = None
                        if frame_ov is not None and img_list is not None and frame_idx < len(img_list):
                            frame_comp = create_composite_visualization(
                                img_list[frame_idx],
                                frame_heat,
                                frame_ov,
                                title=f"Frame {frame_idx:02d} (Rank {rank+1})",
                                attention_weight=float(attn_np[frame_idx]),
                            )

                        top_frames_list.append(
                            TopFrameInfo(
                                frame_index=frame_idx,
                                rank=rank + 1,
                                attention_weight=float(attn_np[frame_idx]),
                                heatmap=frame_heat,
                                overlay=frame_ov,
                                composite=frame_comp,
                            )
                        )
                elif not is_sequence:
                    comp = None
                    if overlays_np is not None and img_list is not None:
                        comp = create_composite_visualization(
                            img_list[0],
                            final_heatmaps,
                            overlays_np,
                            title="Single Frame Explanation",
                        )
                    top_frames_list.append(
                        TopFrameInfo(
                            frame_index=0,
                            rank=1,
                            attention_weight=1.0,
                            heatmap=final_heatmaps,
                            overlay=overlays_np,
                            composite=comp,
                        )
                    )

                return GradCAMResult(
                    method="Grad-CAM++" if self.use_gradcam_pp else "Grad-CAM",
                    target_layer_name=self.layer_name,
                    logits=logits_val,
                    probabilities=probs_val,
                    heatmaps=final_heatmaps,
                    overlays=overlays_np,
                    attention_weights=attn_np,
                    top_frames=top_frames_list,
                )

        finally:
            self._remove_hooks()


class GradCAMPlusPlus(GradCAM):
    """Grad-CAM++ convenience subclass with use_gradcam_pp=True."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[Union[nn.Module, str]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(
            model=model,
            target_layer=target_layer,
            use_gradcam_pp=True,
            device=device,
        )


class TemporalGradCAM(GradCAM):
    """Specialized Grad-CAM for temporal models like HybridModel.
    
    Provides convenient handling of (T, 4, H, W) sequences and temporal attention.
    """

    def generate_sequence(
        self,
        sequence_tensor: torch.Tensor,
        source_frames: Optional[List[Any]] = None,
        alpha: float = 0.58,
    ) -> GradCAMResult:
        """Run temporal Grad-CAM on a sequence tensor (1, T, C, H, W) or (T, C, H, W)."""
        if sequence_tensor.dim() == 4:
            sequence_tensor = sequence_tensor.unsqueeze(0)
        return self.generate(
            input_tensor=sequence_tensor,
            target_class_index=0,
            source_images=source_frames,
            alpha=alpha,
        )


__all__ = [
    "GradCAM",
    "GradCAMPlusPlus",
    "TemporalGradCAM",
    "GradCAMResult",
    "TopFrameInfo",
    "find_last_conv_layer",
]
