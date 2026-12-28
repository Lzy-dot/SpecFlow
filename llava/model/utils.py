from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig


def auto_upgrade(config):
    cfg = AutoConfig.from_pretrained(config)
    if 'llava' in config and 'llava' not in cfg.model_type:
        assert cfg.model_type == 'llama'
        print("You are using newer LLaVA code base, while the checkpoint of v0 is from older code base.")
        print("You must upgrade the checkpoint to the new code base (this can be done automatically).")
        confirm = input("Please confirm that you want to upgrade the checkpoint. [Y/N]")
        if confirm.lower() in ["y", "yes"]:
            print("Upgrading checkpoint...")
            assert len(cfg.architectures) == 1
            setattr(cfg.__class__, "model_type", "llava")
            cfg.architectures[0] = 'LlavaLlamaForCausalLM'
            cfg.save_pretrained(config)
            print("Checkpoint upgraded.")
        else:
            print("Checkpoint upgrade aborted.")
            exit(1)


def heat_flow_simple(
    attention: torch.Tensor,
    features: torch.Tensor,
    use_best_heads: bool = True,
    n_best: int = 16,
    k_neighbors: int = 25,
    diffusion_steps: int = 2,
    alpha: float = 0.7,
) -> torch.Tensor:
    """Compute token energy by diffusing CLS-attention over a kNN feature graph."""
    B, H, _, N_tokens = attention.shape
    device = attention.device
    if N_tokens == 0:
        return torch.empty((B, 0), device=device, dtype=torch.float32)

    energy_maps = []

    for b in range(B):
        cls_attn = torch.nan_to_num(
            attention[b, :, 0, :].float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        if use_best_heads:
            entropy = -(cls_attn * torch.log(cls_attn + 1e-8)).sum(dim=-1)
            _, best_heads = torch.topk(-entropy, k=min(n_best, H))
            seed = cls_attn[best_heads].mean(dim=0)
        else:
            seed = cls_attn.mean(dim=0)

        seed = seed / (seed.sum() + 1e-8)

        feat_norm = F.normalize(features[b].float(), p=2, dim=-1)
        sim = torch.matmul(feat_norm, feat_norm.T)

        k = min(k_neighbors, N_tokens)
        _, topk_i = torch.topk(sim, k=k, dim=-1)

        adj = torch.zeros((N_tokens, N_tokens), device=device, dtype=torch.bool)
        adj.scatter_(1, topk_i, True)

        adj_sym = adj | adj.T

        masked_logits = sim.masked_fill(~adj_sym, float("-inf"))

        P = F.softmax(masked_logits, dim=-1)
        P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)

        e = seed
        for _ in range(diffusion_steps):
            e = (1.0 - alpha) * seed + alpha * torch.matmul(P.T, e)
            e = e / (e.sum() + 1e-8)

        energy_maps.append(e)

    energy = torch.stack(energy_maps)
    return energy


def prune_tokens_with_quadtree(
    image_tokens: torch.Tensor,
    E_smooth: torch.Tensor,
    new_image_token_num: int,
    min_crop_size: int = 4,
    adaptive_threshold: float = 1e-4,
    use_coreset_sinks: bool = True,
    n_sinks: int = 2,
    image_attns=None,
    grid_shape=None,
) -> torch.Tensor:
    """Select visual tokens with quadtree allocation and optional coreset sinks."""
    B, N, D = image_tokens.shape
    device = image_tokens.device
    dtype = image_tokens.dtype
    energy_scores = torch.nan_to_num(E_smooth.float(), nan=0.0, posinf=1e6, neginf=-1e6)
    n_sinks = max(0, int(n_sinks))
    selection_budget = int(new_image_token_num)
    if use_coreset_sinks:
        selection_budget = max(0, selection_budget - n_sinks)
    selection_budget = min(selection_budget, N)

    if grid_shape is None:
        H = W = int(N ** 0.5)
        grid_shapes = [(H, W)] * B
    elif isinstance(grid_shape, tuple):
        grid_shapes = [grid_shape] * B
    else:
        if len(grid_shape) != B:
            raise ValueError(f"grid_shape must have length {B}, got {len(grid_shape)}")
        grid_shapes = grid_shape

    pruned_image_tokens_list = []

    for b in range(B):
        segments = normalize_grid_segments(grid_shapes[b], N)
        if segments:
            selected_indices = select_tokens_from_grid_segments(
                energy_scores[b],
                segments,
                selection_budget,
                min_crop_size,
                adaptive_threshold,
                device,
            )
        else:
            k = min(selection_budget, N)
            if k > 0:
                _, selected_indices = torch.topk(energy_scores[b], k=k)
            else:
                selected_indices = torch.empty(0, device=device, dtype=torch.long)

        current_num = len(selected_indices)
        if current_num < selection_budget:
            all_indices = torch.arange(N, device=device)
            mask = torch.ones(N, dtype=torch.bool, device=device)
            mask[selected_indices] = False
            remaining_indices = all_indices[mask]

            if len(remaining_indices) > 0:
                remaining_energies = energy_scores[b][remaining_indices]
                num_to_add = selection_budget - current_num
                _, top_indices = torch.topk(remaining_energies, min(num_to_add, len(remaining_indices)))
                additional_indices = remaining_indices[top_indices]
                selected_indices = torch.cat([selected_indices, additional_indices])
        elif current_num > selection_budget:
            token_energies = energy_scores[b][selected_indices]
            _, keep_indices = torch.topk(token_energies, selection_budget)
            selected_indices = selected_indices[keep_indices]

        # Preserve original 2D raster / multi-crop token order (Eq. 14).
        if selected_indices.numel() > 1:
            selected_indices, _ = torch.sort(selected_indices)
        selected_tokens = image_tokens[b][selected_indices]

        if use_coreset_sinks and n_sinks > 0:
            all_indices = torch.arange(N, device=device)
            pruned_mask = torch.ones(N, dtype=torch.bool, device=device)
            pruned_mask[selected_indices] = False
            pruned_indices = all_indices[pruned_mask]

            if len(pruned_indices) > 0:
                X_pruned = image_tokens[b][pruned_indices]
                X_pruned_fp32 = X_pruned.float()

                sink_mean_fp32 = X_pruned_fp32.mean(dim=0, keepdim=True)
                sinks = [sink_mean_fp32.to(dtype)]

                if n_sinks >= 2 and len(pruned_indices) > 1:
                    distances = torch.norm(X_pruned_fp32 - sink_mean_fp32, p=2, dim=-1)
                    farthest_idx = torch.argmax(distances)
                    sink_residual = X_pruned[farthest_idx:farthest_idx + 1]
                    sinks.append(sink_residual)

                if n_sinks >= 3 and len(pruned_indices) > 2:
                    pruned_energies = energy_scores[b][pruned_indices]
                    weights = F.softmax(pruned_energies, dim=0)
                    sink_weighted = (X_pruned_fp32 * weights.unsqueeze(-1)).sum(dim=0, keepdim=True).to(dtype)
                    sinks.append(sink_weighted)

                sinks_tensor = torch.cat(sinks[:n_sinks], dim=0)
                selected_tokens = torch.cat([selected_tokens, sinks_tensor], dim=0)

        current_num = selected_tokens.size(0)
        if current_num < new_image_token_num:
            padding = torch.zeros((new_image_token_num - current_num, D), device=device, dtype=selected_tokens.dtype)
            selected_tokens = torch.cat([selected_tokens, padding], dim=0)
        elif current_num > new_image_token_num:
            selected_tokens = selected_tokens[:new_image_token_num]

        pruned_image_tokens_list.append(selected_tokens)

    return torch.stack(pruned_image_tokens_list, dim=0).to(dtype)


def normalize_grid_segments(grid_spec, num_tokens: int):
    """Normalize grid metadata into [(start, end, H, W), ...]."""
    if grid_spec is None:
        return []

    if isinstance(grid_spec, tuple) and len(grid_spec) == 2:
        H, W = int(grid_spec[0]), int(grid_spec[1])
        return [(0, num_tokens, H, W)] if H * W == num_tokens else []

    segments = []
    cursor = 0
    for item in grid_spec:
        if len(item) == 2:
            H, W = int(item[0]), int(item[1])
            start, end = cursor, cursor + H * W
            cursor = end
        elif len(item) == 4:
            start, end, H, W = map(int, item)
        else:
            raise ValueError(f"Invalid grid segment: {item}")

        if start < 0 or end > num_tokens or start >= end:
            raise ValueError(f"Invalid grid segment bounds: {item}")
        if H <= 0 or W <= 0 or (end - start) != H * W:
            raise ValueError(f"Grid segment length mismatch: {item}")
        segments.append((start, end, H, W))

    return segments


def select_tokens_from_grid_segments(
    energy: torch.Tensor,
    segments,
    total_quota: int,
    min_crop_size: int,
    adaptive_threshold: float,
    device,
):
    region_infos = []
    region_weights = []
    region_sizes = []

    for start, end, H, W in segments:
        E_grid = energy[start:end].view(H, W)
        crops = quadtree_split(E_grid, min_crop_size, adaptive_threshold)
        for crop in crops:
            y_start, y_end, x_start, x_end = crop
            E_crop = E_grid[y_start:y_end, x_start:x_end]
            crop_energy = torch.nan_to_num(E_crop.float(), nan=0.0, posinf=1e6, neginf=0.0)
            region_infos.append((start, E_grid, crop))
            region_weights.append(max(float(crop_energy.sum().item()), 0.0))
            region_sizes.append(E_crop.numel())

    quotas = allocate_capacity_quota(region_weights, region_sizes, total_quota)
    selected_indices = []
    for (offset, E_grid, crop), quota in zip(region_infos, quotas):
        if quota > 0:
            selected_indices.extend(offset + idx for idx in select_top_tokens_in_crop(E_grid, crop, quota))

    return torch.tensor(selected_indices, device=device, dtype=torch.long)


def quadtree_split(E_grid: torch.Tensor,
                   min_size: int,
                   threshold: float) -> List[Tuple[int, int, int, int]]:
    """Recursively split a token-energy grid into quadtree crops."""
    H, W = E_grid.shape
    crops = []

    def should_split(E_crop):
        crop_h, crop_w = E_crop.shape
        if crop_h < 2 * min_size or crop_w < 2 * min_size:
            return False
        return E_crop.float().std(unbiased=False) > threshold

    def split_recursive(y_start, y_end, x_start, x_end):
        h = y_end - y_start
        w = x_end - x_start

        if h < 2 * min_size or w < 2 * min_size:
            crops.append((y_start, y_end, x_start, x_end))
            return

        E_crop = E_grid[y_start:y_end, x_start:x_end]

        if not should_split(E_crop):
            crops.append((y_start, y_end, x_start, x_end))
            return

        mid_y = y_start + h // 2
        mid_x = x_start + w // 2

        split_recursive(y_start, mid_y, x_start, mid_x)
        split_recursive(y_start, mid_y, mid_x, x_end)
        split_recursive(mid_y, y_end, x_start, mid_x)
        split_recursive(mid_y, y_end, mid_x, x_end)

    split_recursive(0, H, 0, W)
    return crops


def allocate_capacity_quota(weights: List[float],
                            capacities: List[int],
                            total_quota: int) -> List[int]:
    """Allocate quota by non-negative weights without exceeding capacities."""
    if len(capacities) == 0:
        return []

    total_quota = max(0, int(total_quota))
    total_quota = min(total_quota, sum(capacities))
    weights = [max(float(weight), 0.0) for weight in weights]
    total_energy = sum(weights)
    weights = weights if total_energy > 0 else capacities
    total_weight = sum(weights)
    if total_weight <= 0 or total_quota == 0:
        quotas = [0] * len(capacities)
    else:
        quotas = []
        allocated = 0
        for i, weight in enumerate(weights):
            quota = int(total_quota * (weight / total_weight))
            quota = min(quota, capacities[i])
            quotas.append(quota)
            allocated += quota

        remaining = total_quota - allocated
        ranked_indices = sorted(
            range(len(weights)),
            key=lambda i: (weights[i], capacities[i]),
            reverse=True,
        )
        while remaining > 0:
            progressed = False
            for idx in ranked_indices:
                if remaining == 0:
                    break
                if quotas[idx] < capacities[idx]:
                    quotas[idx] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    assert sum(quotas) == total_quota
    return quotas


def select_top_tokens_in_crop(E_grid: torch.Tensor,
                              crop: Tuple[int, int, int, int],
                              quota: int) -> List[int]:
    """Select the highest-energy tokens inside one crop."""
    y_start, y_end, x_start, x_end = crop
    E_crop = E_grid[y_start:y_end, x_start:x_end]
    H, W = E_grid.shape

    E_flat = E_crop.flatten()
    if quota >= E_flat.numel():
        local_indices = torch.arange(E_flat.numel())
    else:
        _, local_indices = torch.topk(E_flat, quota)

    global_indices = []
    for local_idx in local_indices:
        local_y = local_idx // (x_end - x_start)
        local_x = local_idx % (x_end - x_start)
        global_y = y_start + local_y
        global_x = x_start + local_x
        global_idx = global_y * W + global_x
        global_indices.append(global_idx.item())

    return global_indices
