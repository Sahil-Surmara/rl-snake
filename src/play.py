from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame
import torch
import torch.nn.functional as F

from baselines import (
    BFSPolicy,
    GreedySafePolicy,
    HamiltonianPolicy,
    RandomPolicy,
)
from dqn_agent import DoubleDQNAgent
from hybrid_ppo import HybridVisionMazePolicy, load_hybrid_checkpoint
from ppo_cnn import (
    SharpVisionCNNPolicy,
    get_action_mask,
    get_egocentric_grid_obs,
    load_ppo_checkpoint,
    select_device,
)
from snake_env import (
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_STRAIGHT,
    EAST,
    NORTH,
    SOUTH,
    WEST,
    SnakeEnv,
)

# Layout constants (imported by extra_policies.py)
BOARD_PX = 600
PANEL_W = 600
HUD_H = 62
WIN_W = BOARD_PX + PANEL_W
WIN_H = BOARD_PX + HUD_H

# Colors (imported by extra_policies.py)
BG_DARK = (16, 18, 26)
PANEL_BG = (22, 26, 36)
GRID_BG = (19, 22, 31)
GRID_LINE = (32, 37, 52)
TEXT_MAIN = (235, 240, 248)
TEXT_MUTED = (148, 158, 178)
ACCENT_GREEN = (56, 211, 128)
ACCENT_RED = (239, 83, 80)
ACCENT_AMBER = (255, 193, 7)
ACCENT_BLUE = (79, 156, 249)
ACCENT_CYAN = (64, 224, 240)
APPLE_RED = (235, 68, 78)

DEFAULT_CKPTS = {
    "basic": Path("runs/dqn_10feat_v1/best_model.pth"),
    "spatial": Path("runs/dqn_spatial_v1/best_model.pth"),
    "maze": Path("runs/dueling_maze_v1/best_model.pth"),
    "cnn_v1": Path("runs/cnn_ppo_v1/best_model.pth"),
    "cnn_v2": Path("runs/cnn_ppo_v2/best_model.pth"),
    "cnn_v2_2": Path("runs/cnn_ppo_v2_2/best_model.pth"),
    "hybrid": Path("runs/hybrid_ppo_v1/best_model.pth"),
}

INPUT_LABELS_10 = [
    "Danger Left",
    "Danger Ahead",
    "Danger Right",
    "Wall Dist Left",
    "Wall Dist Ahead",
    "Wall Dist Right",
    "Food Ahead/Back",
    "Food Right/Left",
    "Body Length %",
    "Hunger Level",
]

INPUT_LABELS_19 = INPUT_LABELS_10 + [
    "Fits Body Left",
    "Fits Body Ahead",
    "Fits Body Right",
    "Free Space Left",
    "Free Space Ahead",
    "Free Space Right",
    "Tail Safe Left",
    "Tail Safe Ahead",
    "Tail Safe Right",
]

INPUT_LABELS_25 = INPUT_LABELS_19 + [
    "Food Path Left",
    "Food Path Ahead",
    "Food Path Right",
    "Tail Path Left",
    "Tail Path Ahead",
    "Tail Path Right",
]


def load_dqn(ckpt_path: Path) -> Tuple[DoubleDQNAgent, str, int, str]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    extra = payload.get("extra", {})

    state_dim = int(cfg["state_dim"])
    hidden_dim = int(cfg["hidden_dim"])
    arch = str(cfg.get("arch", extra.get("arch", "mlp")))
    trained_grid = int(extra.get("grid_size", 12))
    feature_mode = str(
        extra.get(
            "feature_mode",
            "maze" if state_dim == 25 else ("spatial" if state_dim == 19 else "basic"),
        )
    )

    agent = DoubleDQNAgent(
        state_dim=state_dim,
        action_dim=int(cfg["action_dim"]),
        hidden_dim=hidden_dim,
        arch=arch,
        device="cpu",
    )
    agent.online_net.load_state_dict(payload["online_state_dict"])
    agent.target_net.load_state_dict(payload["target_state_dict"])
    agent.online_net.eval()
    return agent, feature_mode, trained_grid, arch


def detect_checkpoint_kind(ckpt_path: Path) -> str:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "online_state_dict" in payload:
        return "dqn"
    mtype = str(payload.get("config", {}).get("model_type", ""))
    if mtype == "hybrid_vision_maze_ppo":
        return "hybrid"
    return "cnn"


def extract_graph_meta(agent: DoubleDQNAgent, k: int = 16) -> Dict[str, np.ndarray]:
    """Extracts weights and selects top-k influential hidden nodes for graph view."""
    w1 = agent.online_net.fc1.weight.detach().cpu().numpy()
    w2 = agent.online_net.fc2.weight.detach().cpu().numpy()
    w3 = agent.online_net.out.weight.detach().cpu().numpy()

    k2 = min(k, w2.shape[0])
    h2_importance = np.linalg.norm(w3, axis=0)
    h2_idx = np.sort(np.argsort(h2_importance)[-k2:])

    k1 = min(k, w1.shape[0])
    h1_importance = np.linalg.norm(w2[h2_idx, :], axis=0)
    h1_idx = np.sort(np.argsort(h1_importance)[-k1:])

    return {"w1": w1, "w2": w2, "w3": w3, "h1_idx": h1_idx, "h2_idx": h2_idx}


def inspect_dqn(
    agent: DoubleDQNAgent, state: np.ndarray
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    with torch.no_grad():
        x = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        h1 = F.leaky_relu(agent.online_net.fc1(x), 0.01)
        h2 = F.leaky_relu(agent.online_net.fc2(h1), 0.01)
        q = agent.online_net(x)

    q_np = q[0].cpu().numpy()
    action = int(np.argmax(q_np))
    return action, h1[0].cpu().numpy(), h2[0].cpu().numpy(), q_np


@torch.no_grad()
def inspect_ppo(
    model: torch.nn.Module,
    env: SnakeEnv,
    state: np.ndarray,
    is_hybrid: bool,
    device: torch.device,
) -> Tuple[int, np.ndarray, np.ndarray, float, np.ndarray]:
    grid = get_egocentric_grid_obs(env)
    mask = get_action_mask(env)
    gt = torch.as_tensor(grid, dtype=torch.float32, device=device).unsqueeze(0)
    mt = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)

    if is_hybrid:
        vt = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        logits, val = model(gt, vt, action_mask=mt)
    else:
        logits, val = model(gt, action_mask=mt)

    probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
    action = int(logits.argmax(dim=-1).item())
    return action, probs, mask, float(val[0].item()), grid


def desired_dir_to_relative_action(
    current_dir: Tuple[int, int], desired_dir: Optional[Tuple[int, int]]
) -> int:
    if desired_dir is None:
        return ACTION_STRAIGHT
    for act in (ACTION_LEFT, ACTION_STRAIGHT, ACTION_RIGHT):
        if SnakeEnv._turn(current_dir, act) == desired_dir:
            return act
    return ACTION_STRAIGHT


def _board_geometry(grid_size: int) -> Tuple[int, int, int, int]:
    cell_px = BOARD_PX // grid_size
    draw_px = cell_px * grid_size
    ox = (BOARD_PX - draw_px) // 2
    oy = HUD_H + (BOARD_PX - draw_px) // 2
    return cell_px, draw_px, ox, oy


def draw_crash_marker(
    surface: pygame.Surface,
    grid_size: int,
    head_cell: Tuple[int, int],
    attempted_cell: Tuple[int, int],
) -> None:
    cell_px, draw_px, ox, oy = _board_geometry(grid_size)
    hx, hy = head_cell
    ax, ay = attempted_cell

    h_cx = ox + hx * cell_px + cell_px // 2
    h_cy = oy + hy * cell_px + cell_px // 2
    x_pad = max(4, cell_px // 5)

    if 0 <= ax < grid_size and 0 <= ay < grid_size:
        a_x0 = ox + ax * cell_px
        a_y0 = oy + ay * cell_px
        a_cx = a_x0 + cell_px // 2
        a_cy = a_y0 + cell_px // 2

        rect = pygame.Rect(a_x0 + 1, a_y0 + 1, cell_px - 2, cell_px - 2)
        pygame.draw.rect(surface, ACCENT_RED, rect, width=3, border_radius=5)

        pygame.draw.line(
            surface, ACCENT_RED, (a_x0 + x_pad, a_y0 + x_pad), (a_x0 + cell_px - x_pad, a_y0 + cell_px - x_pad), 3
        )
        pygame.draw.line(
            surface, ACCENT_RED, (a_x0 + cell_px - x_pad, a_y0 + x_pad), (a_x0 + x_pad, a_y0 + cell_px - x_pad), 3
        )
        pygame.draw.line(surface, ACCENT_AMBER, (h_cx, h_cy), (a_cx, a_cy), 3)
    else:
        h_x0 = ox + hx * cell_px
        h_y0 = oy + hy * cell_px
        if ax < 0:
            pygame.draw.line(surface, ACCENT_RED, (ox + 2, h_y0), (ox + 2, h_y0 + cell_px), 6)
        elif ax >= grid_size:
            pygame.draw.line(surface, ACCENT_RED, (ox + draw_px - 2, h_y0), (ox + draw_px - 2, h_y0 + cell_px), 6)
        elif ay < 0:
            pygame.draw.line(surface, ACCENT_RED, (h_x0, oy + 2), (h_x0 + cell_px, oy + 2), 6)
        elif ay >= grid_size:
            pygame.draw.line(surface, ACCENT_RED, (h_x0, oy + draw_px - 2), (h_x0 + cell_px, oy + draw_px - 2), 6)

        pygame.draw.line(
            surface, ACCENT_RED, (h_x0 + x_pad, h_y0 + x_pad), (h_x0 + cell_px - x_pad, h_y0 + cell_px - x_pad), 3
        )
        pygame.draw.line(
            surface, ACCENT_RED, (h_x0 + cell_px - x_pad, h_y0 + x_pad), (h_x0 + x_pad, h_y0 + cell_px - x_pad), 3
        )


def draw_game_over_banner(
    surface: pygame.Surface,
    reason: str,
    score: int,
    max_score: int,
    fonts: Dict[str, pygame.font.Font],
) -> None:
    banner_h = 74
    overlay = pygame.Surface((BOARD_PX, banner_h), pygame.SRCALPHA)
    overlay.fill((12, 14, 22, 225))
    y_top = HUD_H + BOARD_PX - banner_h
    surface.blit(overlay, (0, y_top))

    accent = ACCENT_GREEN if reason == "win" else ACCENT_RED
    pygame.draw.line(surface, accent, (0, y_top), (BOARD_PX, y_top), 3)

    line1 = fonts["title"].render(
        f"GAME OVER ({reason.upper()})   |   Final Score: {score} / {max_score}",
        True,
        accent,
    )
    line2 = fonts["small"].render(
        "R: Replay Seed   |   N: Next / Close   |   P: Shot   |   ESC: Quit",
        True,
        TEXT_MAIN,
    )
    surface.blit(line1, ((BOARD_PX - line1.get_width()) // 2, y_top + 14))
    surface.blit(line2, ((BOARD_PX - line2.get_width()) // 2, y_top + 44))


def draw_board(
    surface: pygame.Surface,
    env: SnakeEnv,
    crash_info: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
) -> None:
    g = env.grid_size
    cell_px, draw_px, ox, oy = _board_geometry(g)

    pygame.draw.rect(surface, BG_DARK, (0, HUD_H, BOARD_PX, BOARD_PX))
    pygame.draw.rect(surface, GRID_BG, (ox, oy, draw_px, draw_px))

    for i in range(g + 1):
        px = ox + i * cell_px
        py = oy + i * cell_px
        pygame.draw.line(surface, GRID_LINE, (px, oy), (px, oy + draw_px), 1)
        pygame.draw.line(surface, GRID_LINE, (ox, py), (ox + draw_px, py), 1)

    if env.food is not None:
        fx, fy = env.food
        cx = ox + fx * cell_px + cell_px // 2
        cy = oy + fy * cell_px + cell_px // 2
        radius = max(4, cell_px // 2 - max(2, cell_px // 8))
        pygame.draw.circle(surface, APPLE_RED, (cx, cy), radius)
        shine_off = max(2, radius // 3)
        pygame.draw.circle(surface, (255, 165, 165), (cx - shine_off, cy - shine_off), max(2, radius // 4))

    snake_list = list(env.snake)
    n = len(snake_list)
    head_pad = max(1, cell_px // 16)
    body_pad = max(2, cell_px // 12)
    eye_r = max(2, cell_px // 12)
    head_rad = max(3, cell_px // 6)
    body_rad = max(2, cell_px // 9)

    for idx in range(n - 1, -1, -1):
        x, y = snake_list[idx]
        t = 1.0 - (idx / max(1, n - 1))
        if idx == 0:
            color = (72, 232, 145)
        elif idx == n - 1:
            color = (42, 125, 155)
        else:
            color = (int(24 + 34 * t), int(115 + 95 * t), int(105 + 35 * t))

        pad = head_pad if idx == 0 else body_pad
        rect = pygame.Rect(
            ox + x * cell_px + pad,
            oy + y * cell_px + pad,
            cell_px - 2 * pad,
            cell_px - 2 * pad,
        )
        pygame.draw.rect(surface, color, rect, border_radius=head_rad if idx == 0 else body_rad)

        if idx == 0:
            dx, dy = env.direction
            cx = ox + x * cell_px + cell_px // 2
            cy = oy + y * cell_px + cell_px // 2
            fwd_off = max(2, cell_px // 5)
            side_off = max(2, cell_px // 5)
            eye1 = (cx + dx * fwd_off - dy * side_off, cy + dy * fwd_off + dx * side_off)
            eye2 = (cx + dx * fwd_off + dy * side_off, cy + dy * fwd_off - dx * side_off)
            pygame.draw.circle(surface, (14, 18, 24), eye1, eye_r)
            pygame.draw.circle(surface, (14, 18, 24), eye2, eye_r)

    if crash_info is not None:
        draw_crash_marker(surface, g, crash_info[0], crash_info[1])


def draw_hud(
    surface: pygame.Surface,
    env: SnakeEnv,
    title: str,
    seed: int,
    fps: int,
    paused: bool,
    view_mode: str,
    is_dqn: bool,
    fonts: Dict[str, pygame.font.Font],
) -> None:
    pygame.draw.rect(surface, (12, 14, 21), (0, 0, WIN_W, HUD_H))
    pygame.draw.line(surface, (42, 48, 66), (0, HUD_H - 1), (WIN_W, HUD_H - 1), 1)

    max_score = env.num_cells - 3
    left_txt = fonts["title"].render(
        f"{title} ({env.grid_size}x{env.grid_size})   |   Seed {seed}   |   "
        f"Score: {env.score}/{max_score}   |   Len: {len(env.snake)}/{env.num_cells}",
        True,
        TEXT_MAIN,
    )
    surface.blit(left_txt, (16, 8))

    status_label = "PAUSED" if paused else f"{fps} FPS"
    status_color = ACCENT_AMBER if paused else ACCENT_GREEN
    if is_dqn:
        status_label = f"VIEW: {view_mode.upper()}   |   {status_label}"
    right_txt = fonts["label"].render(status_label, True, status_color)
    surface.blit(right_txt, (WIN_W - right_txt.get_width() - 16, 10))

    toggle_hint = "V: Toggle NN View   |   " if is_dqn else ""
    controls_txt = fonts["tiny"].render(
        f"Space: Pause   |   +/-: Speed   |   {toggle_hint}P: Screenshot   |   R: Replay   |   N: Next   |   ESC: Quit",
        True,
        TEXT_MUTED,
    )
    surface.blit(controls_txt, (16, 36))


def _activation_color(val: float) -> Tuple[int, int, int]:
    if val <= 0.0:
        return (28, 32, 46)
    intensity = min(1.0, val / 1.5)
    return (
        int(35 + 45 * intensity),
        int(95 + 155 * intensity),
        int(130 + 115 * intensity),
    )


def draw_activation_grid(
    surface: pygame.Surface,
    activations: np.ndarray,
    x0: int,
    y0: int,
    label: str,
    fonts: Dict[str, pygame.font.Font],
) -> int:
    active_cnt = int((activations > 0.0).sum())
    header = fonts["label"].render(
        f"{label}  ({active_cnt}/{len(activations)} active)", True, TEXT_MAIN
    )
    surface.blit(header, (x0, y0))
    y_grid = y0 + 18

    cols = 16
    box_w = 30
    box_h = 9 if len(activations) > 128 else 11
    gap_x = 5
    gap_y = 2 if len(activations) > 128 else 3
    for i, val in enumerate(activations):
        r = i // cols
        c = i % cols
        rect = pygame.Rect(
            x0 + c * (box_w + gap_x), y_grid + r * (box_h + gap_y), box_w, box_h
        )
        pygame.draw.rect(surface, _activation_color(float(val)), rect, border_radius=2)

    rows = (len(activations) + cols - 1) // cols
    return y_grid + rows * (box_h + gap_y) + 6


def _draw_weighted_edges(
    surface: pygame.Surface,
    src_pos: List[Tuple[int, int]],
    dst_pos: List[Tuple[int, int]],
    src_vals: np.ndarray,
    weights: np.ndarray,
    max_edges: int,
) -> None:
    signals = weights * src_vals[np.newaxis, :]
    flat_abs = np.abs(signals).ravel()
    if flat_abs.size == 0:
        return

    max_sig = float(flat_abs.max())
    if max_sig < 1e-6:
        return

    k = min(max_edges, flat_abs.size)
    top_flat_idx = np.argpartition(flat_abs, -k)[-k:]
    top_flat_idx = top_flat_idx[np.argsort(flat_abs[top_flat_idx])]

    n_src = len(src_pos)
    for flat_i in top_flat_idx:
        j = int(flat_i // n_src)
        i = int(flat_i % n_src)
        sig = float(signals[j, i])
        strength = min(1.0, abs(sig) / max_sig)
        if strength < 0.08:
            continue

        if sig >= 0.0:
            color = (
                int(24 + 38 * strength),
                int(65 + 165 * strength),
                int(80 + 125 * strength),
            )
        else:
            color = (
                int(85 + 155 * strength),
                int(32 + 48 * strength),
                int(42 + 38 * strength),
            )

        width = 2 if strength > 0.6 else 1
        pygame.draw.line(surface, color, src_pos[i], dst_pos[j], width)


def draw_network_graph(
    surface: pygame.Surface,
    state: np.ndarray,
    brain_data: Tuple[int, np.ndarray, np.ndarray, np.ndarray],
    graph_meta: Dict[str, np.ndarray],
    x0: int,
    y0: int,
    fonts: Dict[str, pygame.font.Font],
) -> None:
    chosen_action, h1, h2, q_vals = brain_data
    h1_idx = graph_meta["h1_idx"]
    h2_idx = graph_meta["h2_idx"]
    w1 = graph_meta["w1"][h1_idx, :]
    w2 = graph_meta["w2"][np.ix_(h2_idx, h1_idx)]
    w3 = graph_meta["w3"][:, h2_idx]

    h1_sub = h1[h1_idx]
    h2_sub = h2[h2_idx]

    n_in = len(state)
    n_h1 = len(h1_sub)
    n_h2 = len(h2_sub)

    title = fonts["label"].render(
        f"Live Neural Network ({n_in} -> {len(h1)} -> {len(h2)} -> 3)   [Press V for Heatmap]",
        True,
        TEXT_MAIN,
    )
    surface.blit(title, (x0, y0))

    y_col_hdr = y0 + 20
    y_top = y0 + 38
    y_bot = WIN_H - 58

    x_in = x0 + 174
    x_h1 = x0 + 292
    x_h2 = x0 + 402
    x_out = x0 + 482

    for cx, txt in (
        (x_in - 55, f"Inputs ({n_in} Sensors)"),
        (x_h1, f"Hidden 1 ({n_h1}/{len(h1)})"),
        (x_h2, f"Hidden 2 ({n_h2}/{len(h2)})"),
        (x_out + 24, "Action Q-Values"),
    ):
        surf = fonts["tiny"].render(txt, True, TEXT_MUTED)
        surface.blit(surf, (cx - surf.get_width() // 2, y_col_hdr))

    def col_positions(x: int, count: int, top: int, bot: int) -> List[Tuple[int, int]]:
        if count == 1:
            return [(x, (top + bot) // 2)]
        step = (bot - top) / float(count - 1)
        return [(x, int(round(top + i * step))) for i in range(count)]

    in_pos = col_positions(x_in, n_in, y_top, y_bot)
    h1_pos = col_positions(x_h1, n_h1, y_top + 10, y_bot - 10)
    h2_pos = col_positions(x_h2, n_h2, y_top + 10, y_bot - 10)
    out_pos = col_positions(x_out, 3, y_top + 110, y_bot - 110)

    _draw_weighted_edges(surface, in_pos, h1_pos, state, w1, max_edges=55)
    _draw_weighted_edges(surface, h1_pos, h2_pos, h1_sub, w2, max_edges=55)
    _draw_weighted_edges(surface, h2_pos, out_pos, h2_sub, w3, max_edges=28)

    if n_in == 25:
        in_labels = INPUT_LABELS_25
    elif n_in == 19:
        in_labels = INPUT_LABELS_19
    else:
        in_labels = INPUT_LABELS_10

    node_r = 5 if n_in > 19 else 6
    for i, (px, py) in enumerate(in_pos):
        v = float(state[i])
        if i < 3 and v > 0.5:
            col = ACCENT_RED
            txt_col = ACCENT_RED
        elif v > 0.0:
            intensity = min(1.0, v)
            col = (int(40 + 35 * intensity), int(120 + 115 * intensity), int(110 + 95 * intensity))
            txt_col = TEXT_MAIN if i >= 10 else TEXT_MUTED
        elif v < 0.0:
            intensity = min(1.0, abs(v))
            col = (int(120 + 120 * intensity), int(50 + 30 * intensity), int(55 + 30 * intensity))
            txt_col = TEXT_MUTED
        else:
            col = (34, 40, 56)
            txt_col = TEXT_MUTED

        pygame.draw.circle(surface, col, (px, py), node_r)
        pygame.draw.circle(surface, (110, 125, 155), (px, py), node_r, 1)

        lbl_name = in_labels[i] if i < len(in_labels) else f"Input {i}"
        val_str = (
            f"{int(round(v))}"
            if (i < 3 or 16 <= i <= 18)
            else (f"{v:+.2f}" if (6 <= i <= 7) else f"{v:.2f}")
        )
        full_lbl = f"{lbl_name:<16} {val_str:>5}"
        lbl = fonts["tiny"].render(full_lbl, True, txt_col)
        surface.blit(lbl, (px - 10 - lbl.get_width(), py - lbl.get_height() // 2))

    for pos_list, vals in ((h1_pos, h1_sub), (h2_pos, h2_sub)):
        for (px, py), v in zip(pos_list, vals):
            col = _activation_color(float(v))
            pygame.draw.circle(surface, col, (px, py), 7)
            ring = ACCENT_CYAN if float(v) > 0.5 else (82, 95, 122)
            pygame.draw.circle(surface, ring, (px, py), 7, 1)

    out_names = ("LEFT", "STRAIGHT", "RIGHT")
    for idx, (px, py) in enumerate(out_pos):
        is_best = idx == chosen_action
        qv = float(q_vals[idx])
        fill = ACCENT_GREEN if is_best else (42, 52, 74)
        border = (225, 255, 238) if is_best else (120, 138, 172)

        pygame.draw.circle(surface, fill, (px, py), 13)
        pygame.draw.circle(surface, border, (px, py), 13, 2)

        name_col = ACCENT_GREEN if is_best else TEXT_MAIN
        t1 = fonts["tiny"].render(out_names[idx], True, name_col)
        t2 = fonts["tiny"].render(f"{qv:+.2f}", True, name_col)
        surface.blit(t1, (px + 18, py - 12))
        surface.blit(t2, (px + 18, py + 2))

    legend = fonts["tiny"].render(
        "Cyan/Green = pushes action UP (+)  |  Red = pushes DOWN (-)  |  Green node = chosen turn",
        True,
        TEXT_MUTED,
    )
    surface.blit(legend, (x0, WIN_H - 44))


def draw_ppo_panel(
    surface: pygame.Surface,
    state: np.ndarray,
    ppo_data: Tuple[int, np.ndarray, np.ndarray, float, np.ndarray],
    is_hybrid: bool,
    model_desc: str,
    x0: int,
    y0: int,
    bar_w: int,
    fonts: Dict[str, pygame.font.Font],
) -> None:
    chosen_action, probs, mask, value_est, grid = ppo_data
    y = y0

    surface.blit(fonts["label"].render(f"Architecture: {model_desc}", True, ACCENT_CYAN), (x0, y))
    y += 22

    # 1. Masked Action Probabilities
    surface.blit(fonts["label"].render("Actor Policy — Masked Action Probabilities", True, TEXT_MAIN), (x0, y))
    y += 20

    action_names = ("LEFT", "STRAIGHT", "RIGHT")
    for idx, name in enumerate(action_names):
        p = float(probs[idx])
        allowed = bool(mask[idx])
        is_best = idx == chosen_action

        if not allowed:
            lbl_str = f"{name:<8} BLOCKED"
            lbl_col = ACCENT_RED
        else:
            lbl_str = f"{name:<8} {p * 100:5.1f}%"
            lbl_col = ACCENT_GREEN if is_best else TEXT_MUTED

        surface.blit(fonts["small"].render(lbl_str, True, lbl_col), (x0, y))
        bx = x0 + 145
        bw = bar_w - 145
        pygame.draw.rect(surface, (34, 39, 54), (bx, y + 2, bw, 13), border_radius=4)
        if allowed and p > 0.005:
            col = ACCENT_GREEN if is_best else ACCENT_BLUE
            pygame.draw.rect(surface, col, (bx, y + 2, max(4, int(bw * p)), 13), border_radius=4)
        y += 22

    y += 6

    # 2. Critic Value V(s)
    v_col = ACCENT_GREEN if value_est >= 0 else ACCENT_RED
    surface.blit(
        fonts["label"].render(f"Critic State Value V(s): {value_est:+.3f}  (expected future return)", True, v_col),
        (x0, y),
    )
    y += 26

    # 3. Egocentric 4-Channel CNN Input View (always rotated so snake faces UP)
    surface.blit(
        fonts["label"].render("CNN Vision Input (Rotated Egocentric — Snake Always Faces UP)", True, TEXT_MAIN),
        (x0, y),
    )
    y += 20

    g = grid.shape[1]
    mini_px = 204 if is_hybrid else 264
    cell = max(4, mini_px // g)
    draw_sz = cell * g
    gx0 = x0
    gy0 = y

    pygame.draw.rect(surface, GRID_BG, (gx0, gy0, draw_sz, draw_sz))
    for r in range(g):
        for c in range(g):
            cx = gx0 + c * cell
            cy = gy0 + r * cell
            if grid[0, r, c] > 0.5:
                col = (72, 232, 145)
            elif grid[2, r, c] > 0.5:
                col = APPLE_RED
            elif grid[1, r, c] > 0.0:
                b = float(grid[1, r, c])
                col = (int(20 + 30 * b), int(75 + 135 * b), int(105 + 80 * b))
            else:
                col = (24, 28, 40)
            pygame.draw.rect(surface, col, (cx + 1, cy + 1, cell - 2, cell - 2), border_radius=2)

    pygame.draw.rect(surface, (62, 74, 102), (gx0, gy0, draw_sz, draw_sz), 1)

    # Channel legend beside the egocentric grid
    lx = gx0 + draw_sz + 18
    ly = gy0 + 4
    legend_rows = [
        ("Ch 0: Head (Green)", (72, 232, 145)),
        ("Ch 1: Body Gradient", ACCENT_CYAN),
        ("      (bright=neck, dim=tail)", TEXT_MUTED),
        ("Ch 2: Apple (Red)", APPLE_RED),
        (f"Ch 3: Hunger ({grid[3, 0, 0]:.2f})", ACCENT_AMBER),
        ("", TEXT_MUTED),
        ("Action Mask:", TEXT_MAIN),
        (
            f"  L:{'OK' if mask[0] else 'X'}  S:{'OK' if mask[1] else 'X'}  R:{'OK' if mask[2] else 'X'}",
            ACCENT_GREEN,
        ),
    ]
    for txt, col in legend_rows:
        surface.blit(fonts["tiny"].render(txt, True, col), (lx, ly))
        ly += 19

    y = gy0 + draw_sz + 14

    # 4. Hybrid Branch 2 Sensor Readout
    if is_hybrid and len(state) >= 25:
        surface.blit(
            fonts["label"].render("Branch 2 — Live Maze-Spatial Sensors (25 Inputs)", True, ACCENT_GREEN),
            (x0, y),
        )
        y += 20
        lines = [
            f"Fits Body (L/S/R): {state[10]:.2f} / {state[11]:.2f} / {state[12]:.2f}   |   Tail Safe (L/S/R): {int(state[16])} / {int(state[17])} / {int(state[18])}",
            f"Food Maze Path   : {state[19]:.2f} / {state[20]:.2f} / {state[21]:.2f}   |   Free Space: {state[13]:.2f} / {state[14]:.2f} / {state[15]:.2f}",
            f"Tail Maze Path   : {state[22]:.2f} / {state[23]:.2f} / {state[24]:.2f}   |   Body Fill : {state[8]*100:.1f}%",
        ]
        for ln in lines:
            surface.blit(fonts["tiny"].render(ln, True, TEXT_MAIN), (x0, y))
            y += 17


def draw_panel(
    surface: pygame.Surface,
    env: SnakeEnv,
    agent_kind: str,
    state: np.ndarray,
    brain_data: Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    ppo_data: Optional[Tuple[int, np.ndarray, np.ndarray, float, np.ndarray]],
    is_hybrid: bool,
    model_desc: str,
    graph_meta: Optional[Dict[str, np.ndarray]],
    view_mode: str,
    fonts: Dict[str, pygame.font.Font],
    last_msg: str,
) -> None:
    panel_rect = pygame.Rect(BOARD_PX, HUD_H, PANEL_W, BOARD_PX)
    pygame.draw.rect(surface, PANEL_BG, panel_rect)
    pygame.draw.line(surface, (42, 48, 66), (BOARD_PX, HUD_H), (BOARD_PX, WIN_H), 1)

    x0 = BOARD_PX + 18
    bar_w = PANEL_W - 36
    y = HUD_H + 12

    t_lim = env.starvation_limit()
    if env.starvation_enabled:
        hunger_frac = min(1.0, env.steps_since_food / float(t_lim))
        h_label = (
            f"Hunger Timer: {env.steps_since_food} / {t_lim} steps  "
            f"[max({env.starvation_min}, {env.starvation_multiplier}x free)]  (Step {env.total_steps})"
        )
        h_color = ACCENT_GREEN if hunger_frac < 0.6 else (ACCENT_AMBER if hunger_frac < 0.85 else ACCENT_RED)
    else:
        hunger_frac = 0.0
        h_label = f"Starvation: DISABLED  |  Steps since food: {env.steps_since_food}  (Total step {env.total_steps})"
        h_color = ACCENT_BLUE

    surface.blit(fonts["small"].render(h_label, True, TEXT_MAIN), (x0, y))
    y += 19
    pygame.draw.rect(surface, (36, 42, 58), (x0, y, bar_w, 10), border_radius=4)
    if hunger_frac > 0.0:
        pygame.draw.rect(surface, h_color, (x0, y, int(bar_w * hunger_frac), 10), border_radius=4)
    y += 18

    if ppo_data is not None:
        draw_ppo_panel(surface, state, ppo_data, is_hybrid, model_desc, x0, y, bar_w, fonts)
    elif brain_data is not None:
        if view_mode == "graph" and graph_meta is not None:
            draw_network_graph(surface, state, brain_data, graph_meta, x0, y, fonts)
        else:
            chosen_action, h1, h2, q_vals = brain_data
            q_title = fonts["label"].render(
                "Output Layer — Q-Values  [Press V for Labeled Network Graph]", True, TEXT_MAIN
            )
            surface.blit(q_title, (x0, y))
            y += 20

            action_names = ("LEFT", "STRAIGHT", "RIGHT")
            q_min = float(np.min(q_vals))
            q_max = float(np.max(q_vals))
            span = max(0.25, q_max - q_min)

            for idx, name in enumerate(action_names):
                qv = float(q_vals[idx])
                is_best = idx == chosen_action
                lbl_color = ACCENT_GREEN if is_best else TEXT_MUTED
                lbl = fonts["small"].render(f"{name:<8} {qv:+.3f}", True, lbl_color)
                surface.blit(lbl, (x0, y))

                bx = x0 + 135
                bw = bar_w - 135
                pygame.draw.rect(surface, (34, 39, 54), (bx, y + 2, bw, 12), border_radius=4)
                fill_frac = max(0.06, min(1.0, (qv - q_min + 0.05 * span) / (1.1 * span)))
                fill_col = ACCENT_GREEN if is_best else ACCENT_BLUE
                pygame.draw.rect(surface, fill_col, (bx, y + 2, int(bw * fill_frac), 12), border_radius=4)
                y += 19

            y += 4
            y = draw_activation_grid(surface, h1, x0, y, f"Hidden Layer 1 ({len(h1)} LeakyReLU)", fonts)
            y = draw_activation_grid(surface, h2, x0, y, f"Hidden Layer 2 ({len(h2)} LeakyReLU)", fonts)

            if y < WIN_H - 65:
                danger_str = f"Danger (L/S/R): {int(state[0])}/{int(state[1])}/{int(state[2])}  |  Body Fill: {state[8]*100:.1f}%"
                surface.blit(fonts["tiny"].render(danger_str, True, TEXT_MUTED), (x0, y))
                y += 15
                if len(state) >= 19:
                    fit_str = f"Fits Body: {state[10]:.2f}/{state[11]:.2f}/{state[12]:.2f}  |  Tail Safe: {int(state[16])}/{int(state[17])}/{int(state[18])}"
                    surface.blit(fonts["tiny"].render(fit_str, True, ACCENT_GREEN), (x0, y))
    else:
        max_score = env.num_cells - 3
        mode_lines = [
            f"Controller: {agent_kind.upper()}",
            "",
            "This mode does not use a neural network.",
            "",
            "Live Board Stats:",
            f"  Board Size  : {env.grid_size} x {env.grid_size} ({env.num_cells} cells)",
            f"  Score       : {env.score} / {max_score}",
            f"  Snake Length: {len(env.snake)} / {env.num_cells}",
            f"  Free Cells  : {env.num_cells - len(env.snake)}",
            f"  Danger L/S/R: {int(state[0])} / {int(state[1])} / {int(state[2])}",
        ]
        if agent_kind == "human":
            mode_lines += [
                "",
                "Controls:",
                "  Arrow Keys or W/A/S/D to steer",
                "  Space : Pause / Resume",
                "  R     : Replay same seed",
                "  N     : Next seed / restart",
                "  P     : Save PNG screenshot",
                "  ESC   : Quit",
            ]
        for line in mode_lines:
            surface.blit(fonts["small"].render(line, True, TEXT_MAIN), (x0, y))
            y += 22

    pygame.draw.rect(surface, (16, 19, 28), (BOARD_PX + 1, WIN_H - 26, PANEL_W - 1, 26))
    pygame.draw.line(surface, (38, 44, 60), (BOARD_PX + 1, WIN_H - 26), (WIN_W, WIN_H - 26), 1)
    if last_msg:
        msg_surf = fonts["tiny"].render(last_msg, True, ACCENT_AMBER)
        surface.blit(msg_surf, (x0, WIN_H - 20))


def capture_pil_frame(surface: pygame.Surface):
    from PIL import Image

    if hasattr(pygame.image, "tobytes"):
        raw = pygame.image.tobytes(surface, "RGB")
    else:
        raw = pygame.image.tostring(surface, "RGB")
    img = Image.frombytes("RGB", surface.get_size(), raw)
    return img.resize((WIN_W * 2 // 3, WIN_H * 2 // 3), Image.Resampling.BILINEAR)


def run_viewer(args: argparse.Namespace) -> None:
    agent_kind = args.agent
    device = select_device("auto")

    dqn_agent: Optional[DoubleDQNAgent] = None
    ppo_model: Optional[torch.nn.Module] = None
    is_hybrid = False
    model_desc = ""
    graph_meta: Optional[Dict[str, np.ndarray]] = None
    rule_policy = None
    feature_mode = "basic"
    trained_grid = 12
    fixed_grid_only = False
    title = agent_kind.upper()

    if agent_kind in ("basic", "spatial", "maze", "cnn_v1", "cnn_v2", "cnn_v2_2", "hybrid", "custom"):
        ckpt_path = Path(args.ckpt) if args.ckpt else DEFAULT_CKPTS[agent_kind]
        ckpt_kind = detect_checkpoint_kind(ckpt_path)

        if ckpt_kind == "dqn":
            dqn_agent, feature_mode, trained_grid, arch = load_dqn(ckpt_path)
            graph_meta = extract_graph_meta(dqn_agent, k=16)
            title = f"{'DUELING ' if arch == 'dueling' else ''}DQN ({feature_mode.upper()})"
        elif ckpt_kind == "hybrid":
            ppo_model, payload = load_hybrid_checkpoint(ckpt_path, device=device)
            is_hybrid = True
            feature_mode = "maze"
            trained_grid = int(payload["config"].get("grid_size", 12))
            fixed_grid_only = True
            title = "M5: HYBRID PPO"
            model_desc = "Dual-Branch ResNet Vision + 25 Maze MLP (PPO)"
        else:
            ppo_model, payload = load_ppo_checkpoint(ckpt_path, device=device)
            feature_mode = "basic"
            trained_grid = int(payload["config"].get("grid_size", 12))
            fixed_grid_only = isinstance(ppo_model, SharpVisionCNNPolicy)
            title = f"M4: {agent_kind.upper()}"
            model_desc = (
                "Sharp Zero-Pool ResNet CNN (Pure Vision PPO)"
                if fixed_grid_only
                else "Adaptive-Pool Vision CNN (Pure Vision PPO)"
            )

    grid_size = args.grid_size if args.grid_size > 0 else trained_grid
    if fixed_grid_only and grid_size != trained_grid:
        raise ValueError(
            f"'{title}' uses a fixed {trained_grid}x{trained_grid} zero-pooling head and cannot run on "
            f"{grid_size}x{grid_size}. Use --agent basic, spatial, maze, or cnn_v1 for --grid-size {grid_size}."
        )

    if agent_kind == "bfs":
        rule_policy = BFSPolicy()
        title = "BFS (Shortest Path)"
    elif agent_kind == "greedy":
        rule_policy = GreedySafePolicy()
        title = "Greedy-Safe"
    elif agent_kind == "hamiltonian":
        rule_policy = HamiltonianPolicy(grid_size=grid_size)
        title = "Hamiltonian Cycle"
    elif agent_kind == "random":
        rule_policy = RandomPolicy()
        title = "Random"
    elif agent_kind == "human":
        title = "HUMAN PLAYER"

    max_ep_steps = 200_000 if (args.no_starvation or grid_size > 12) else 20_000

    env = SnakeEnv(
        grid_size=grid_size,
        starvation_multiplier=args.starvation_mult,
        starvation_min=args.starvation_min,
        starvation_enabled=not args.no_starvation,
        max_episode_steps=max_ep_steps,
        feature_mode=feature_mode,
    )

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(f"RL Snake Viewer — {title} ({grid_size}x{grid_size})")
    clock = pygame.time.Clock()

    fonts = {
        "title": pygame.font.SysFont("menlo,consolas,monospace", 15, bold=True),
        "label": pygame.font.SysFont("menlo,consolas,monospace", 13, bold=True),
        "small": pygame.font.SysFont("menlo,consolas,monospace", 12),
        "tiny": pygame.font.SysFont("menlo,consolas,monospace", 11),
    }

    gif_frames: List = []
    screenshot_dir = Path("runs/final_report/screenshots")
    fps = args.fps if args.fps > 0 else (7 if agent_kind == "human" else 24)
    view_mode = args.view

    running = True
    game_idx = 0
    while running and game_idx < args.games:
        seed = args.seed + game_idx
        state, info = env.reset(seed=seed)
        if rule_policy is not None:
            rule_policy.reset(seed=seed)

        paused = False
        pending_dir: Optional[Tuple[int, int]] = None
        last_msg = ""
        if (dqn_agent is not None or ppo_model is not None) and grid_size != trained_grid:
            last_msg = f"Zero-shot test: trained on {trained_grid}x{trained_grid}, running on {grid_size}x{grid_size}"
        crash_info: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        frame_counter = 0
        replay_same_seed = False

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_v and dqn_agent is not None:
                        view_mode = "graph" if view_mode == "heatmap" else "heatmap"
                        last_msg = f"Switched NN view -> {view_mode.upper()}"
                    elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                        fps = min(120, fps + 5)
                    elif event.key == pygame.K_MINUS:
                        fps = max(2, fps - 5)
                    elif event.key == pygame.K_n:
                        env.done = True
                    elif event.key == pygame.K_r:
                        replay_same_seed = True
                        env.done = True
                    elif event.key == pygame.K_p:
                        screenshot_dir.mkdir(parents=True, exist_ok=True)
                        fname = (
                            screenshot_dir
                            / f"{agent_kind}_{grid_size}x{grid_size}_seed{seed}_score{env.score}.png"
                        )
                        pygame.image.save(screen, str(fname))
                        last_msg = f"Saved -> {fname.name}"
                        print(f"Saved screenshot -> {fname}")
                    elif agent_kind == "human":
                        if event.key in (pygame.K_UP, pygame.K_w):
                            pending_dir = NORTH
                        elif event.key in (pygame.K_DOWN, pygame.K_s):
                            pending_dir = SOUTH
                        elif event.key in (pygame.K_LEFT, pygame.K_a):
                            pending_dir = WEST
                        elif event.key in (pygame.K_RIGHT, pygame.K_d):
                            pending_dir = EAST

            if not running:
                break

            brain_data = inspect_dqn(dqn_agent, state) if dqn_agent is not None else None
            ppo_data = (
                inspect_ppo(ppo_model, env, state, is_hybrid=is_hybrid, device=device)
                if ppo_model is not None
                else None
            )

            screen.fill(BG_DARK)
            draw_hud(screen, env, title, seed, fps, paused, view_mode, dqn_agent is not None, fonts)
            draw_board(screen, env, crash_info=crash_info)
            draw_panel(
                screen,
                env,
                agent_kind,
                state,
                brain_data,
                ppo_data,
                is_hybrid,
                model_desc,
                graph_meta,
                view_mode,
                fonts,
                last_msg,
            )

            if env.done:
                reason = str(info["reason"])
                max_score = env.num_cells - 3
                draw_game_over_banner(screen, reason, int(info["score"]), max_score, fonts)
                pygame.display.flip()

                if args.save_gif:
                    for _ in range(12):
                        gif_frames.append(capture_pil_frame(screen))
                    print(f"[{title} | {grid_size}x{grid_size} | Seed {seed}] GAME OVER ({reason}) — Score: {info['score']}/{max_score}")
                    break

                if not replay_same_seed:
                    print(f"[{title} | {grid_size}x{grid_size} | Seed {seed}] GAME OVER ({reason}) — Score: {info['score']}/{max_score}")

                waiting = not replay_same_seed
                while waiting and running:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                        elif event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_ESCAPE:
                                running = False
                            elif event.key == pygame.K_n:
                                waiting = False
                            elif event.key == pygame.K_r:
                                replay_same_seed = True
                                waiting = False
                            elif event.key == pygame.K_v and dqn_agent is not None:
                                view_mode = "graph" if view_mode == "heatmap" else "heatmap"
                                screen.fill(BG_DARK)
                                draw_hud(screen, env, title, seed, fps, paused, view_mode, True, fonts)
                                draw_board(screen, env, crash_info=crash_info)
                                draw_panel(
                                    screen, env, agent_kind, state, brain_data, ppo_data,
                                    is_hybrid, model_desc, graph_meta, view_mode, fonts, last_msg
                                )
                                draw_game_over_banner(screen, reason, int(info["score"]), max_score, fonts)
                                pygame.display.flip()
                            elif event.key == pygame.K_p:
                                screenshot_dir.mkdir(parents=True, exist_ok=True)
                                fname = (
                                    screenshot_dir
                                    / f"{agent_kind}_{grid_size}x{grid_size}_seed{seed}_score{env.score}_end.png"
                                )
                                pygame.image.save(screen, str(fname))
                                last_msg = f"Saved -> {fname.name}"
                                print(f"Saved screenshot -> {fname}")
                                draw_panel(
                                    screen, env, agent_kind, state, brain_data, ppo_data,
                                    is_hybrid, model_desc, graph_meta, view_mode, fonts, last_msg
                                )
                                draw_game_over_banner(screen, reason, int(info["score"]), max_score, fonts)
                                pygame.display.flip()
                    pygame.time.delay(30)
                break

            pygame.display.flip()

            if args.save_gif and not paused and frame_counter % args.gif_stride == 0:
                gif_frames.append(capture_pil_frame(screen))
            frame_counter += 1

            if not paused:
                if ppo_data is not None:
                    action = ppo_data[0]
                elif brain_data is not None:
                    action = brain_data[0]
                elif rule_policy is not None:
                    action = rule_policy.select_action(env)
                else:
                    action = desired_dir_to_relative_action(env.direction, pending_dir)
                    pending_dir = None

                prev_head = env.snake[0]
                attempted_dir = SnakeEnv._turn(env.direction, action)
                attempted_cell = (prev_head[0] + attempted_dir[0], prev_head[1] + attempted_dir[1])

                state, _, _, _, info = env.step(action)
                if info["reason"] == "collision":
                    crash_info = (prev_head, attempted_cell)

            clock.tick(fps)

        if not replay_same_seed:
            game_idx += 1

    pygame.quit()

    if args.save_gif and gif_frames:
        gif_path = Path(args.save_gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        duration_ms = max(25, int(1000 / max(1, args.gif_fps)))
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        print(f"Saved animated GIF ({len(gif_frames)} frames) -> {gif_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graphical Pygame Snake Player with Live Neural Network & Vision Visualizer."
    )
    parser.add_argument(
        "--agent",
        choices=[
            "basic",
            "spatial",
            "maze",
            "cnn_v1",
            "cnn_v2",
            "cnn_v2_2",
            "hybrid",
            "bfs",
            "greedy",
            "hamiltonian",
            "random",
            "human",
            "custom",
        ],
        default="hybrid",
    )
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--view", choices=["graph", "heatmap"], default="graph")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--fps", type=int, default=0, help="0 = auto (24 AI / 7 human)")
    parser.add_argument("--grid-size", type=int, default=0, help="0 = use model's trained size (12)")
    parser.add_argument("--starvation-mult", type=int, default=6, help="Hunger multiplier (default: 6)")
    parser.add_argument("--starvation-min", type=int, default=160, help="Min hunger steps (default: 160)")
    parser.add_argument("--no-starvation", action="store_true", help="Disable starvation termination")
    parser.add_argument("--save-gif", type=str, default="", help="Optional output GIF path")
    parser.add_argument("--gif-stride", type=int, default=2, help="Capture every Nth frame")
    parser.add_argument("--gif-fps", type=int, default=15)
    args = parser.parse_args()

    run_viewer(args)


if __name__ == "__main__":
    main()
