from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame
import torch

from baselines import BFSPolicy
from dqn_agent import DoubleDQNAgent
from hybrid_ppo import HybridVisionMazePolicy, load_hybrid_checkpoint
from ppo_cnn import (
    get_action_mask,
    get_egocentric_grid_obs,
    load_ppo_checkpoint,
    select_device,
)
from snake_env import SnakeEnv

# Fits cleanly on MacBook Air & 1080p projectors
WIN_W = 1260
WIN_H = 790
HUD_H = 68

BG_DARK = (13, 16, 24)
TILE_BG = (20, 24, 35)
GRID_BG = (17, 20, 29)
GRID_LINE = (29, 34, 48)
TEXT_MAIN = (238, 242, 250)
TEXT_MUTED = (146, 157, 178)
ACCENT_GREEN = (56, 218, 132)
ACCENT_GOLD = (255, 208, 48)
ACCENT_RED = (239, 83, 80)
ACCENT_AMBER = (255, 176, 36)
ACCENT_CYAN = (64, 214, 240)
APPLE_RED = (236, 68, 78)


def _load_dqn(ckpt_path: Path) -> Tuple[DoubleDQNAgent, str]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    extra = payload.get("extra", {})
    state_dim = int(cfg["state_dim"])
    hidden_dim = int(cfg["hidden_dim"])
    arch = str(cfg.get("arch", extra.get("arch", "mlp")))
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
    agent.online_net.eval()
    return agent, feature_mode


class ArenaSlot:
    """One board tile inside the 8-model Arena Projector Wall."""

    def __init__(
        self,
        title: str,
        subtitle: str,
        kind: str,
        ckpt_path: Optional[Path],
        seed: int,
        device: torch.device,
        starvation_mult: int = 6,
        starvation_min: int = 160,
    ) -> None:
        self.title = title
        self.subtitle = subtitle
        self.kind = kind
        self.seed = seed
        self.device = device
        self.reason = "alive"

        self.dqn: Optional[DoubleDQNAgent] = None
        self.cnn_model: Optional[torch.nn.Module] = None
        self.hybrid_model: Optional[HybridVisionMazePolicy] = None
        self.bfs: Optional[BFSPolicy] = None
        feature_mode = "basic"

        if kind == "bfs":
            self.bfs = BFSPolicy()
        elif kind == "dqn":
            assert ckpt_path is not None
            self.dqn, feature_mode = _load_dqn(ckpt_path)
        elif kind == "cnn":
            assert ckpt_path is not None
            self.cnn_model, _ = load_ppo_checkpoint(ckpt_path, device=device)
        elif kind == "hybrid":
            assert ckpt_path is not None
            self.hybrid_model, _ = load_hybrid_checkpoint(ckpt_path, device=device)
            feature_mode = "maze"

        self.env = SnakeEnv(
            grid_size=12,
            feature_mode=feature_mode,
            starvation_multiplier=starvation_mult,
            starvation_min=starvation_min,
        )
        self.state = np.zeros(1, dtype=np.float32)
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self.seed = seed
        self.state, _ = self.env.reset(seed=seed)
        if self.bfs is not None:
            self.bfs.reset(seed=seed)
        self.reason = "alive"

    @torch.no_grad()
    def step(self) -> None:
        if self.env.done:
            return

        if self.kind == "bfs":
            assert self.bfs is not None
            action = self.bfs.select_action(self.env)
        elif self.kind == "dqn":
            assert self.dqn is not None
            action = self.dqn.select_action(self.state, epsilon=0.0)
        elif self.kind == "cnn":
            assert self.cnn_model is not None
            grid = get_egocentric_grid_obs(self.env)
            mask = get_action_mask(self.env)
            gt = torch.as_tensor(grid, dtype=torch.float32, device=self.device).unsqueeze(0)
            mt = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
            logits, _ = self.cnn_model(gt, action_mask=mt)
            action = int(logits.argmax(dim=-1).item())
        else:
            assert self.hybrid_model is not None
            grid = get_egocentric_grid_obs(self.env)
            mask = get_action_mask(self.env)
            gt = torch.as_tensor(grid, dtype=torch.float32, device=self.device).unsqueeze(0)
            vt = torch.as_tensor(self.state, dtype=torch.float32, device=self.device).unsqueeze(0)
            mt = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
            logits, _ = self.hybrid_model(gt, vt, action_mask=mt)
            action = int(logits.argmax(dim=-1).item())

        self.state, _, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            self.reason = str(info["reason"])


def draw_mini_board(
    surface: pygame.Surface,
    env: SnakeEnv,
    rect: pygame.Rect,
    dimmed: bool = False,
) -> None:
    g = env.grid_size
    cell = min(rect.width, rect.height) // g
    board_px = cell * g
    ox = rect.x + (rect.width - board_px) // 2
    oy = rect.y + (rect.height - board_px) // 2

    pygame.draw.rect(surface, GRID_BG, (ox, oy, board_px, board_px))
    for i in range(g + 1):
        px = ox + i * cell
        py = oy + i * cell
        pygame.draw.line(surface, GRID_LINE, (px, oy), (px, oy + board_px), 1)
        pygame.draw.line(surface, GRID_LINE, (ox, py), (ox + board_px, py), 1)

    if env.food is not None:
        fx, fy = env.food
        cx = ox + fx * cell + cell // 2
        cy = oy + fy * cell + cell // 2
        rad = max(2, cell // 2 - max(1, cell // 8))
        col = (140, 50, 56) if dimmed else APPLE_RED
        pygame.draw.circle(surface, col, (cx, cy), rad)

    snake_list = list(env.snake)
    n = len(snake_list)
    pad = 1 if cell <= 14 else 2
    rad = 2 if cell <= 14 else 4
    for idx in range(n - 1, -1, -1):
        x, y = snake_list[idx]
        t = 1.0 - (idx / max(1, n - 1))
        if idx == 0:
            c = (72, 232, 145)
        elif idx == n - 1:
            c = (45, 132, 168)
        else:
            c = (int(24 + 34 * t), int(115 + 95 * t), int(105 + 35 * t))

        if dimmed:
            c = (c[0] // 2, c[1] // 2, c[2] // 2)

        crect = pygame.Rect(
            ox + x * cell + pad, oy + y * cell + pad, cell - 2 * pad, cell - 2 * pad
        )
        pygame.draw.rect(surface, c, crect, border_radius=rad)


def capture_pil_frame(surface: pygame.Surface):
    from PIL import Image

    if hasattr(pygame.image, "tobytes"):
        raw = pygame.image.tobytes(surface, "RGB")
    else:
        raw = pygame.image.tostring(surface, "RGB")
    img = Image.frombytes("RGB", surface.get_size(), raw)
    return img.resize((WIN_W * 2 // 3, WIN_H * 2 // 3), Image.Resampling.BILINEAR)


def _save_gif(frames: List, path: Path, gif_fps: int) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(25, int(1000 / max(1, gif_fps)))
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF ({len(frames)} frames) -> {path}")


def run_arena_mode(args: argparse.Namespace) -> None:
    """Mode 1: All 8 models racing side-by-side on one 4x2 projector wall."""
    device = select_device("auto")
    candidates = [
        ("BFS Baseline", "Shortest Path (No ML)", "bfs", None),
        ("M1: Basic DQN", "10 Egocentric Inputs", "dqn", Path("runs/dqn_10feat_v1/best_model.pth")),
        ("M2: Spatial DQN", "19 Flood-Fill Inputs", "dqn", Path("runs/dqn_spatial_v1/best_model.pth")),
        ("M3: Dueling Maze", "25 Maze Inputs + Dueling", "dqn", Path("runs/dueling_maze_v1/best_model.pth")),
        ("M4 v1: Scratch CNN", "Pure Vision + 4x4 Pool", "cnn", Path("runs/cnn_ppo_v1/best_model.pth")),
        ("M4 v2: BC Overfit", "Distilled CNN (Overfit)", "cnn", Path("runs/cnn_ppo_v2/best_model.pth")),
        ("M4 v2.2: BC Fixed", "Distilled CNN (Fixed)", "cnn", Path("runs/cnn_ppo_v2_2/best_model.pth")),
        ("M5: Hybrid PPO", "Vision CNN + 25 Maze", "hybrid", Path("runs/hybrid_ppo_v1/best_model.pth")),
    ]

    slots: List[ArenaSlot] = []
    for i, (title, sub, kind, ckpt) in enumerate(candidates):
        if ckpt is not None and not ckpt.exists():
            continue
        slot_seed = args.seed if args.same_seed else (args.seed + i)
        slots.append(
            ArenaSlot(
                title=title,
                subtitle=sub,
                kind=kind,
                ckpt_path=ckpt,
                seed=slot_seed,
                device=device,
            )
        )

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("RL Snake — 8-Model Live Projector Arena")
    clock = pygame.time.Clock()

    fonts = {
        "hud": pygame.font.SysFont("menlo,consolas,monospace", 17, bold=True),
        "title": pygame.font.SysFont("menlo,consolas,monospace", 14, bold=True),
        "small": pygame.font.SysFont("menlo,consolas,monospace", 12),
        "tiny": pygame.font.SysFont("menlo,consolas,monospace", 11),
    }

    fps = args.fps if args.fps > 0 else 28
    paused = False
    running = True
    seed_offset = 0
    frame_cnt = 0
    gif_frames: List = []
    screenshot_dir = Path("runs/final_report/screenshots")
    status_msg = ""

    cols, rows = 4, 2
    pad = 12
    tile_w = (WIN_W - pad * (cols + 1)) // cols
    tile_h = (WIN_H - HUD_H - pad * (rows + 1)) // rows

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    fps = min(120, fps + 6)
                elif event.key == pygame.K_MINUS:
                    fps = max(4, fps - 6)
                elif event.key == pygame.K_r:
                    for i, s in enumerate(slots):
                        s.reset(args.seed + seed_offset if args.same_seed else args.seed + seed_offset + i)
                    status_msg = "Replayed current round"
                elif event.key == pygame.K_n:
                    seed_offset += 10
                    for i, s in enumerate(slots):
                        s.reset(args.seed + seed_offset if args.same_seed else args.seed + seed_offset + i)
                    status_msg = f"Loaded new seeds (base {args.seed + seed_offset})"
                elif event.key == pygame.K_p:
                    screenshot_dir.mkdir(parents=True, exist_ok=True)
                    fname = screenshot_dir / f"arena_seed{args.seed + seed_offset}.png"
                    pygame.image.save(screen, str(fname))
                    status_msg = f"Saved -> {fname.name}"
                    print(f"Saved screenshot -> {fname}")

        if not paused:
            for s in slots:
                s.step()

        # Leader score among all tiles
        best_score = max(s.env.score for s in slots)
        alive_cnt = sum(1 for s in slots if not s.env.done)
        all_done = alive_cnt == 0

        screen.fill(BG_DARK)
        pygame.draw.rect(screen, (10, 12, 19), (0, 0, WIN_W, HUD_H))
        pygame.draw.line(surface=screen, color=(42, 48, 66), start_pos=(0, HUD_H - 1), end_pos=(WIN_W, HUD_H - 1), width=1)

        seed_mode = "SAME SEED RACE" if args.same_seed else "UNIQUE SEEDS"
        hud1 = fonts["hud"].render(
            f"RL SNAKE 8-MODEL PROJECTOR ARENA ({seed_mode})   |   Alive: {alive_cnt}/{len(slots)}   |   Best Score: {best_score}/141",
            True,
            TEXT_MAIN,
        )
        screen.blit(hud1, (16, 10))
        hud2 = fonts["small"].render(
            f"{'PAUSED' if paused else f'{fps} FPS'}  |  Space: Pause  |  +/-: Speed  |  N: New Seeds  |  R: Replay  |  P: Shot  |  ESC: Quit   {status_msg}",
            True,
            ACCENT_AMBER if status_msg else TEXT_MUTED,
        )
        screen.blit(hud2, (16, 40))

        for idx, slot in enumerate(slots):
            r = idx // cols
            c = idx % cols
            tx = pad + c * (tile_w + pad)
            ty = HUD_H + pad + r * (tile_h + pad)
            tile_rect = pygame.Rect(tx, ty, tile_w, tile_h)

            is_win = slot.reason == "win"
            is_leader = slot.env.score == best_score and best_score > 0
            border_col = ACCENT_GOLD if (is_win or is_leader) else ((52, 62, 84) if not slot.env.done else (42, 44, 56))
            border_w = 3 if (is_win or is_leader) else 1

            pygame.draw.rect(screen, TILE_BG, tile_rect, border_radius=8)
            pygame.draw.rect(screen, border_col, tile_rect, width=border_w, border_radius=8)

            # Header inside tile
            t_col = ACCENT_GOLD if is_win else (ACCENT_GREEN if is_leader else TEXT_MAIN)
            screen.blit(fonts["title"].render(slot.title, True, t_col), (tx + 10, ty + 8))
            screen.blit(fonts["tiny"].render(f"{slot.subtitle}  (S:{slot.seed})", True, TEXT_MUTED), (tx + 10, ty + 26))

            # Score badge top-right
            sc_surf = fonts["title"].render(f"{slot.env.score:>3d}", True, ACCENT_GOLD if is_win else TEXT_MAIN)
            screen.blit(sc_surf, (tx + tile_w - sc_surf.get_width() - 10, ty + 8))

            # Board area
            board_area = pygame.Rect(tx + 8, ty + 44, tile_w - 16, tile_h - 72)
            draw_mini_board(screen, slot.env, board_area, dimmed=(slot.env.done and not is_win))

            # Bottom status strip
            if not slot.env.done:
                st_txt, st_col = f"ALIVE  |  Step {slot.env.total_steps}", ACCENT_GREEN
            elif is_win:
                st_txt, st_col = "PERFECT WIN 141 / 141!", ACCENT_GOLD
            elif slot.reason == "starvation":
                st_txt, st_col = f"STARVED @ {slot.env.score}", ACCENT_AMBER
            else:
                st_txt, st_col = f"COLLISION @ {slot.env.score}", ACCENT_RED

            st_surf = fonts["small"].render(st_txt, True, st_col)
            screen.blit(st_surf, (tx + (tile_w - st_surf.get_width()) // 2, ty + tile_h - 24))

        pygame.display.flip()

        if args.save_gif and not paused and frame_cnt % args.gif_stride == 0:
            gif_frames.append(capture_pil_frame(screen))
        frame_cnt += 1

        if all_done and args.save_gif:
            for _ in range(15):
                gif_frames.append(capture_pil_frame(screen))
            break

        clock.tick(fps)

    pygame.quit()
    if args.save_gif:
        _save_gif(gif_frames, Path(args.save_gif), args.gif_fps)


def _discover_evolution_generations(run_dir: Path) -> List[Tuple[str, Path]]:
    gens: List[Tuple[str, Path]] = []
    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.exists():
        for i, p in enumerate(sorted(ckpt_dir.glob("step_*.pth")), start=1):
            step_str = p.stem.replace("step_", "")
            try:
                steps_m = int(step_str) / 1e6
                label = f"Generation {i} ({steps_m:.2f}M steps)"
            except ValueError:
                label = f"Generation {i} ({p.stem})"
            gens.append((label, p))

    best_p = run_dir / "best_model.pth"
    if best_p.exists():
        gens.append(("FINAL CHAMPION (Best Model)", best_p))

    if not gens:
        raise FileNotFoundError(f"No checkpoints found inside {run_dir}")
    return gens


@torch.no_grad()
def run_evolution_mode(args: argparse.Namespace) -> None:
    """
    Mode 2: 20 Simultaneous Games (5x4 Grid) progressing automatically through
    Model 5's training generations (Gen 1 -> Gen 2 -> ... -> Final Champion).
    """
    device = select_device("auto")
    run_dir = Path(args.run_dir)
    generations = _discover_evolution_generations(run_dir)

    num_boards = 20
    cols, rows = 5, 4

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(f"RL Snake — 20-Board Generation Evolution ({run_dir.name})")
    clock = pygame.time.Clock()

    fonts = {
        "hud": pygame.font.SysFont("menlo,consolas,monospace", 17, bold=True),
        "banner": pygame.font.SysFont("menlo,consolas,monospace", 24, bold=True),
        "small": pygame.font.SysFont("menlo,consolas,monospace", 12, bold=True),
        "tiny": pygame.font.SysFont("menlo,consolas,monospace", 11),
    }

    fps = args.fps if args.fps > 0 else 45
    paused = False
    running = True
    gif_frames: List = []
    screenshot_dir = Path("runs/final_report/screenshots")

    pad = 8
    tile_w = (WIN_W - pad * (cols + 1)) // cols
    tile_h = (WIN_H - HUD_H - pad * (rows + 1)) // rows

    gen_idx = 0
    while running and gen_idx < len(generations):
        gen_label, ckpt_path = generations[gen_idx]
        model, _ = load_hybrid_checkpoint(ckpt_path, device=device)
        model.eval()

        # 20 distinct unseen test seeds (1000..1019 by default)
        seeds = [args.seed + i for i in range(num_boards)]
        envs = [
            SnakeEnv(
                grid_size=12,
                feature_mode="maze",
                starvation_multiplier=6,
                starvation_min=160,
            )
            for _ in range(num_boards)
        ]
        vec_states = [env.reset(seed=s)[0] for env, s in zip(envs, seeds)]
        reasons = ["alive"] * num_boards
        active = list(range(num_boards))

        frame_cnt = 0
        skip_gen = False
        replay_gen = False
        status_msg = ""

        while running and not skip_gen:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                        fps = min(120, fps + 8)
                    elif event.key == pygame.K_MINUS:
                        fps = max(5, fps - 8)
                    elif event.key == pygame.K_n:
                        skip_gen = True
                    elif event.key == pygame.K_r:
                        replay_gen = True
                        skip_gen = True
                    elif event.key == pygame.K_p:
                        screenshot_dir.mkdir(parents=True, exist_ok=True)
                        fname = screenshot_dir / f"evolution_gen{gen_idx + 1}.png"
                        pygame.image.save(screen, str(fname))
                        status_msg = f"Saved -> {fname.name}"
                        print(f"Saved screenshot -> {fname}")

            if not running or skip_gen:
                break

            # Batched GPU/CPU step for all active snakes at once
            if not paused and active:
                grid_arr = np.stack([get_egocentric_grid_obs(envs[i]) for i in active], axis=0)
                vec_arr = np.stack([vec_states[i] for i in active], axis=0)
                mask_arr = np.stack([get_action_mask(envs[i]) for i in active], axis=0)

                gt = torch.as_tensor(grid_arr, dtype=torch.float32, device=device)
                vt = torch.as_tensor(vec_arr, dtype=torch.float32, device=device)
                mt = torch.as_tensor(mask_arr, dtype=torch.bool, device=device)
                logits, _ = model(gt, vt, action_mask=mt)
                actions = logits.argmax(dim=-1).cpu().numpy()

                still_active = []
                for idx, act in zip(active, actions):
                    nxt_vec, _, terminated, truncated, info = envs[idx].step(int(act))
                    vec_states[idx] = nxt_vec
                    if terminated or truncated:
                        reasons[idx] = str(info["reason"])
                    else:
                        still_active.append(idx)
                active = still_active

            scores = [e.score for e in envs]
            avg_score = sum(scores) / float(num_boards)
            max_score = max(scores)
            wins_cnt = sum(1 for r in reasons if r == "win")

            # Highlight top-scoring alive snake (or overall leader)
            leader_idx = int(np.argmax(scores))

            screen.fill(BG_DARK)
            pygame.draw.rect(screen, (10, 12, 19), (0, 0, WIN_W, HUD_H))
            pygame.draw.line(screen, (42, 48, 66), (0, HUD_H - 1), (WIN_W, HUD_H - 1), 1)

            hud1 = fonts["hud"].render(
                f"{gen_label}  [{gen_idx + 1}/{len(generations)}]   |   "
                f"Alive: {len(active)}/20   |   Avg: {avg_score:>5.1f}   |   Max: {max_score:>3d}   |   Wins: {wins_cnt}/20",
                True,
                ACCENT_GOLD if wins_cnt > 0 else TEXT_MAIN,
            )
            screen.blit(hud1, (16, 10))
            hud2 = fonts["tiny"].render(
                f"{'PAUSED' if paused else f'{fps} FPS'}  |  Space: Pause  |  +/-: Speed  |  N: Next Gen  |  R: Replay Gen  |  P: Shot  |  ESC: Quit   {status_msg}",
                True,
                ACCENT_AMBER if status_msg else TEXT_MUTED,
            )
            screen.blit(hud2, (16, 40))

            for i, env in enumerate(envs):
                r = i // cols
                c = i % cols
                tx = pad + c * (tile_w + pad)
                ty = HUD_H + pad + r * (tile_h + pad)
                trect = pygame.Rect(tx, ty, tile_w, tile_h)

                is_win = reasons[i] == "win"
                is_lead = (i == leader_idx and max_score > 0)
                b_col = ACCENT_GOLD if (is_win or is_lead) else (ACCENT_CYAN if not env.done else (38, 42, 54))
                b_w = 2 if (is_win or is_lead) else 1

                pygame.draw.rect(screen, TILE_BG, trect, border_radius=6)
                pygame.draw.rect(screen, b_col, trect, width=b_w, border_radius=6)

                lbl_col = ACCENT_GOLD if is_win else (ACCENT_GREEN if not env.done else TEXT_MUTED)
                tag = "WIN!" if is_win else ("ALIVE" if not env.done else ("STARV" if reasons[i] == "starvation" else "DEAD"))
                hdr = fonts["small"].render(f"#{i + 1:02d} (S{seeds[i]})  {env.score:>3d}  {tag}", True, lbl_col)
                screen.blit(hdr, (tx + 8, ty + 4))

                b_area = pygame.Rect(tx + 6, ty + 22, tile_w - 12, tile_h - 26)
                draw_mini_board(screen, env, b_area, dimmed=(env.done and not is_win))

            # If all 20 games in this generation finished, show summary banner briefly & advance
            if not active:
                overlay = pygame.Surface((WIN_W, 86), pygame.SRCALPHA)
                overlay.fill((10, 12, 20, 225))
                screen.blit(overlay, (0, WIN_H // 2 - 43))
                pygame.draw.line(screen, ACCENT_GOLD, (0, WIN_H // 2 - 43), (WIN_W, WIN_H // 2 - 43), 2)
                pygame.draw.line(screen, ACCENT_GOLD, (0, WIN_H // 2 + 43), (WIN_W, WIN_H // 2 + 43), 2)

                b1 = fonts["banner"].render(
                    f"{gen_label} COMPLETE  —  Avg: {avg_score:.1f}  |  Max: {max_score}  |  Wins: {wins_cnt}/20",
                    True,
                    ACCENT_GOLD,
                )
                screen.blit(b1, ((WIN_W - b1.get_width()) // 2, WIN_H // 2 - 16))
                pygame.display.flip()

                print(f"[{gen_label}] Avg: {avg_score:.2f} | Max: {max_score} | Wins: {wins_cnt}/20")

                if args.save_gif:
                    for _ in range(18):
                        gif_frames.append(capture_pil_frame(screen))
                else:
                    wait_ms = 0
                    while wait_ms < 1800 and running:
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT or (
                                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                            ):
                                running = False
                            elif event.type == pygame.KEYDOWN and event.key == pygame.K_n:
                                wait_ms = 1800
                        pygame.time.delay(30)
                        wait_ms += 30
                break

            pygame.display.flip()
            if args.save_gif and not paused and frame_cnt % args.gif_stride == 0:
                gif_frames.append(capture_pil_frame(screen))
            frame_cnt += 1
            clock.tick(fps)

        if not replay_gen:
            gen_idx += 1

    pygame.quit()
    if args.save_gif:
        _save_gif(gif_frames, Path(args.save_gif), args.gif_fps)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Model Projector Showcase (8-Model Arena & 20-Board Generation Evolution)."
    )
    parser.add_argument("--mode", choices=["arena", "evolution"], default="arena")
    parser.add_argument("--run-dir", type=str, default="runs/hybrid_ppo_v1")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--same-seed",
        action="store_true",
        help="In arena mode, run all 8 models on the exact same seed instead of different seeds.",
    )
    parser.add_argument("--fps", type=int, default=0, help="0 = auto (28 arena / 45 evolution)")
    parser.add_argument("--save-gif", type=str, default="")
    parser.add_argument("--gif-stride", type=int, default=4)
    parser.add_argument("--gif-fps", type=int, default=18)
    args = parser.parse_args()

    if args.mode == "arena":
        run_arena_mode(args)
    else:
        run_evolution_mode(args)


if __name__ == "__main__":
    main()
