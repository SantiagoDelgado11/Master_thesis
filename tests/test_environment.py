"""Tests of the integration of the bank of solvers: environment, action mask, agent and PPO buffer.

    python -m pytest tests/test_environment.py

Uses a small random network and a small orthonormal operator; nothing here needs the trained model.
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from agents.agent import PPOAgent
from environment.flow_env import EpisodeSample, FlowSolverEnv
from environment.reward import psnr_db
from environment.state_builder import StateBuilder
from solvers.literature_solvers import run_steps
from solvers.solver_library import (
    DEFAULT_SOLVER_CONFIG,
    SOLVER_LETTERS,
    SOLVER_NAMES,
    build_solver_library,
    check_agent_solvers,
    load_solver_config,
    tuning_mismatches,
    validate_solver_params,
)
from training.evaluation import agent_policy, evaluate_fixed_solver, evaluate_policy, fixed_policy
from training.reinforce_trainer import PPOTrainer, PPOTrainerConfig
from training.rollout import rollout_episode
from utils.SPC_model import backward_spc, forward_spc

SIDE, CHANNELS, PATTERNS = 16, 3, 100
STEPS = 10
SIGMA_N = 0.1
PARAMS = {
    "PnPFlow": {"alpha": 0.5},
    "Flower": {"gamma": 0},
    "OTODE": {"t0": 0.3},
    "FIG": {"c": 0.3, "K": 2},
    "FlowChef": {"s": 50.0},
}
PNPFLOW, FLOWER, OTODE, FIG, FLOWCHEF = range(5)
OTODE_FIRST_STEP = 3  # t0 = 0.3 with N = 10


class TinyVelocity(torch.nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.w1 = torch.nn.Parameter(torch.randn(dim + 1, 32, generator=generator) / math.sqrt(dim))
        self.w2 = torch.nn.Parameter(torch.randn(32, dim, generator=generator) / math.sqrt(32))

    def forward(self, x: torch.Tensor, t: float) -> torch.Tensor:
        flat = x.flatten(1)
        time = torch.full((flat.shape[0], 1), float(t), dtype=flat.dtype)
        return (torch.tanh(torch.cat([flat, time], dim=1) @ self.w1) @ self.w2).view_as(x)


class TinyOperator:
    """Same interface as utils.SPC_model.SPCModel, with random orthonormal rows."""

    def __init__(self, scale: float = 1.0) -> None:
        generator = torch.Generator().manual_seed(1)
        q, _ = torch.linalg.qr(torch.randn(SIDE * SIDE, SIDE * SIDE, generator=generator))
        self.H = scale * q[:PATTERNS, :]

    def forward_pass(self, x: torch.Tensor) -> torch.Tensor:
        return forward_spc(x, self.H)

    def transpose_pass(self, y: torch.Tensor) -> torch.Tensor:
        return backward_spc(y, self.H)


def make_env(baseline_action=None, reward_mode="terminal") -> FlowSolverEnv:
    library = build_solver_library(TinyVelocity(CHANNELS * SIDE * SIDE), STEPS, PARAMS)
    return FlowSolverEnv(
        library,
        StateBuilder(action_count=library.action_dim),
        TinyOperator(),
        image_shape=(CHANNELS, SIDE, SIDE),
        device="cpu",
        reward_mode=reward_mode,
        baseline_action=baseline_action,
    )


def make_sample(seed: int = 3) -> EpisodeSample:
    generator = torch.Generator().manual_seed(seed)
    x_true = torch.rand((1, CHANNELS, SIDE, SIDE), generator=generator) * 2.0 - 1.0
    return EpisodeSample(x_true, noise_std=SIGMA_N)


def make_agent(env: FlowSolverEnv) -> PPOAgent:
    torch.manual_seed(0)
    return PPOAgent(state_dim=env.state_builder.state_dim, action_dim=env.solver_library.action_dim, hidden_dim=32)


def run_episode(env: FlowSolverEnv, sample: EpisodeSample, policy, seed: int = 11):
    state, mask = env.reset(sample, seed=seed)
    done, k, reward = False, 0, 0.0
    while not done:
        state, mask, reward, done, _ = env.step(policy(state, mask, k))
        k += 1
    return env.x_current, reward


# ---------------------------------------------------------------------------- registry and config
def test_action_order_is_the_one_of_the_document():
    assert SOLVER_NAMES == ["PnPFlow", "Flower", "OTODE", "FIG", "FlowChef"]
    assert SOLVER_LETTERS == {"P": 0, "F": 1, "O": 2, "G": 3, "C": 4}


def test_solver_params_are_validated():
    validate_solver_params(PARAMS)
    with pytest.raises(ValueError):
        validate_solver_params({name: PARAMS[name] for name in reversed(SOLVER_NAMES)})  # wrong order
    with pytest.raises(ValueError):
        validate_solver_params({**PARAMS, "FIG": {"c": 0.3}})  # missing parameter: no hidden default
    with pytest.raises(ValueError):
        validate_solver_params({**PARAMS, "Flower": {"gamma": 0, "eta": 1.0}})  # unknown parameter


def test_repository_solver_config_is_valid():
    config = load_solver_config(DEFAULT_SOLVER_CONFIG)
    library = build_solver_library(TinyVelocity(4), 50, config["solvers"])
    assert library.solver_names == SOLVER_NAMES
    assert config["solvers"]["Flower"] == {"gamma": 0}


def test_tuning_mismatches():
    tuned = {"tuned_for": {"flow_steps": 50, "sampling_ratio": 0.5, "measurement_noise_std": 0.1}}
    assert tuning_mismatches(tuned, flow_steps=50, sampling_ratio=0.5, measurement_noise_std=0.1) == []
    assert len(tuning_mismatches(tuned, flow_steps=50, sampling_ratio=0.3, measurement_noise_std=0.1)) == 1
    # A configuration that was never tuned always says so.
    assert len(tuning_mismatches({"tuned_for": None}, flow_steps=50)) == 1
    assert len(tuning_mismatches({}, flow_steps=50)) == 1


# ---------------------------------------------------------------------------- environment
def test_environment_rejects_an_operator_without_orthonormal_rows():
    library = build_solver_library(TinyVelocity(CHANNELS * SIDE * SIDE), STEPS, PARAMS)
    with pytest.raises(ValueError, match="A A\\^T != I"):
        FlowSolverEnv(
            library,
            StateBuilder(action_count=library.action_dim),
            TinyOperator(scale=2.0),
            image_shape=(CHANNELS, SIDE, SIDE),
            device="cpu",
        )


def test_state_has_15_components_and_comes_with_the_mask():
    env = make_env()
    assert env.state_builder.state_dim == 15
    state, mask = env.reset(make_sample(), seed=0)
    assert state.shape == (15,)
    assert mask.dtype == torch.bool and mask.tolist() == [True, True, False, True, True]
    assert state[10:].tolist() == [0.0] * 5  # no previous action at k = 0

    state, mask, _, _, _ = env.step(FLOWCHEF)
    assert state[10:].tolist() == [-1.0, -1.0, -1.0, -1.0, 1.0]
    assert bool(torch.isfinite(state).all()) and float(state.abs().max()) <= 1.0


def test_mask_follows_t0_during_the_episode():
    env = make_env()
    _, mask = env.reset(make_sample(), seed=0)
    masks = [mask.tolist()]
    done = False
    while not done:
        _, mask, _, done, _ = env.step(FLOWER)
        if not done:
            masks.append(mask.tolist())
    assert [m[OTODE] for m in masks] == [k >= OTODE_FIRST_STEP for k in range(STEPS)]
    assert all(m[a] for m in masks for a in (PNPFLOW, FLOWER, FIG, FLOWCHEF))


def test_masked_action_is_refused():
    env = make_env()
    env.reset(make_sample(), seed=0)
    with pytest.raises(ValueError, match="masked"):
        env.step(OTODE)


@pytest.mark.parametrize("action", [PNPFLOW, FLOWER, FIG, FLOWCHEF])
def test_fixed_action_episode_equals_run_fixed(action):
    """Same x_0 and same generator: the environment adds nothing to the published solver."""
    env = make_env()
    sample = make_sample()
    x_env, _ = run_episode(env, sample, lambda state, mask, k: action)
    assert torch.allclose(x_env, env.run_fixed(action), atol=1e-6)
    assert bool(torch.isfinite(x_env).all())


def test_otode_in_the_environment_equals_run_steps_from_t0():
    """OT-ODE is compared from t0 on, from the same state."""
    env = make_env()
    sample = make_sample()
    env.reset(sample, seed=11)
    for _ in range(OTODE_FIRST_STEP):
        env.step(FLOWER)
    x_start = env.x_current.clone()
    done = False
    while not done:
        _, _, _, done, _ = env.step(OTODE)
    expected = run_steps(env.solver_library.get_solver(OTODE), env.problem, x_start, OTODE_FIRST_STEP)
    assert torch.allclose(env.x_current, expected, atol=1e-6)


def test_episodes_are_reproducible_and_seeds_matter():
    env = make_env()
    sample = make_sample()
    policy = lambda state, mask, k: (PNPFLOW, FLOWER)[k % 2]  # noqa: E731
    first, _ = run_episode(env, sample, policy, seed=5)
    second, _ = run_episode(env, sample, policy, seed=5)
    other, _ = run_episode(env, sample, policy, seed=6)
    assert torch.equal(first, second)
    assert not torch.allclose(first, other)


def test_reward_reference_is_flower_with_the_same_x0_and_noise():
    """An agent that always picks Flower reproduces the reference exactly: reward 0."""
    env = make_env(baseline_action=FLOWER)
    sample = make_sample()
    x_flower, reward = run_episode(env, sample, lambda state, mask, k: FLOWER)
    assert reward == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(x_flower, env.run_fixed(FLOWER), atol=1e-6)

    _, reward_other = run_episode(env, sample, lambda state, mask, k: FLOWCHEF)
    assert reward_other != pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("baseline", [PNPFLOW, FLOWER, OTODE, FIG, FLOWCHEF])
def test_reference_is_the_solver_alone_whatever_the_agent_does(baseline):
    """The reference shares the agent's network evaluations (one batch of two images per step,
    except OT-ODE, which is run apart): it must still be ``run_fixed`` of that solver."""
    env = make_env(baseline_action=baseline)
    policy = lambda state, mask, k: (PNPFLOW, FIG, FLOWCHEF)[k % 3]  # noqa: E731
    x_agent, reward = run_episode(env, make_sample(), policy)
    reference = env.run_fixed(baseline)

    assert env.baseline_psnr == pytest.approx(psnr_db(reference, env.x_true), abs=1e-4)
    expected_reward = (psnr_db(x_agent, env.x_true) - psnr_db(reference, env.x_true)) / 10.0
    assert reward == pytest.approx(expected_reward, abs=1e-5)
    if env.solver_library.get_solver(baseline).reuses_velocity:
        assert torch.allclose(env.x_baseline, reference, atol=1e-6)


def test_reference_does_not_add_network_evaluations():
    """Agent and Flower reference together cost N evaluations (of two images), not 2 N."""
    env = make_env(baseline_action=FLOWER)
    calls = []
    env.model.register_forward_hook(lambda module, args, output: calls.append(args[0].shape[0]))
    run_episode(env, make_sample(), lambda state, mask, k: FLOWCHEF)
    assert calls == [2] * STEPS


def test_environment_does_not_touch_the_global_rng_when_seeded():
    env = make_env(baseline_action=FLOWER)
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    run_episode(env, make_sample(), lambda state, mask, k: PNPFLOW, seed=4)
    assert torch.equal(torch.random.get_rng_state(), before)


# ---------------------------------------------------------------------------- agent and mask
def test_masked_actions_have_zero_probability_and_are_never_sampled():
    env = make_env()
    agent = make_agent(env)
    state, mask = env.reset(make_sample(), seed=0)
    assert not bool(mask[OTODE])

    with torch.no_grad():
        dist, _ = agent._distribution(state.unsqueeze(0), mask.unsqueeze(0))
        assert float(dist.probs[0, OTODE]) == 0.0
        assert float(dist.probs.sum()) == pytest.approx(1.0, abs=1e-6)
        assert math.isfinite(float(dist.entropy()))

        torch.manual_seed(0)
        sampled = {agent.select_action(state.unsqueeze(0), mask.unsqueeze(0)).action for _ in range(500)}
        assert OTODE not in sampled and len(sampled) > 1

        # Even if the network prefers the masked action, the argmax cannot return it.
        agent.network.policy_head.bias.data[OTODE] = 9.0
        greedy = agent.select_action(state.unsqueeze(0), mask.unsqueeze(0), deterministic=True)
        assert greedy.action != OTODE and math.isfinite(float(greedy.log_prob))


def test_favor_action_starts_the_agent_at_a_fixed_solver():
    env = make_env()
    agent = make_agent(env)
    agent.favor_action(FIG, 0.9)
    state, _ = env.reset(make_sample(), seed=0)
    with torch.no_grad():
        dist, _ = agent._distribution(state.unsqueeze(0), torch.ones(1, 5, dtype=torch.bool))
    assert float(dist.probs[0, FIG]) == pytest.approx(0.9, abs=0.02)
    assert float(dist.probs[0, FLOWER]) == pytest.approx(0.025, abs=0.01)

    # Its greedy policy is that solver alone: same image as the fixed solver on the same episodes.
    samples = [make_sample(seed) for seed in (3, 4)]
    as_agent = evaluate_policy(env, agent_policy(agent), samples)
    assert all(set(actions) == {FIG} for actions in as_agent["actions"])
    assert as_agent["psnr"] == pytest.approx(evaluate_fixed_solver(env, FIG, samples)["psnr"], abs=1e-4)

    with pytest.raises(ValueError):
        agent.favor_action(FIG, 1.0)
    with pytest.raises(ValueError):
        agent.favor_action(7, 0.9)


def test_set_baseline_changes_the_solver_the_reward_is_measured_against():
    env = make_env(baseline_action=FLOWER)
    _, as_flower = run_episode(env, make_sample(), lambda state, mask, k: FIG)
    env.set_baseline(FIG)
    _, as_fig = run_episode(env, make_sample(), lambda state, mask, k: FIG)
    assert as_fig == pytest.approx(0.0, abs=1e-6)  # copying the reference is worth exactly 0
    assert abs(as_flower) > 1e-4
    env.set_baseline(None)
    run_episode(env, make_sample(), lambda state, mask, k: FIG)
    assert env.baseline_psnr is None


def test_evaluate_actions_uses_the_same_masked_distribution_as_sampling():
    env = make_env()
    agent = make_agent(env)
    torch.manual_seed(1)
    trajectory, _ = rollout_episode(env, agent, make_sample())
    states, masks = torch.stack(trajectory.states), torch.stack(trajectory.masks)
    actions = torch.tensor(trajectory.actions)
    with torch.no_grad():
        log_probs, entropy, _ = agent.evaluate_actions(states, actions, masks)
    assert torch.allclose(log_probs, torch.stack(trajectory.log_probs), atol=1e-6)
    assert bool(torch.isfinite(log_probs).all()) and bool(torch.isfinite(entropy).all())
    # 4 allowed actions before t0, 5 afterwards: the entropy bound changes with the mask.
    assert float(entropy[0]) <= math.log(4) + 1e-6
    assert float(entropy[-1]) <= math.log(5) + 1e-6


def test_agent_needs_at_least_one_allowed_action():
    env = make_env()
    agent = make_agent(env)
    state, _ = env.reset(make_sample(), seed=0)
    with pytest.raises(ValueError):
        agent.select_action(state.unsqueeze(0), torch.zeros(1, 5, dtype=torch.bool))


# ---------------------------------------------------------------------------- PPO buffer and checkpoints
def make_trainer(tmp_path, env=None) -> PPOTrainer:
    env = env or make_env(baseline_action=FLOWER)
    config = PPOTrainerConfig(
        num_updates=2, episodes_per_update=3, minibatch_size=8, eval_every=1, checkpoint_dir=str(tmp_path)
    )
    return PPOTrainer(make_agent(env), env, config, device="cpu")


def test_no_masked_action_reaches_the_buffer(tmp_path):
    trainer = make_trainer(tmp_path)
    torch.manual_seed(2)
    batch = trainer._collect(make_sample, show_progress=False)
    assert batch["states"].shape == (3 * STEPS, 15)
    assert batch["masks"].shape == (3 * STEPS, 5) and batch["masks"].dtype == torch.bool
    assert bool(batch["masks"].gather(1, batch["actions"].unsqueeze(1)).all())
    # Steps before t0 are in the buffer with OT-ODE masked.
    assert int((~batch["masks"][:, OTODE]).sum()) == 3 * OTODE_FIRST_STEP
    assert not bool(((batch["actions"] == OTODE) & ~batch["masks"][:, OTODE]).any())
    assert bool(torch.isfinite(batch["log_probs"]).all())


def test_training_runs_and_checkpoints_record_the_solver_bank(tmp_path):
    trainer = make_trainer(tmp_path)
    torch.manual_seed(3)
    env = trainer.env
    val_samples = [make_sample(20), make_sample(21)]
    logs = trainer.train(
        make_sample,
        evaluator=lambda agent: evaluate_policy(env, agent_policy(agent), val_samples)["psnr"],
        progress=False,
    )
    assert len(logs) == 2 and all(math.isfinite(log["loss_policy"]) for log in logs)
    assert {f"frac_{name}" for name in SOLVER_NAMES} <= set(logs[0])

    expected = {"flow_steps": STEPS, "solvers": [{"name": n, "params": PARAMS[n]} for n in SOLVER_NAMES]}
    for name in ("latest.pt", "best_agent.pt"):
        checkpoint = torch.load(tmp_path / name, weights_only=True)
        assert checkpoint["solver_bank"] == expected
        check_agent_solvers(checkpoint, env.solver_library, name)
        assert json.dumps(checkpoint["solver_bank"])  # plain types only

    # Resuming with the same bank works; with other parameters it is refused.
    assert make_trainer(tmp_path).resume()
    other = build_solver_library(env.model, STEPS, {**PARAMS, "FlowChef": {"s": 60.0}})
    with pytest.raises(RuntimeError, match="different bank"):
        check_agent_solvers(torch.load(tmp_path / "latest.pt", weights_only=True), other, "latest.pt")


def test_checkpoints_of_the_previous_bank_are_refused(tmp_path):
    env = make_env()
    old_style = make_agent(env).state_dict()  # the previous best_agent.pt was a bare state dict
    with pytest.raises(RuntimeError, match="not compatible"):
        check_agent_solvers(old_style, env.solver_library, "best_agent.pt")
    with pytest.raises(RuntimeError, match="not compatible"):
        check_agent_solvers({"update": 3, "agent_state": old_style}, env.solver_library, "latest.pt")


# ---------------------------------------------------------------------------- evaluation helpers
def test_fixed_solver_evaluation_matches_the_fixed_action_policy():
    env = make_env()
    samples = [make_sample(30), make_sample(31)]
    for letter in ("P", "F", "G", "C"):
        alone = evaluate_fixed_solver(env, SOLVER_LETTERS[letter], samples, seeds=(0, 1))
        in_env = evaluate_policy(env, fixed_policy(letter, STEPS), samples, seeds=(0, 1))
        assert alone["psnr"] == pytest.approx(in_env["psnr"], abs=1e-4), letter

    # OT-ODE alone starts at t0; as a fixed policy inside the environment it is masked at t = 0.
    assert math.isfinite(evaluate_fixed_solver(env, OTODE, samples)["psnr"])
    with pytest.raises(ValueError, match="masked"):
        evaluate_policy(env, fixed_policy("O", STEPS), samples)
    assert math.isfinite(evaluate_policy(env, fixed_policy("F>O@0.5", STEPS), samples)["psnr"])
