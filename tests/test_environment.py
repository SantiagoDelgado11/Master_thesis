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
from environment.reward import batch_metrics, psnr_db, ssim_value
from environment.state_builder import StateBuilder
from run_training import read_initial_policy
from solvers.literature_solvers import randn_like, run_steps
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
from training.evaluation import (
    EpisodeBatch,
    agent_policy,
    compress_actions,
    episode_seed,
    evaluate_fixed_solver,
    evaluate_policy,
    fixed_policy,
    parse_schedule,
)
from training.reinforce_trainer import PPOTrainer, PPOTrainerConfig
from training.schedule_search import (
    Entry,
    ScheduleBench,
    coordinate_search,
    describe,
    is_clear_gain,
    paired_gain,
    two_phase_policies,
)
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


def make_agent(env: FlowSolverEnv, step_logits: bool = False) -> PPOAgent:
    torch.manual_seed(0)
    return PPOAgent(
        state_dim=env.state_builder.state_dim,
        action_dim=env.solver_library.action_dim,
        hidden_dim=32,
        flow_steps=env.max_steps if step_logits else None,
        time_feature=StateBuilder.TIME_FEATURE if step_logits else None,
    )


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


# ---------------------------------------------------------------------------- fixed schedules in batches
MIXED = [PNPFLOW, FLOWER, FIG, OTODE, FLOWCHEF, FLOWER, OTODE, FIG, PNPFLOW, FLOWER]  # OT-ODE only from t0 on


def test_parse_schedule_reads_the_three_ways_of_writing_a_policy():
    assert parse_schedule("G", STEPS) == [FIG] * STEPS
    assert parse_schedule("F>O@0.5", STEPS) == [FLOWER] * 5 + [OTODE] * 5
    assert parse_schedule("G6 F3 G1", STEPS) == [FIG] * 6 + [FLOWER] * 3 + [FIG]
    assert parse_schedule(compress_actions(MIXED), STEPS) == MIXED  # what the logs print can be fed back
    for wrong in ("G6 F3", "X10", "G>F", "G6 F", ""):
        with pytest.raises(ValueError):
            parse_schedule(wrong, STEPS)


def test_randn_like_with_one_generator_per_image_gives_each_image_its_own_stream():
    x = torch.zeros(3, CHANNELS, SIDE, SIDE)
    together = randn_like(x, [torch.Generator().manual_seed(seed) for seed in (5, 6, 7)])
    alone = [randn_like(x[:1], torch.Generator().manual_seed(seed)) for seed in (5, 6, 7)]
    assert torch.equal(together, torch.cat(alone))
    with pytest.raises(ValueError):
        randn_like(x, [torch.Generator()])


def test_a_batch_of_episodes_gives_the_images_of_the_single_episodes():
    """Same measurements, x_0 and noise as ``FlowSolverEnv``: only the batching changes."""
    env = make_env()
    samples = [make_sample(seed) for seed in (30, 31, 32)]
    batch = EpisodeBatch(env, samples, seed=2, first_index=4)
    together = batch.run(MIXED)
    alone = batch.run_alone(OTODE)
    psnr, ssim = batch.metrics(together)
    for i, sample in enumerate(samples):
        seed = episode_seed(2, 4 + i)
        x_env, _ = run_episode(env, sample, lambda state, mask, k: MIXED[k], seed=seed)
        assert torch.allclose(together[i : i + 1], x_env, atol=1e-5)
        assert float(psnr[i]) == pytest.approx(psnr_db(x_env, sample.x_true), abs=1e-3)
        assert float(ssim[i]) == pytest.approx(ssim_value(x_env, sample.x_true), abs=1e-4)
        env.begin_episode(sample, seed=seed)
        assert torch.allclose(alone[i : i + 1], env.run_fixed(OTODE), atol=1e-5)

    with pytest.raises(ValueError, match="masked"):
        batch.run([OTODE] * STEPS)
    with pytest.raises(ValueError):
        batch.run([FIG] * (STEPS - 1))
    assert batch_metrics(samples[0].x_true, samples[0].x_true)[0] > 90  # identical images


def make_bench(samples=None) -> ScheduleBench:
    env = make_env()
    entries = [Entry(solver.letter, solver, action) for action, solver in enumerate(env.solver_library.solvers)]
    return ScheduleBench(env, samples or [make_sample(seed) for seed in range(40, 46)], entries, batch_size=4)


def test_schedule_bench_scores_policies_on_paired_episodes():
    bench = make_bench()
    env = bench.batches[0].env
    samples = [make_sample(seed) for seed in range(40, 46)]
    # Alone = the numbers run_training.py compares the agent with (two batches of 4 and 2 images).
    for action in (FIG, OTODE):
        psnr, _ = bench.alone(action)
        assert float(psnr.mean()) == pytest.approx(evaluate_fixed_solver(env, action, samples)["psnr"], abs=1e-3)
    psnr, _ = bench.run(MIXED)
    in_env = evaluate_policy(env, lambda state, mask, k: MIXED[k], samples)
    assert float(psnr.mean()) == pytest.approx(in_env["psnr"], abs=1e-3)

    runs = bench.runs
    bench.run(MIXED)
    assert bench.runs == runs  # cached

    gain, stderr = paired_gain(psnr, psnr - torch.tensor([0.1, 0.2, 0.1, 0.2, 0.1, 0.2]))
    assert gain == pytest.approx(0.15, abs=1e-6) and 0.0 < stderr < 0.05
    assert is_clear_gain(gain, stderr, min_gain=0.005)
    assert not is_clear_gain(0.004, 0.001, min_gain=0.005)  # too small to count
    assert not is_clear_gain(0.05, 0.04, min_gain=0.005)  # not clear of the noise
    assert describe(MIXED, bench.entries) == compress_actions(MIXED)


def test_two_phase_policies_and_the_search_respect_the_mask_and_never_get_worse():
    bench = make_bench()
    reference, _ = bench.alone(FIG)
    rows = two_phase_policies(bench, range(5), cuts=[2, 5, 8], reference=reference)
    assert all(row["schedule"][0] != OTODE for row in rows)  # OT-ODE cannot take the first steps
    assert not any(row["second"] == OTODE and row["cut"] < OTODE_FIRST_STEP for row in rows)
    assert {(row["first"], row["second"], row["cut"]) for row in rows} >= {(FIG, OTODE, 5), (FLOWER, FIG, 2)}

    messages = []
    start = [FLOWCHEF] * STEPS
    found = coordinate_search(bench, start, [0, 2, 5, 8, STEPS], range(5), min_gain=0.0, log=messages.append)
    assert OTODE not in found[:OTODE_FIRST_STEP]
    gain, _ = paired_gain(bench.run(found)[0], bench.run(start)[0])
    assert gain >= 0.0 and (found == start or (gain > 0.0 and messages))
    # A threshold nothing can pass leaves the schedule as it was.
    assert coordinate_search(bench, start, [0, 5, STEPS], range(5), min_gain=1e9) == start


# ---------------------------------------------------------------------------- start from a mix of solvers
def test_favor_schedule_starts_the_agent_at_a_mix_of_solvers():
    env = make_env()
    agent = make_agent(env, step_logits=True)
    schedule = [FIG] * 6 + [FLOWER] * 3 + [PNPFLOW]
    agent.favor_schedule(schedule, 0.9)

    samples = [make_sample(seed) for seed in (3, 4)]
    as_agent = evaluate_policy(env, agent_policy(agent), samples)
    assert all(actions == schedule for actions in as_agent["actions"])
    as_fixed = evaluate_policy(env, fixed_policy("G6 F3 P1", STEPS), samples)
    assert as_agent["psnr"] == pytest.approx(as_fixed["psnr"], abs=1e-4)

    # Step 7 is a Flower step: probability 0.9 there, the rest shared by the other four.
    env.reset(samples[0], seed=0)
    for action in schedule[:7]:
        state, mask, _, _, _ = env.step(action)
    with torch.no_grad():
        dist, _ = agent._distribution(state.unsqueeze(0), mask.unsqueeze(0))
    assert float(dist.probs[0, FLOWER]) == pytest.approx(0.9, abs=0.02)
    assert float(dist.probs[0, FIG]) == pytest.approx(0.025, abs=0.01)

    with pytest.raises(ValueError):
        agent.favor_schedule(schedule[:-1], 0.9)
    with pytest.raises(ValueError):
        make_agent(env).favor_schedule(schedule, 0.9)  # needs the per-step logits


def test_agents_saved_before_the_step_logits_load_unchanged():
    env = make_env()
    old = make_agent(env)
    old.favor_action(FIG, 0.9)
    new = make_agent(env, step_logits=True)
    new.load_agent_state(old.state_dict())
    samples = [make_sample(3)]
    assert evaluate_policy(env, agent_policy(new), samples)["actions"] == [[FIG] * STEPS]
    assert float(new.step_logits.detach().abs().sum()) == 0.0
    with pytest.raises(RuntimeError):
        old.load_agent_state(new.state_dict())  # an agent with step logits needs flow_steps


def test_read_initial_policy_checks_the_bank_and_the_mask(tmp_path):
    library = make_env().solver_library
    assert read_initial_policy("G6 F3 P1", library) == [FIG] * 6 + [FLOWER] * 3 + [PNPFLOW]
    with pytest.raises(ValueError, match="masked"):
        read_initial_policy("O10", library)

    found = tmp_path / "search.json"
    found.write_text(json.dumps({"solver_bank": library.describe(), "best_policy": "G9 F1"}), encoding="utf-8")
    assert read_initial_policy(str(found), library) == [FIG] * 9 + [FLOWER]
    found.write_text(json.dumps({"solver_bank": {"flow_steps": 50}, "best_policy": "G9 F1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="another bank"):
        read_initial_policy(str(found), library)


# ---------------------------------------------------------------------------- runs are not mixed up
SETTINGS = {"reward_reference": "FIG", "initial_policy": "FIG", "val_images": 2}


def make_run(tmp_path, settings, num_updates=1, step_logits=False) -> PPOTrainer:
    env = make_env(baseline_action=FIG)
    config = PPOTrainerConfig(
        num_updates=num_updates, episodes_per_update=2, minibatch_size=8, eval_every=1, checkpoint_dir=str(tmp_path)
    )
    return PPOTrainer(make_agent(env, step_logits), env, config, device="cpu", run_settings=settings)


def test_resume_refuses_a_run_with_other_settings(tmp_path):
    torch.manual_seed(4)
    make_run(tmp_path, SETTINGS).train(make_sample, progress=False)

    again = make_run(tmp_path, SETTINGS, num_updates=3)
    assert again.resume() and again.start_update == 2
    # The reward reference changed: the checkpoint's policy, critic and best score are another run's.
    with pytest.raises(RuntimeError, match="other settings") as error:
        make_run(tmp_path, {**SETTINGS, "reward_reference": "Flower"}).resume()
    assert "reward_reference: checkpoint 'FIG', now 'Flower'" in str(error.value)
    assert "--resume false" in str(error.value)


def test_resume_refuses_a_checkpoint_that_does_not_record_its_settings(tmp_path):
    torch.manual_seed(4)
    make_run(tmp_path, None).train(make_sample, progress=False)  # as the trainer wrote them before
    assert make_run(tmp_path, None).resume()  # nothing to compare: as before
    with pytest.raises(RuntimeError, match="does not record the settings"):
        make_run(tmp_path, SETTINGS).resume()


def test_the_starting_policy_is_scored_and_saved_before_the_first_update(tmp_path):
    trainer = make_run(tmp_path, SETTINGS, num_updates=2, step_logits=True)
    trainer.agent.favor_schedule([FIG] * STEPS, 0.9)
    start = {key: value.clone() for key, value in trainer.agent.state_dict().items()}
    scores = iter([30.0, 29.0, 29.5])  # the start is the best of the run
    torch.manual_seed(5)
    logs = trainer.train(make_sample, evaluator=lambda agent: next(scores), progress=False)
    assert len(logs) == 2  # the row of the start is in the file, not among the updates

    best = torch.load(tmp_path / "best_agent.pt", weights_only=True)
    assert best["update"] == 0 and best["metrics"]["val_score"] == 30.0
    assert all(torch.equal(best["agent_state"][key], value) for key, value in start.items())
    assert (tmp_path / "update_00000.pt").exists()

    with open(tmp_path / "training_log.csv", newline="", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert len(lines) == 4 and lines[1].startswith("0.0,0.0,") and lines[0].split(",")[6] == "val_score"
    assert [float(line.split(",")[6]) for line in lines[1:]] == [30.0, 29.0, 29.5]

    # A resumed run does not score the start again and keeps appending to the same log.
    resumed = make_run(tmp_path, SETTINGS, num_updates=3, step_logits=True)
    assert resumed.resume()
    more = iter([28.0])
    resumed.train(make_sample, evaluator=lambda agent: next(more), progress=False)
    with open(tmp_path / "training_log.csv", newline="", encoding="utf-8") as handle:
        assert len(handle.read().splitlines()) == 5
    assert torch.load(tmp_path / "best_agent.pt", weights_only=True)["update"] == 0
