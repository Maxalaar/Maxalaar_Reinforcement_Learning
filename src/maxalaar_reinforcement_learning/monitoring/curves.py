"""The curves of the trainings of experiments/: the same on the page here (scripts/monitoring.py, TensorBoard) and online
(scripts/synchronize.py, Weights & Biases).

Every function reads experiments/ of the working directory: the folder of the project, as every script.

The results: result.json, or progress.csv when it holds more iterations (Tune rewrote the result.json of a training
resumed after failures, 2026-12: 17 iterations left of 2897; progress.csv had them all).

The curves:
    - those of every reinforcement learning (common_curves()): sections learning, environment and performance;
    - those of the project, when it has a monitoring/curves.py: a variable curves, curve name -> function of a training
      iteration's result (a line of result.json) giving a number or None. The part of a name before "/" is its section
      of the page. Plain python: it runs without the project's packages.
TensorBoard sorts the sections by name: those of SECTIONS get their rank in front (page_name: "1_learning/entropy"),
the others come after.
"""

import csv
import hashlib
import inspect
import json
import math
from pathlib import Path

EXPERIMENTS = Path('experiments')
PROJECT_CURVES = Path('monitoring') / 'curves.py'
# The order of the sections on the page.
SECTIONS = ['learning', 'environment', 'performance']


def _module_metrics(result: dict) -> dict:
    """Module -> its learner metrics: each policy, and the critic when it is a module of its own
    (group_critic/critic_module.py)."""
    return {
        name: values
        for name, values in result.get('learners', {}).items()
        if name != '__all_modules__' and isinstance(values, dict)
    }


def _policy_curves(modules: dict) -> dict:
    """The curves of the policies: 'learning/entropy' with one policy, 'learning/entropy_<policy>' each with several."""
    # The critic's module has no entropy.
    policies = {name: values for name, values in modules.items() if 'entropy' in values}
    metrics = {'entropy': 'entropy', 'policy_loss': 'policy_loss', 'kullback_leibler': 'mean_kl_loss'}
    return {
        f'learning/{curve}{f"_{name}" if len(policies) > 1 else ""}': values.get(metric)
        for name, values in sorted(policies.items())
        for curve, metric in metrics.items()
    }


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _opponent_curves(result: dict) -> dict:
    """The results against other versions of the policy."""
    league, evaluation = result.get('league', {}), (result.get('evaluation') or {}).get('env_runners') or {}
    return {
        # evaluation/play_against_initial_policy.py: the progress since the start of the training; the reward from -1
        # (every game lost) to 1 (every game won), 0 as strong.
        **{
            f'environment/{metric}_against_initial_policy': evaluation.get(f'{metric}_against_initial_policy')
            for metric in ('reward', 'victory_rate', 'draw_rate', 'defeat_rate')
        },
        # With a league (league/): against the earlier checkpoints it beats the least and the most. They jump when
        # another checkpoint takes the place.
        'environment/victory_rate_against_hardest_checkpoint': league.get('victory_rate_against_hardest'),
        'environment/victory_rate_against_easiest_checkpoint': league.get('victory_rate_against_easiest'),
    }


def common_curves(result: dict) -> dict:
    """The curves of every reinforcement learning, from a training iteration's result, by section ('learning/entropy')."""
    modules = _module_metrics(result)
    # The critic's metrics: its own module's, or the policy's which holds it.
    critic = next((values for values in modules.values() if 'vf_loss' in values), {})
    invalid = [
        values['minibatches_with_invalid_gradients']
        for values in modules.values()
        if 'minibatches_with_invalid_gradients' in values
    ]
    runners = result.get('env_runners', {})
    seconds = _number(result.get('time_this_iter_s'))
    steps = _number(runners.get('num_env_steps_sampled'))
    chosen = {
        **_policy_curves(modules),
        'learning/critic_explained_variance': critic.get('vf_explained_var'),
        'learning/critic_loss': critic.get('vf_loss'),
        # Minibatches of the update with a NaN or infinite gradient (training/invalid_gradients.py): 0 is healthy.
        'learning/invalid_gradients': sum(invalid) if invalid else None,
        'environment/score': runners.get('episode_return_mean'),
        'environment/length': runners.get('episode_len_mean'),
        **_opponent_curves(result),
        'performance/seconds_per_iteration': seconds,
        'performance/environment_steps_per_second': steps / seconds if steps and seconds else None,
        # The machine's memory used, desktop included: Ray's memory monitor kills a worker beyond
        # ray_memory_usage_threshold.
        'performance/memory_used_percent': result.get('perf', {}).get('ram_util_percent'),
    }
    return {key: number for key, value in chosen.items() if (number := _number(value)) is not None}


def project_curves() -> dict:
    """The project's monitoring/curves.py (curve name -> function of a result), if it has one."""
    if not PROJECT_CURVES.exists():
        return {}
    namespace: dict = {}
    exec(compile(PROJECT_CURVES.read_text(), str(PROJECT_CURVES), 'exec'), namespace)
    return namespace['curves']


def page_name(curve: str) -> str:
    """The curve's name on the page: its section ranked ('learning/entropy' -> '1_learning/entropy')."""
    section, separator, name = curve.partition('/')
    if separator and section in SECTIONS:
        return f'{SECTIONS.index(section) + 1}_{section}/{name}'
    return curve


def page_curves(result: dict, extra: dict) -> dict:
    """The curves of a training iteration's result, named as on the page; extra: project_curves()."""
    chosen = common_curves(result)
    for name, function in extra.items():
        number = _number(function(result))
        if number is not None:
            chosen[name] = number
    return {page_name(name): value for name, value in chosen.items()}


def definition() -> str:
    """An identifier of what the curves are: when it changes, the pages are written again."""
    return hashlib.sha256(
        (inspect.getsource(common_curves) + inspect.getsource(_policy_curves) + inspect.getsource(_opponent_curves) + inspect.getsource(page_name) + str(SECTIONS)
         + (PROJECT_CURVES.read_text() if PROJECT_CURVES.exists() else '')).encode()
    ).hexdigest()


def trainings() -> list[Path]:
    """Every training of experiments/ (Tune's experiment folder holding a trial's result.json: version_N, or
    version_N/<training> when the versions are at the root of the experimentation), curriculum stages included."""
    return sorted({
        result.parent.parent for result in EXPERIMENTS.rglob('result.json')
        if result.parent.parent.name.startswith('version_') or (result.parent.parent / 'tuner.pkl').exists()
    })


def run_name(version: Path) -> str:
    """A training version's path in experiments/, without the reinforcement_learning folders:
    marrvin/combined_arms_self_play_ppo/base/version_4."""
    return '/'.join(part for part in version.relative_to(EXPERIMENTS).parts if part != 'reinforcement_learning')


def results_size(version: Path) -> int:
    """The size of a training version's result files: unchanged, nothing new to read."""
    return sum(path.stat().st_size for path in [*version.glob('*/result.json'), *version.glob('*/progress.csv')])


def json_results(version: Path, after: int) -> list[dict]:
    """The results of result.json past iteration ``after``, the last report of each iteration kept (a resumed training
    reports again the iterations after its checkpoint)."""
    by_iteration = {}
    for result_file in sorted(version.glob('*/result.json')):
        with open(result_file) as file:
            for line in file:
                if line.strip():
                    try:
                        result = json.loads(line)
                    except json.JSONDecodeError:  # the line a running training is writing: read the next time
                        continue
                    if result['training_iteration'] > after:
                        by_iteration[int(result['training_iteration'])] = result
    return [by_iteration[iteration] for iteration in sorted(by_iteration)]


def _value(text: str):
    try:
        return float(text)
    except ValueError:
        return text


def progress_results(version: Path, after: int) -> list[dict]:
    """The results of progress.csv past iteration ``after`` (Tune's flat columns, "a/b/c"), nested again like
    result.json's; [] when it cannot be read (a header changed during a training shifts its columns)."""
    csv.field_size_limit(1 << 30)
    by_iteration = {}
    try:
        for progress_file in sorted(version.glob('*/progress.csv')):
            with open(progress_file) as file:
                for row in csv.DictReader(file):
                    iteration = int(row['training_iteration'])
                    if iteration <= after:
                        continue
                    result: dict = {'training_iteration': iteration}
                    for column, text in row.items():
                        if column is None or text in ('', None) or column == 'training_iteration':
                            continue
                        *parents, leaf = column.split('/')
                        node = result
                        for parent in parents:
                            node = node.setdefault(parent, {})
                            if not isinstance(node, dict):
                                break
                        else:
                            node[leaf] = _value(text)
                    by_iteration[iteration] = result
    except (ValueError, KeyError):
        return []
    return [by_iteration[iteration] for iteration in sorted(by_iteration)]


def results(version: Path, after: int) -> list[dict]:
    """The results past iteration ``after``: result.json's, or progress.csv's when it holds more."""
    from_json = json_results(version, after)
    from_progress = progress_results(version, after)
    return from_progress if len(from_progress) > len(from_json) else from_json
