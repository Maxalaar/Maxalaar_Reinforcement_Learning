"""What the synchronization of experiments/ shares, and what it does with each file (without network)."""

from maxalaar_reinforcement_learning.synchronization.hugging_face import (
    is_synchronized,
    machine_of,
    plan,
)

VERSION = 'game_ppo/reinforcement_learning/base/version_2'
TRIAL = f'{VERSION}/PPO_game_00000_0_2026-12-01_10-00-00'


def test_the_results_policies_and_evaluations_are_shared():
    for path in (
        f'{TRIAL}/result.json',
        f'{TRIAL}/progress.csv',
        f'{TRIAL}/error.txt',
        f'{TRIAL}/params.json',
        f'{VERSION}/environment_configuration.yaml',
        f'{VERSION}/reinforcement_learning_configuration.yaml',
        f'{TRIAL}/checkpoint_000120/policies/shared_policy/policy.onnx',
        f'{TRIAL}/checkpoint_000120/policies/shared_policy/policy.json',
        f'{VERSION}/training/league/games.csv',
        f'{VERSION}/training/league/iteration_000020/policies/shared_policy/policy.onnx',
        f'{VERSION}/evaluations/against_attack_nearest_2026-12-01.log',
    ):
        assert is_synchronized(path), path


def test_the_rest_of_the_checkpoints_and_the_state_of_tune_stay_here():
    for path in (
        f'{TRIAL}/checkpoint_000120/algorithm_state.pkl',
        f'{TRIAL}/checkpoint_000120/rllib_checkpoint.json',
        f'{TRIAL}/checkpoint_000120/learner_group/learner/state.pkl',
        f'{TRIAL}/checkpoint_000120/learner_group/learner/rl_module/metadata.json',
        f'{TRIAL}/checkpoint_000120/env_runner/state.pkl',
        f'{VERSION}/training/league/iteration_000020.npz',
        f'{VERSION}/training/league/league.json',
        f'{TRIAL}/params.pkl',
        f'{TRIAL}/error.pkl',
        f'{TRIAL}/events.out.tfevents.1795947838.machine',
        f'{VERSION}/tuner.pkl',
        f'{VERSION}/experiment_state-2026-12-01_10-00-00.json',
        f'{VERSION}/basic-variant-state-2026-12-01_10-00-00.json',
        f'{VERSION}/.validate_storage_marker',
        'trackio/game.db',
        'trackio/imported.json',
        '.cache/huggingface/download/result.json',
    ):
        assert not is_synchronized(path), path


def test_each_file_goes_the_way_it_changed():
    last_remote = {'both_unchanged': 'r1', 'here': 'r1', 'there': 'r1', 'both': 'r1', 'purged_here': 'r1', 'equal': 'r1'}
    result = plan(
        changed_here={
            'both_unchanged': False,
            'here': True,
            'there': False,
            'both': True,
            'equal': True,
            'new_here': True,
            'never_synchronized_different': True,
            'never_synchronized_same': True,
        },
        remote={
            'both_unchanged': 'r1',
            'here': 'r1',
            'there': 'r2',
            'both': 'r2',
            'equal': 'r2',
            'purged_here': 'r1',
            'new_there': 'r1',
            'never_synchronized_different': 'r1',
            'never_synchronized_same': 'r1',
        },
        last_remote=last_remote,
        same_content=lambda path: path in ('equal', 'never_synchronized_same'),
    )
    # All of this machine: Hugging Face is a copy of it. What is here wins (changed there too, or never recorded); what is
    # not here is deleted there.
    assert result.send == ['both', 'here', 'never_synchronized_different', 'new_here', 'there']
    assert result.receive == []
    assert result.record == ['equal', 'never_synchronized_same']
    assert result.delete_there == ['new_there', 'purged_here']
    assert result.delete_here == []


def test_a_file_of_this_machine_deleted_here_is_deleted_there():
    # Tune's purge of an old checkpoint, a training version deleted by hand, or a file never recorded: a copy.
    for last_remote in ({'checkpoint': 'r1'}, {}):
        result = plan({}, {'checkpoint': 'r1'}, last_remote, lambda path: False)
        assert result.delete_there == ['checkpoint']
        assert result.receive == [] and result.delete_here == []


def test_another_machines_files_follow_hugging_face():
    def is_mine(path):
        return machine_of(path) == 'here'

    result = plan(
        changed_here={'there/received_deleted': False, 'there/written_by_hand': False, 'there/received_kept': False},
        remote={'there/received_kept': 'r1', 'there/new': 'r1'},
        last_remote={'there/received_deleted': 'r1', 'there/received_kept': 'r1'},
        same_content=lambda path: False,
        is_mine=is_mine,
    )
    assert result.delete_here == ['there/received_deleted']
    assert result.receive == ['there/new']
    # Never received (an evaluation written here by hand in another machine's folder): left as it is.
    assert result.delete_there == [] and result.send == []



def test_a_file_belongs_to_the_machine_of_its_first_folder():
    assert machine_of(f'here/{TRIAL}/result.json') == 'here'
    assert machine_of('.gitattributes') is None
