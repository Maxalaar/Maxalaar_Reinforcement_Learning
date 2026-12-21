from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class


def test_a_configuration_imports_the_file_beside_it(tmp_path):
    """An application's configurations share their settings through a file beside them, imported by its name."""
    (tmp_path / 'shared_settings_for_the_test.py').write_text('LEARNING_RATE = 0.5\n')
    (tmp_path / 'game.py').write_text(
        'from shared_settings_for_the_test import LEARNING_RATE\n\ngame = {"learning_rate": LEARNING_RATE}\n'
    )
    assert get_configuration_class(str(tmp_path / 'game.py')) == {'learning_rate': 0.5}
