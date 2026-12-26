"""What the robot understands from a sentence."""
import pytest

from robotto.voice.commands import parse


def actions(text):
    return [action for action, _ in parse(text)]


@pytest.mark.parametrize('text', ['walk forward', 'turn around', 'fly', 'land', 'pick up the banana',
                                  'walk to the table and pick up the banana', 'stop'])
def test_understood(text):
    assert actions(text)


def test_two_commands_in_one_sentence():
    assert len(actions('walk to the table and pick up the banana')) == 2


@pytest.mark.parametrize('name', ['Otto, ', 'hey Otto ', 'RobOtto, ', 'Rob Otto ', 'auto, '])
def test_called_by_name(name):
    assert parse(name + 'walk to the table') == parse('walk to the table')


def test_name():
    assert actions('Otto') == ['hello']
    assert actions('what is your name?') == actions('who are you') == ['name']
