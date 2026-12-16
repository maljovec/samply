"""Tests that the cvt samplers log their progress instead of printing it"""

import logging

import pytest

import samply

SAMPLERS = [samply.directional.cvt, samply.hypercube.cvt, samply.ball.cvt]


@pytest.mark.parametrize("cvt", SAMPLERS)
def test_cvt_logs_progress(cvt, caplog):
    caplog.set_level(logging.DEBUG, logger="samply")
    # epsilon=0 turns off convergence, so the loop runs to max_iterations and
    # passes two update_size boundaries regardless of the random state
    cvt(5, 2, max_iterations=25, epsilon=0, update_size=10)
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("Iter 10 ") for m in messages)
    assert any(m.startswith("Iter 20 ") for m in messages)
    assert any(m.startswith("maximin distance = ") for m in messages)
    assert {record.name for record in caplog.records} == {cvt.__module__}


@pytest.mark.parametrize("cvt", SAMPLERS)
def test_cvt_prints_nothing(cvt, capsys, caplog):
    caplog.set_level(logging.DEBUG, logger="samply")
    cvt(5, 2, max_iterations=25, epsilon=0, update_size=10)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("cvt", SAMPLERS)
def test_cvt_is_quiet_by_default(cvt, caplog):
    cvt(5, 2, max_iterations=25, epsilon=0, update_size=10)
    assert caplog.records == []


@pytest.mark.parametrize("verbose", [True, False])
@pytest.mark.parametrize("cvt", SAMPLERS)
def test_cvt_verbose_is_deprecated(cvt, verbose):
    with pytest.warns(DeprecationWarning, match="verbose is deprecated"):
        cvt(5, 2, max_iterations=25, update_size=10, verbose=verbose)
