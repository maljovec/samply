"""Tests that the cvt samplers report progress while verbose"""

import samply


def test_directional_cvt_reports_progress(capsys):
    # epsilon=0 turns off convergence, so the loop runs to max_iterations and
    # passes two update_size boundaries regardless of the random state
    samply.directional.cvt(
        5, 2, max_iterations=25, epsilon=0, update_size=10, verbose=True
    )
    out = capsys.readouterr().out
    assert "Iter 10 " in out
    assert "Iter 20 " in out


def test_hypercube_cvt_reports_progress(capsys):
    samply.hypercube.cvt(
        5, 2, max_iterations=25, epsilon=0, update_size=10, verbose=True
    )
    out = capsys.readouterr().out
    assert "Iter 10 " in out
    assert "Iter 20 " in out
