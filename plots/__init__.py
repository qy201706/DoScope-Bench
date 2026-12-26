"""Rebuild only the quantitative figures in the manuscript."""


def render():
    from matplotlib import rc_context

    from . import activity, timing, transfer, workloads

    with rc_context():
        timing.render()
    with rc_context():
        activity.draw(transfer.FIG_DIR)
    with rc_context():
        transfer.apply_style()
        workloads.scores()
        workloads.transfer()
        transfer.render_fig7()
        transfer.render_fig8()
        transfer.render_fig9()
