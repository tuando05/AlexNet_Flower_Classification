import sys


def configure_matplotlib_backend():
    if 'IPython' in sys.modules:
        return
    import matplotlib
    matplotlib.use('Agg')
