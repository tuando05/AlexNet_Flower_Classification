import sys


def setup_console():
    if sys.platform == 'win32':
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding='utf-8')
            except Exception:
                pass
