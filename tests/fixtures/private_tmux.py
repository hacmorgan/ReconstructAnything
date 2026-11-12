"""The one name prefix a test's tmux server may carry: the suite-wide guard (tests/conftest.py)
accepts only servers named with it, and tests/watch/tmux_server.py names its servers with it."""

PRIVATE_TMUX_PREFIX = "ra-test-"
