import time
from threading import Lock

import requests
from requests.adapters import HTTPAdapter

# Connections to the remote stay open between requests: a new one costs about
# three extra round trips (TCP + TLS). After IDLE_MAX seconds without a request
# they are replaced, in case the link dropped them silently in the meantime.
IDLE_MAX = 60
POOL = 8

_lock = Lock()
_session = None
_last_used = 0.0


def session():
    global _session, _last_used
    with _lock:
        now = time.monotonic()
        if _session is None or now - _last_used > IDLE_MAX:
            if _session is not None:
                _session.close()
            _session = requests.Session()
            _session.mount("https://", HTTPAdapter(pool_maxsize=POOL))
            _session.mount("http://", HTTPAdapter(pool_maxsize=POOL))
        _last_used = now
        return _session


def reset():
    """Drop the open connections: the next request makes new ones."""
    global _session
    with _lock:
        if _session is not None:
            _session.close()
            _session = None


def get(url, **kwargs):
    return session().get(url, **kwargs)


def post(url, **kwargs):
    return session().post(url, **kwargs)
