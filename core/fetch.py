import re
import time
import json
import torch
import numpy as np
from PIL import Image
from io import BytesIO
from queue import Empty, SimpleQueue
from concurrent.futures import ThreadPoolExecutor
import os
from dotenv import load_dotenv

from . import http

load_dotenv()
CERT_PATH = os.getenv("CERT_PATH")
VERIFY = CERT_PATH if CERT_PATH else True

BEARER_TOKEN = os.getenv("BEARER_TOKEN")
HEADERS = {"Authorization": f"Bearer {BEARER_TOKEN}"}

POLLING = 0.2

# The link to the remote is limited per connection, so a file is fetched in
# ranges over several connections. The bytes are the same as in a plain download.
CONNECTIONS = 4
CHUNK = 1024 * 1024


def get_job_output(inputs, outputs):
    output_id = list(outputs.keys())[-1]  # fallback to last
    for i, d in inputs.items():
        if d.get("final_output") and i in outputs.keys():
            output_id = i
            break
    return outputs[output_id].get("images", [])


def wait_for_job(remote_url, job_id):
    def job_in_queue(queue_data):
        for key in ("queue_pending", "queue_running"):
            for item in queue_data.get(key, []):
                if len(item) < 4 or not isinstance(item[3], dict):
                    continue
                meta = item[3]
                if meta.get("job_id") == job_id:
                    return True
                extra_data = meta.get("extra_data")
                if isinstance(extra_data, dict) and extra_data.get("job_id") == job_id:
                    return True
        return False

    fail = 0
    while fail <= 3:
        # Check the queue before history: a job that finishes between the two requests
        # is then still found in history instead of being reported as missing.
        try:
            qr = http.get(f"{remote_url}/queue", timeout=30, headers=HEADERS, verify=VERIFY)
            qr.raise_for_status()
        except Exception as e:
            print("NetDist caught error while checking remote queue:\n", e)
            fail += 1
            continue
        if job_in_queue(qr.json()):
            time.sleep(POLLING)
            continue

        try:
            r = http.get(f"{remote_url}/history", timeout=30, headers=HEADERS, verify=VERIFY)
            r.raise_for_status()
        except Exception as e:
            print("NetDist caught error while fetching output image:\n", e)
            fail += 1
            continue
        for i, d in r.json().items():
            if d["prompt"][3].get("job_id") == job_id:
                # this needs to be less jank
                if len(d["outputs"].keys()) > 0:
                    return get_job_output(d["prompt"][2], d["outputs"]), i
                print(f"NetDist: remote job {job_id} finished without outputs.")
                # Why, without the prompt: the remote's error type and message.
                for kind, msg in d.get("status", {}).get("messages", []):
                    if kind == "execution_error":
                        print(
                            f"NetDist: remote {msg.get('node_type')} failed: "
                            f"{msg.get('exception_type')}: {msg.get('exception_message')}"
                        )
                return [], i

        print(f"NetDist: remote job {job_id} not found in remote queue or history.")
        return [], None
    raise OSError("Failed to fetch image from remote client!")


def forget_remote_job(remote_url, prompt_id):
    """The remote keeps every prompt it ran, text included, in /history until
    it restarts: drop this one once its images are fetched (or failed)."""
    if not prompt_id:
        return
    for last_try in (False, True):
        try:
            r = http.post(
                f"{remote_url}/history",
                json={"delete": [prompt_id]},
                timeout=30,
                headers=HEADERS,
                verify=VERIFY,
            )
            r.raise_for_status()
            return
        except Exception as e:
            if last_try:
                print(f"NetDist: could not delete remote history entry {prompt_id}:\n", e)
            else:
                http.reset()  # the open connection may be dead: retry on a new one


def download_ranges(url):
    def get_range(session, start, end, **kwargs):
        headers = {**HEADERS, "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        return session.get(url, timeout=16, headers=headers, verify=VERIFY, **kwargs)

    def parse_range(r):
        m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
        if r.status_code != 206 or not m:
            raise OSError(f"no usable range in response (HTTP {r.status_code})")
        return tuple(int(x) for x in m.groups())

    def worker(session):
        while True:
            try:
                start = todo.get_nowait()
            except Empty:
                return
            end = min(start + CHUNK, total) - 1
            r = get_range(session, start, end)
            if parse_range(r) != (start, end, total) or len(r.content) != end - start + 1:
                raise OSError(f"wrong range returned for bytes {start}-{end}")
            parts[start] = r.content

    parts = {}
    todo = SimpleQueue()
    session = http.session()
    # The first range also tells the total size; the others start while it downloads.
    with (
        ThreadPoolExecutor(CONNECTIONS - 1) as pool,
        get_range(session, 0, CHUNK - 1, stream=True) as first,
    ):
        first.raise_for_status()
        if first.status_code == 200:  # ranges not supported: this is the whole file
            return first.content
        start, end, total = parse_range(first)
        if (start, end) != (0, min(CHUNK, total) - 1):
            raise OSError("wrong first range returned")
        for offset in range(CHUNK, total, CHUNK):
            todo.put(offset)
        extra = [pool.submit(worker, session) for _ in range(min(CONNECTIONS - 1, todo.qsize()))]
        parts[0] = first.content
        worker(session)
        for f in extra:
            f.result()

    data = b"".join(parts[k] for k in sorted(parts))
    if len(data) != total:
        raise OSError(f"got {len(data)} of {total} bytes")
    return data


def download(url):
    try:
        return download_ranges(url)
    except Exception as e:
        print("NetDist: parallel download failed, retrying with one connection:\n", e)
    r = http.get(url, timeout=16, headers=HEADERS, verify=VERIFY)
    r.raise_for_status()
    return r.content


def fetch_from_remote(remote_url, job_id):
    def img_to_torch(img):
        image = img.convert("RGB")
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image)[None,]
        return image

    if not remote_url or not job_id:
        return None

    images = []
    outputs, prompt_id = wait_for_job(remote_url, job_id)
    try:
        for i in outputs:
            img_url = f"{remote_url}/view?filename={i['filename']}&subfolder={i['subfolder']}&type={i['type']}"

            img = Image.open(BytesIO(download(img_url)))
            images.append(img_to_torch(img))
    finally:
        forget_remote_job(remote_url, prompt_id)

    if len(images) == 0:
        return None

    out = images[0]
    for i in images[1:]:
        out = torch.cat((out, i))
    return out

