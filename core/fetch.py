import time
import json
import torch
import requests
import numpy as np
from PIL import Image
import os
from dotenv import load_dotenv

load_dotenv()
CERT_PATH = os.getenv("CERT_PATH")
VERIFY = CERT_PATH if CERT_PATH else True

BEARER_TOKEN = os.getenv("BEARER_TOKEN")
HEADERS = {"Authorization": f"Bearer {BEARER_TOKEN}"}

POLLING = 0.5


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
            qr = requests.get(f"{remote_url}/queue", timeout=30, headers=HEADERS, verify=VERIFY)
            qr.raise_for_status()
        except Exception as e:
            print("NetDist caught error while checking remote queue:\n", e)
            fail += 1
            continue
        queued = job_in_queue(qr.json())

        try:
            r = requests.get(f"{remote_url}/history", timeout=30, headers=HEADERS, verify=VERIFY)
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

        if not queued:
            print(f"NetDist: remote job {job_id} not found in remote queue or history.")
            return [], None

        time.sleep(POLLING)
    raise OSError("Failed to fetch image from remote client!")


def forget_remote_job(remote_url, prompt_id):
    """The remote keeps every prompt it ran, text included, in /history until
    it restarts: drop this one once its images are fetched (or failed)."""
    if not prompt_id:
        return
    try:
        r = requests.post(
            f"{remote_url}/history",
            json={"delete": [prompt_id]},
            timeout=30,
            headers=HEADERS,
            verify=VERIFY,
        )
        r.raise_for_status()
    except Exception as e:
        print(f"NetDist: could not delete remote history entry {prompt_id}:\n", e)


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

            ir = requests.get(img_url, stream=True, timeout=16, headers=HEADERS, verify=VERIFY)
            ir.raise_for_status()
            img = Image.open(ir.raw)
            images.append(img_to_torch(img))
    finally:
        forget_remote_job(remote_url, prompt_id)

    if len(images) == 0:
        return None

    out = images[0]
    for i in images[1:]:
        out = torch.cat((out, i))
    return out

